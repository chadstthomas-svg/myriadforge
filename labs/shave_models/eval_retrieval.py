"""Evaluate BankShot against explicit ordered-tool-call relevance on held-out text.

Use a fixture directory containing plan.jsonl as the recorded training corpus.
By default, index unique labeled training texts and query the other splits. Use
--index and --queries together for a separate candidate table and query plan;
all use the existing JSONL {id,text,calls,split} row contract. Query exclusion
uses normalized texts and IDs from both the training corpus and candidate index.
Use globally distinct document and query IDs, with source prefixes as needed.

Example:
    python labs/shave_models/eval_retrieval.py --fixtures <data-dir> --out <report.json>
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

from features import text_features
from retrieval_spec import ACCEPTANCE, EMBED_DIM, TABLE_ROWS_MAX, TASK_SPEC_VERSION, TOP_K


@dataclass(frozen=True)
class Sample:
    id: str
    text: str
    tokens: tuple
    key: str
    split: str


def read_plan(path):
    data = path.read_bytes()
    rows = []
    ids = set()
    for i, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{i}: expected a fixture object")
        sample_id, sentence, calls, split = (row.get(k) for k in ("id", "text", "calls", "split"))
        if (not isinstance(sample_id, str) or not sample_id or sample_id in ids
                or not isinstance(sentence, str) or not isinstance(calls, list)
                or not all(isinstance(call, dict) and isinstance(call.get("tool"), str) for call in calls)
                or not isinstance(split, str) or not split):
            raise ValueError(f"{path}:{i}: invalid or repeated fixture row")
        ids.add(sample_id)
        tokens = tuple(re.findall(r"[\w']+", sentence.casefold()))
        key = json.dumps(calls, sort_keys=True, separators=(",", ":"), ensure_ascii=False) if calls else ""
        rows.append(Sample(sample_id, sentence, tokens, key, split))
    return rows, hashlib.sha256(data).hexdigest()


def unique_labeled_samples(rows, *, exclude_train=(), exclude_index=(), exclude_ids=()):
    groups = defaultdict(list)
    exclusions = {}
    for row in sorted(rows, key=lambda row: row.id):
        if not row.key:
            exclusions[row.id] = "no_calls"
        elif not row.tokens:
            exclusions[row.id] = "no_tokens"
        elif row.tokens in exclude_train:
            exclusions[row.id] = "train_text_overlap"
        elif row.tokens in exclude_index:
            exclusions[row.id] = "index_text_overlap"
        elif row.id in exclude_ids:
            exclusions[row.id] = "train_or_index_id_overlap"
        else:
            groups[row.tokens].append(row)

    unique = []
    for group in groups.values():
        if len({row.key for row in group}) > 1:
            exclusions.update((row.id, "ambiguous_text") for row in group)
        else:
            unique.append(group[0])
            exclusions.update((row.id, "repeated_text") for row in group[1:])
    return unique, exclusions


def bm25_scores(queries, index):
    """Yield one Okapi BM25 score vector per query on exact normalized tokens."""
    lengths = np.array([len(doc.tokens) for doc in index])
    scale = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    postings = defaultdict(list)
    for i, doc in enumerate(index):
        for token, count in Counter(doc.tokens).items():
            postings[token].append((i, count))

    weights = {}
    for token, posting in postings.items():
        ids, counts = np.array(posting).T
        idf = np.log1p((len(index) - len(posting) + 0.5) / (len(posting) + 0.5))
        weights[token] = ids, idf * 2.2 * counts / (counts + scale[ids])

    for row in queries:
        scores = np.zeros(len(index), dtype=np.float64)
        for token in dict.fromkeys(row.tokens):
            if token in weights:
                ids, weight = weights[token]
                scores[ids] += weight
        yield scores


def rank_metrics(scores, index, relevant):
    if scores.shape != (len(index),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate")
    # The index is already ordered by document ID, so stable sort defines ties.
    ranked = np.argsort(-scores, kind="stable")[:TOP_K]
    ranks = [rank for rank, j in enumerate(ranked, 1) if index[j].id in relevant]
    return {
        "recall_at_10": len(ranks) / len(relevant),
        "hit_at_10": int(bool(ranks)),
        "reciprocal_rank_at_10": 1 / ranks[0] if ranks else 0,
        "top_document_ids": [index[j].id for j in ranked],
    }


def load_model(bundle):
    model_file = bundle / "model.onnx"
    spec = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if (spec["spec_version"] != TASK_SPEC_VERSION or spec["onnx_sha256"] != digest
            or spec["input_shape"] != [1, 4096] or spec["embed_dim"] != EMBED_DIM):
        raise ValueError("ONNX file does not match the retrieval model manifest")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
    return session, digest


def encode(session, matrix):
    vectors = [
        session.run(["embedding"], {"features": x[None, :]})[0][0]
        for x in matrix
    ]
    out = np.stack(vectors)
    if out.shape != (len(matrix), EMBED_DIM) or not np.isfinite(out).all():
        raise ValueError("Encoder produced an invalid embedding")
    return out


def evaluate(fixtures, bundle, index_path=None, query_path=None):
    if (index_path is None) != (query_path is None):
        raise ValueError("Supply both an index plan and a query plan, or neither")
    fixture_rows, fixture_hash = read_plan(fixtures / "plan.jsonl")
    train = [row for row in fixture_rows if row.split == "train"]
    if not train:
        raise ValueError("Training fixture plan is missing train rows")

    if index_path is None:
        index_rows = train
        query_rows = [row for row in fixture_rows if row.split != "train"]
        index_hash = query_hash = fixture_hash
    else:
        index_rows, index_hash = read_plan(index_path)
        query_rows, query_hash = read_plan(query_path)
        if any(row.split == "train" for row in query_rows):
            raise ValueError("The supplied query plan contains training rows")

    index, index_exclusions = unique_labeled_samples(index_rows)
    if not 0 < len(index) <= TABLE_ROWS_MAX:
        raise ValueError(f"Expected between 1 and {TABLE_ROWS_MAX} unique labeled candidates")
    queries, query_exclusions = unique_labeled_samples(
        query_rows,
        exclude_train={row.tokens for row in train},
        exclude_index={row.tokens for row in index_rows},
        exclude_ids={row.id for row in train} | {row.id for row in index_rows},
    )
    index_keys = defaultdict(list)
    for row in index:
        index_keys[row.key].append(row.id)
    eligible = []
    for row in queries:
        if row.key not in index_keys:
            query_exclusions[row.id] = "no_relevant_document"
        else:
            eligible.append(row)

    session, digest = load_model(bundle)
    lanes = ("learned_onnx_fp32_cpu", "hashed_gram_cosine", "lexical_bm25")
    cases = []
    if eligible:
        query_x = np.stack([text_features(row.text) for row in eligible])
        index_x = np.stack([text_features(row.text) for row in index])
        query_z = encode(session, query_x)
        index_z = encode(session, index_x)
        baseline = bm25_scores(eligible, index)
        for i, row in enumerate(eligible):
            relevant = index_keys[row.key]
            score_sets = (query_z[i] @ index_z.T, query_x[i] @ index_x.T, next(baseline))
            cases.append({
                "query_id": row.id,
                "split": row.split,
                "relevant_document_ids": relevant,
                "models": {lane: rank_metrics(scores, index, relevant) for lane, scores in zip(lanes, score_sets)},
            })

    summary = {}
    for lane in lanes:
        summary[lane] = {
            name: float(np.mean([case["models"][lane][name] for case in cases])) if cases else None
            for name in ("recall_at_10", "hit_at_10", "reciprocal_rank_at_10")
        }
    learned = summary[lanes[0]]["recall_at_10"]
    hashed = summary[lanes[1]]["recall_at_10"]
    gates = {
        "corpus_has_required_eligible_queries": len(cases) >= ACCEPTANCE["min_heldout_queries"],
        "has_10000_unique_index_documents": len(index) == TABLE_ROWS_MAX,
        "minimum_recall_at_10": learned is not None and learned >= ACCEPTANCE["recall10_min"],
        "within_required_points_of_hashed_gram": (
            learned is not None and 100.0 * (hashed - learned) <= ACCEPTANCE["recall10_vs_hashedgram"] + 1e-9
        ),
        "physical_query_p95_within_budget": None,
    }
    oracle = [min(TOP_K, len(c["relevant_document_ids"])) / len(c["relevant_document_ids"]) for c in cases]

    return {
        "schema": "myriadforge.retrieval.evaluation/1",
        "spec_version": TASK_SPEC_VERSION,
        "model_sha256": digest,
        "source_sha256": {"fixtures": fixture_hash, "index_plan": index_hash, "query_plan": query_hash},
        "mode": "fixture_diagnostic" if index_path is None else "explicit_index_and_queries",
        "tie_break": "Document ID ascending at equal score",
        "relevance": "Full ordered call list equality after sorting field names",
        "runtime": {"provider": "CPUExecutionProvider", "onnxruntime_version": ort.__version__, "numpy_version": np.__version__},
        "training_rows": len(train),
        "index": {
            "source_rows": len(index_rows),
            "unique_labeled_rows": len(index),
            "exclusions": dict(Counter(index_exclusions.values())),
        },
        "queries": {
            "source_rows": len(query_rows),
            "eligible_queries": len(cases),
            "exclusions": dict(Counter(query_exclusions.values())),
            "excluded_query_ids": query_exclusions,
        },
        "macro_recall_at_10_oracle_ceiling": float(np.mean(oracle)) if oracle else None,
        "summary": summary,
        "acceptance": {"targets": ACCEPTANCE, "checks": gates, "release_gates_pass": all(gates.values())},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent / "bundles" / "retrieval")
    parser.add_argument("--index", type=Path, help="Independent catalog plan JSONL")
    parser.add_argument("--queries", type=Path, help="Independent held-out query plan JSONL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.fixtures, args.bundle, args.index, args.queries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"index": result["index"], "eligible": result["queries"]["eligible_queries"],
                      "summary": result["summary"], "acceptance": result["acceptance"]}, indent=2))


if __name__ == "__main__":
    main()
