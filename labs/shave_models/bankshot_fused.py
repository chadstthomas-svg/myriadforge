"""Freeze BankShot's current encoder and a labeled catalog into a two-op scorer.

The graph accepts the existing hashed n-gram features for one query. Document
embeddings are normalized offline using the original encoder. Relative to
cosine similarity, all scores for a query share the positive denominator
max(L2(projected_query), 1e-12). Omitting it preserves order in exact
arithmetic. A zero projection produces tied zero scores, ordered by ID.

Example:
    python labs/shave_models/bankshot_fused.py --fixtures <fixture-dir> --out <new-dir>
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from eval_retrieval import encode, load_model, rank_metrics, read_plan, unique_labeled_samples
from features import text_features
from retrieval_spec import ACCEPTANCE, EMBED_DIM, TABLE_ROWS_MAX, TOP_K

FEATURE_DIM = 4096
SCORE_TOLERANCE = 1e-5


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze_catalog(fixtures, index_path, query_path):
    rows, fixtures_sha = read_plan(fixtures / "plan.jsonl")
    train = [row for row in rows if row.split == "train"]
    if not train:
        raise ValueError("Training fixture plan is missing train rows")
    if index_path is None:
        catalog, candidates = train, [row for row in rows if row.split != "train"]
        catalog_sha = queries_sha = fixtures_sha
    else:
        catalog, catalog_sha = read_plan(index_path)
        candidates, queries_sha = read_plan(query_path)
        if any(row.split == "train" for row in candidates):
            raise ValueError("The supplied query plan contains training rows")
    index, _ = unique_labeled_samples(catalog)
    if not 0 < len(index) <= TABLE_ROWS_MAX:
        raise ValueError(f"Expected 1 to {TABLE_ROWS_MAX} unique labeled candidates")
    queries, excluded = unique_labeled_samples(
        candidates,
        exclude_train={row.tokens for row in train},
        exclude_index={row.tokens for row in catalog},
        exclude_ids={row.id for row in train} | {row.id for row in catalog},
    )
    relevance = defaultdict(list)
    for doc in index:
        relevance[doc.key].append(doc.id)
    eligible = []
    for query in queries:
        if query.key in relevance:
            eligible.append(query)
        else:
            excluded[query.id] = "no_relevant_document"
    return index, eligible, relevance, {
        "fixtures_sha256": fixtures_sha,
        "index_plan_sha256": catalog_sha,
        "query_plan_sha256": queries_sha,
        "query_exclusions": dict(Counter(excluded.values())),
    }


def read_projection(path):
    graph = onnx.load(path).graph
    projection, *rest = graph.node
    if (projection.op_type != "Gemm" or len(projection.input) != 3
            or projection.input[0] != "features"
            or [node.op_type for node in rest] != ["ReduceL2", "Clip", "Shape", "Expand", "Div"]
            or list(rest[-1].input) != [projection.output[0], rest[-2].output[0]]):
        raise ValueError("Expected the BankShot affine projection followed by L2 normalization")
    attrs = {a.name: helper.get_attribute_value(a) for a in projection.attribute}
    if (attrs.get("alpha", 1.0), attrs.get("beta", 1.0), attrs.get("transA", 0), attrs.get("transB", 0)) != (1., 1., 0, 1):
        raise ValueError("Unexpected affine projection layout")
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    weight, bias = (constants.get(name) for name in projection.input[1:])
    if (weight is None or bias is None or weight.shape != (EMBED_DIM, FEATURE_DIM)
            or bias.shape != (EMBED_DIM,) or weight.dtype != np.float32 or bias.dtype != np.float32
            or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
        raise ValueError("Unexpected projection constants")
    return weight, bias


def build_scorer(path, weight, bias, index_z):
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["features", "weights", "bias"], ["projected"], name="encode", transB=1),
            helper.make_node("MatMul", ["projected", "normalized_index"], ["scores"], name="score"),
        ],
        "bankshot_fused",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, FEATURE_DIM])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, len(index_z)])],
        initializer=[
            numpy_helper.from_array(weight, "weights"),
            numpy_helper.from_array(bias, "bias"),
            numpy_helper.from_array(np.ascontiguousarray(index_z.T), "normalized_index"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)], producer_name="myriadforge")
    model.ir_version = 4
    onnx.checker.check_model(model)
    onnx.save(model, path)


def verify(path, session, weight, bias, index, index_z, queries, relevance):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    scorer = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    qx = [text_features(row.text) for row in queries]
    original = encode(session, qx)
    cases = []
    for query, x, z in zip(queries, qx, original):
        scores = scorer.run(["scores"], {"features": x[None]})[0][0]
        norm = max(float(np.linalg.norm(weight @ x + bias)), 1e-12)
        original_scores = z @ index_z.T
        error = float(np.max(np.abs(scores / norm - original_scores)))
        relevant = relevance[query.key]
        reference = rank_metrics(original_scores, index, relevant)
        fused = rank_metrics(scores, index, relevant)
        reference_ids, fused_ids = reference["top_document_ids"], fused["top_document_ids"]
        cases.append({
            "query_id": query.id,
            "split": query.split,
            "scores_max_absolute_error": error,
            "reference_raw_score_range": [float(scores.min()), float(scores.max())],
            "reference": reference,
            "fused": fused,
            "top_1_identical": reference_ids[0] == fused_ids[0],
            "ordered_top_10_identical": reference_ids == fused_ids,
            "top_10_set_identical": set(reference_ids) == set(fused_ids),
        })
    metrics = {
        "max_rescaled_cosine_score_error": max(case["scores_max_absolute_error"] for case in cases),
        "top_1_identical": sum(case["top_1_identical"] for case in cases),
        "ordered_top_10_identical": sum(case["ordered_top_10_identical"] for case in cases),
        "top_10_set_identical": sum(case["top_10_set_identical"] for case in cases),
        "reference_recall_at_10": float(np.mean([case["reference"]["recall_at_10"] for case in cases])),
        "fused_recall_at_10": float(np.mean([case["fused"]["recall_at_10"] for case in cases])),
    }
    return cases, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent / "bundles" / "retrieval")
    parser.add_argument("--index", type=Path, help="Independent labeled catalog plan JSONL")
    parser.add_argument("--queries", type=Path, help="Independent held-out query plan JSONL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.index is None) != (args.queries is None):
        parser.error("Supply both --index and --queries, or neither")
    index, queries, relevance, sources = freeze_catalog(args.fixtures, args.index, args.queries)
    if not queries:
        parser.error("No eligible held-out query has a relevant indexed document")

    session, encoder_digest = load_model(args.bundle)
    encoder = args.bundle / "model.onnx"
    weight, bias = read_projection(encoder)
    index_z = encode(session, [text_features(row.text) for row in index])
    args.out.mkdir(parents=True, exist_ok=False)
    scorer = args.out / "model.onnx"
    build_scorer(scorer, weight, bias, index_z)
    cases, metrics = verify(scorer, session, weight, bias, index, index_z, queries, relevance)
    save_json(args.out / "model.json", {
        "schema": "myriadforge.bankshot.fused/1",
        "source_encoder_sha256": encoder_digest,
        "onnx_sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
        "input": {"name": "features", "dtype": "float32", "shape": [1, FEATURE_DIM]},
        "output": {"name": "scores", "shape": [1, len(index)], "scale": "query-unscaled cosine"},
        "score_order": "descending, with document ID ascending for equal scores",
        "document_ids": [row.id for row in index],
    })
    summary = {
        **sources,
        "mode": "fixture_diagnostic" if args.index is None else "explicit_index_and_queries",
        "indexed_documents": len(index),
        "eligible_queries": len(queries),
        "required_indexed_documents": TABLE_ROWS_MAX,
        "required_queries": ACCEPTANCE["min_heldout_queries"],
        "reference_encoder_onnx_bytes": encoder.stat().st_size,
        "document_table_float32_bytes": index_z.nbytes,
        "fused_onnx_bytes": scorer.stat().st_size,
        "candidate_operations": ["Gemm", "MatMul"],
        "score_tolerance": SCORE_TOLERANCE,
        "metrics": metrics,
        "numerical_score_check_passed": metrics["max_rescaled_cosine_score_error"] <= SCORE_TOLERANCE,
        "ordered_rank_check_passed": metrics["ordered_top_10_identical"] == len(queries),
        "runtime": {"onnxruntime": ort.__version__, "numpy": np.__version__,
                    "provider": "CPUExecutionProvider", "intra_op_threads": 1},
    }
    save_json(args.out / "parity.json", {**summary, "cases": cases})
    print(json.dumps(summary, indent=2))
    if not summary["numerical_score_check_passed"]:
        raise SystemExit("Score parity exceeded the declared tolerance")


if __name__ == "__main__":
    main()
