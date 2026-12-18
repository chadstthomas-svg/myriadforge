"""Train a guide-level BankShot ranker for recorder documentation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from bankshot import open_search
from local_graphs import digest

COUNT = 96
DIM = 22


def rows(file):
    return list(map(json.loads, file.read_bytes().splitlines()))


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def save(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def termset(match, value):
    return set(match(value.replace("_", " ").replace("/", " ").replace("-", " ")))


class GuidePairs:
    def __init__(self, workflow):
        self.engine = workflow.rank
        self.docs = workflow.catalog.rows
        self.scope = np.asarray(workflow.catalog.domains["store_security"])
        groups = defaultdict(list)
        for i in self.scope:
            groups[self.docs[i]["page"]].append(int(i))
        self.names = sorted(groups)
        if len(self.names) > COUNT:
            raise ValueError("Guide count exceeds the static input")
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.sections = [np.asarray(groups[name], dtype=np.int64) for name in self.names]
        self.page_id = {int(doc): self.indices[self.docs[doc]["page"]] for doc in self.scope}
        match = self.engine.matches
        self.headers = [termset(match, self.docs[g[0]]["page_title"]) for g in self.sections]
        self.path = [termset(match, name) for name in self.names]
        self.titles = [[self.engine.features.catalog[i][0].tokens for i in g] for g in self.sections]
        self.content = [set().union(*(self.engine.features.catalog[i][2].tokens for i in g)) for g in self.sections]
        self.counts = np.asarray([len(g) for g in self.sections], np.float32)

    def ranked_guides(self, ids):
        return list(dict.fromkeys(self.page_id[int(i)] for i in ids))

    def features(self, text, semantic, lexical):
        if semantic.shape != (len(self.docs),) or not np.isfinite(semantic).all():
            raise ValueError("Invalid section scorer values")
        words = set(self.engine.matches(text))
        weights = self.engine.features.weights
        default = self.engine.features.rare
        total = sum(weights.get(w, default) for w in sorted(words)) or 1.0
        hits = lambda terms: sum(weights.get(w, default) for w in sorted(words & terms)) / total
        first_lex = self.ranked_guides(lexical)
        lr = {doc: i for i, doc in enumerate(lexical)}
        lpage = {g: i for i, g in enumerate(first_lex)}
        best_doc = [g[np.lexsort((g, -semantic[g]))[0]] for g in self.sections]
        best = semantic[best_doc]
        rank = np.argsort(np.argsort(-best, kind="stable"), kind="stable")
        lo, hi = float(best.min()), float(best.max())
        scaled = (best-lo)/max(1e-6, hi-lo)
        matrix = np.zeros((COUNT, DIM), np.float32)
        for i, group in enumerate(self.sections):
            seen = sorted(lr[doc] for doc in group if doc in lr)
            f = 1.0/(1+.16*lpage[i]) if i in lpage else 0.0
            d = 1.0/(1+.16*rank[i])
            section_order = np.sort(semantic[group])
            top = section_order[-min(3, len(group)):]
            pool = float(np.mean(top))
            heading = max(hits(v) for v in self.titles[i])
            document = self.engine.features.catalog[best_doc[i]]
            matrix[i] = (
                f + .8*d, f, d, float(scaled[i]), (pool-lo)/max(1e-6, hi-lo),
                float(best[i] - pool), float(bool(seen)),
                1/(1+.10*seen[0]) if seen else 0, 1/(1+.10*seen[1]) if len(seen)>1 else 0,
                len(seen)/float(len(group)), min(len(seen), 8)/8.,
                hits(self.headers[i]), hits(self.path[i]), heading, hits(self.content[i]),
                hits(document[0].tokens), hits(document[2].tokens), hits(document[3].tokens),
                len(words & self.path[i])/max(1, len(self.path[i])),
                len(words & self.headers[i])/max(1, len(self.headers[i])),
                1.0/np.log2(self.counts[i]+1.0), 1.0,
            )
        return matrix, best_doc

    def candidate(self, text):
        lexical = self.engine.store.rank(text)
        values = self.engine.models["scorer"](self.engine.tokens.features(text)).reshape(-1)
        result, representatives = self.features(text, values, lexical)
        return result, representatives, lexical, values

    def incumbent(self, text, lexical, values):
        ranked = self.scope[np.lexsort((self.scope, -values[self.scope]))[:100]]
        matrix, candidates = self.engine.features.from_candidates(text, lexical, ranked, values)
        scores = self.engine.models["general"]({"pairs": pack(matrix)}).reshape(-1)
        present = candidates >= 0
        ids = candidates[present][np.lexsort((candidates[present], -scores[present]))]
        return self.ranked_guides(ids)


def pack(matrix):
    return np.ascontiguousarray(matrix.T[None, :, None, :])


def rank(ordered, target):
    rank = ordered.index(target)+1 if target in ordered else COUNT+1
    return int(rank)


def measures(ranks):
    a = np.asarray(ranks)
    return {"cases": len(a), "hit10": int((a<=10).sum()), "hit1": int((a==1).sum()),
            "mrr10": float(np.where(a<=10, 1/a, 0.).mean())}


def split(page):
    n = int.from_bytes(sha256(("racklab-guide-rank-v1/"+page).encode()).digest()[:4], "big") % 5
    return "validation" if n == 0 else "selection" if n == 1 else "training"


def training_cases(root, workflow):
    context = root / "context-v2"
    blocked = {r["text"].casefold().strip()
               for f in (root / "queries.jsonl", context / "queries.jsonl", root / "community-v1/queries.jsonl")
               for r in rows(f)}
    by_id = {doc["id"]: doc for doc in workflow.catalog.rows}
    seen = set(blocked)
    cases = []
    counts = defaultdict(int)
    for source in (context / "qa-generated/synthetic-questions.jsonl", context / "token-training.jsonl"):
        for row in rows(source):
            d = by_id[row["document"]]
            key = row["text"].casefold().strip()
            if d["domain"] != "store_security" or key in seen:
                continue
            guide = d["page"]
            if source.name == "token-training.jsonl" and (
                    row.get("validation") or not 7 <= len(key.split()) <= 40 or counts[guide] >= 12):
                continue
            seen.add(key)
            counts[guide] += 1
            cases.append((row["text"], guide, split(guide), source.name))
    return cases


def train(root, output):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    torch.manual_seed(31791)
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workflow = open_search(root, "cpu")
    plan = training_cases(root, workflow)
    setup = GuidePairs(workflow)
    feats, targets, old = [], [], []
    for i, (text, guide, _, _) in enumerate(plan, 1):
        x, _, lex, values = setup.candidate(text)
        target = setup.indices[guide]
        feats.append(x)
        targets.append(target)
        old.append(rank(setup.incumbent(text, lex, values), target))
        if i % 250 == 0:
            print(i, "guide feature packets", flush=True)
    pats = np.asarray([case[2] for case in plan])
    x = torch.from_numpy(np.asarray(feats).transpose(0, 2, 1)[:, :, None, :].copy()).to(dev)
    gold = torch.from_numpy(np.asarray(targets)).to(dev)
    pool = torch.from_numpy(np.flatnonzero(pats=="training")).to(dev)
    selector = np.flatnonzero(pats=="selection")
    hold = np.flatnonzero(pats=="validation")
    known = len(setup.names)
    if min(len(pool), len(selector), len(hold)) < 50:
        raise ValueError("Insufficient guide-group split")

    class GuideReranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Conv2d(DIM, 24, 1)
            self.output = nn.Conv2d(24, 1, 1)

        def forward(self, data):
            out = self.output(self.project(data).relu())
            return (out + data[:, :1]).reshape(-1, COUNT)

    model = GuideReranker().to(dev)

    def validate(indices):
        model.eval()
        with torch.inference_mode():
            scores = model(x[indices]).cpu().numpy()[:, :known]
        ranked = np.argsort(-scores, axis=1, kind="stable")
        return measures([rank(v.tolist(), targets[i]) for i, v in zip(indices, ranked)])

    def eligible(candidate, base):
        return candidate["hit10"] >= base["hit10"] and candidate["mrr10"] > base["mrr10"]

    baseline = measures(np.asarray(old)[selector])
    baseline_hold = measures(np.asarray(old)[hold])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.004)
    best = None
    history = []
    for epoch in range(1, 31):
        model.train()
        for ids in pool[torch.randperm(len(pool), device=dev)].split(64):
            probability = model(x[ids])[:, :known]
            loss = cross_entropy(probability, gold[ids], label_smoothing=.02)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        result = validate(selector)
        key = (eligible(result, baseline), result["mrr10"], result["hit10"], -epoch)
        history.append({"epoch": epoch, **result})
        if best is None or key > best[0]:
            best = (key, history[-1], {k: p.detach().cpu().clone() for k, p in model.state_dict().items()})
    model.load_state_dict(best[2])
    outcome = validate(hold)
    trained = best[0][0] and eligible(outcome, baseline_hold)
    record = {"train_cases": len(pool), "eligible": trained, "selector": baseline,
              "selector_selected": best[1], "validation_baseline": baseline_hold,
              "validation": outcome, "guide_groups": {v: len(set(p[1] for p in plan if p[2] == v))
                                                    for v in ("training", "selection", "validation")},
              "catalog_sha256": workflow.catalog.revision, "parameters": sum(p.numel() for p in model.parameters()),
              "history": history}
    if trained:
        graph = output / "model.onnx"
        torch.onnx.export(model.cpu().eval(), torch.zeros(1, DIM, 1, COUNT), str(graph),
                          input_names=["pairs"], output_names=["guide_scores"], opset_version=9, dynamo=False)
        record["onnx_sha256"] = digest(graph)
    save(output / "training.json", record)
    print(json.dumps({k: v for k, v in record.items() if k!="history"}, indent=2), flush=True)


def device(root, folder, backend):
    spec = read(folder / "training.json")
    if not spec["eligible"] or digest(folder / "model.onnx") != spec["onnx_sha256"]:
        raise ValueError("The trained guide graph failed eligibility or digest checks")
    workflow = open_search(root, backend)
    work = GuidePairs(workflow)
    graph = workflow.rank.graphs.load(folder / "model.onnx", folder / "ir/model", packed=True)
    source = root / "community-v1/queries.jsonl"
    case_set = rows(source)
    results, ms = [], []
    for row in case_set:
        text = row["text"]
        actual = work.indices[row["guide"]]
        started = perf_counter_ns()
        x, documents, lexical, dense = work.candidate(text)
        logits = graph({"pairs": pack(x)}).reshape(-1)
        if logits.shape != (COUNT,) or not np.isfinite(logits).all():
            raise RuntimeError("Invalid guide scores")
        guides = np.argsort(-logits[:len(work.names)], kind="stable").tolist()
        hits = workflow.catalog.result("found", "guide_ranker", [documents[p] for p in guides])["hits"]
        ms.append((perf_counter_ns()-started)/1e6)
        base = work.incumbent(text, lexical, dense)
        results.append({"id": row["id"], "candidate_rank": rank(guides, actual),
                        "incumbent_rank": rank(base, actual), "lexical_rank": rank(work.ranked_guides(lexical), actual),
                        "top10": [v["id"] for v in hits]})
    summary = {k: measures([row[k] for row in results]) for k in ("candidate_rank","incumbent_rank","lexical_rank")}
    details = {**workflow.rank.graphs.identity, "summary": summary, "regression_sha256": digest(source),
               "catalog_sha256": workflow.catalog.revision, "cases": results,
               "p95_full_query_ms": float(np.percentile(ms[1:], 95))}
    save(folder / ("regression-" + backend + ".json"), details)
    print(json.dumps({k: v for k, v in details.items() if k!="cases"}, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train", "replay"))
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", choices=("cpu", "ncs1"), default="ncs1")
    a = cli.parse_args()
    if a.mode == "train":
        train(a.root, a.output)
    else:
        device(a.root, a.output, a.backend)


if __name__ == "__main__":
    main()
