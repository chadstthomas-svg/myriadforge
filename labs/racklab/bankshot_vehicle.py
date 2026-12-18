"""Evaluate a vehicle-aware residual ranker without using a query's judged vehicle."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from bankshot import normalize, open_search
from bankshot_rank import policy_features
from local_graphs import digest

FIELDS = 8
CAP = 200
BASE = 24


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def ordered(scores, ids):
    return ids[np.lexsort((ids, -scores[ids]))]


def top_semantic(scores, ids, cap=100):
    subset = scores[ids]
    if len(ids) <= cap:
        return ordered(scores, ids)
    cutoff = np.partition(subset, len(ids)-cap)[-cap]
    better = ids[subset > cutoff]
    tied = ids[subset == cutoff][:cap-len(better)]
    return ordered(scores, np.concatenate((better, tied)))


def reciprocal(ids, value):
    return {item: 1.0 / (1.0 + value * j) for j, item in enumerate(ids)}


class VehiclePairs:
    def __init__(self, workflow, fast=False):
        self.hybrid = workflow.rank
        self.fast = fast
        catalog = workflow.catalog
        self.vehicle = defaultdict(set)
        for (year, make, model), available in catalog.vehicles.items():
            key = (year, (make + model).replace(" ", ""))
            self.vehicle[key].update(available)
        self.allowed = np.asarray(catalog.domains["dealership"], dtype=np.int64)
        self.allowed_set = set(self.allowed)
        self.records = catalog.rows

    def conditioned_fast(self, query, candidates):
        from lexical_index import WORDS, ngrams

        if len(candidates) <= 1:
            return candidates.tolist()
        index = self.hybrid.full
        count = Counter(WORDS.findall(query.lower()))
        grams = Counter(ngrams(query.lower()))
        sum_values = np.zeros(len(candidates), np.float32)
        for field, terms, vote in (("body", count, 1.), ("heading", count, .8), ("grams", grams, .55)):
            marks, weights = index.query(field, terms)
            if not len(marks):
                continue
            raw = index.postings[field][marks][:, candidates].T.tocsr()
            response = raw @ weights
            order = np.argsort(-response, kind="stable")
            for j, position in enumerate(order[response[order] > 0], 1):
                sum_values[position] += vote / (40+j)
        return candidates[np.lexsort((candidates, -sum_values))].tolist()

    def lexical(self, query, description, prior):
        engine = self.hybrid
        # This feature order is part of the pinned vehicle graph's training
        # contract. Only verified vehicle candidates reach the scoped head.
        order = [i for i in engine.full.rank(query) if i in self.allowed_set]
        condition = self.conditioned_fast if self.fast else engine.full.conditioned
        return order, condition(query, prior), condition(description, prior)

    def make(self, query, pool=None, *, scoped=False):
        # Existing service-intake fixtures have a literal period after the vehicle.
        # For prose without this recognizable form the caller keeps its regular lane.
        header, separator, description = query.partition(". ")
        pieces = normalize(header).split(" ", 1) if len(header) <= 100 and separator else []
        if len(pieces) != 2:
            raise ValueError("No unambiguous vehicle header")
        matched = self.vehicle.get((pieces[0], pieces[1].replace(" ", "")))
        if not matched:
            raise ValueError("Vehicle header does not match the catalog")
        prior = np.asarray(sorted(matched), dtype=np.int64)
        engine = self.hybrid
        fields = engine.tokens.features(query)
        if pool is None:
            numeric = engine.models["scorer"](fields).reshape(-1)
            work = self.lexical(query, description, prior)
        else:
            waiting = pool.submit(self.lexical, query, description, prior)
            numeric = engine.models["scorer"](fields).reshape(-1)
            work = waiting.result()
        if numeric.shape != (len(self.records),) or not np.isfinite(numeric).all():
            raise RuntimeError("Invalid catalog scores")
        native = (top_semantic(numeric, self.allowed) if self.fast else ordered(numeric, self.allowed)[:100]).tolist()
        text_order, vehicle_text_order, symptom_order = work
        vehicle_native = ordered(numeric, prior).tolist()
        # Reserve coverage for scoped candidates. Keep existing retrieval scores and lexical order.
        chosen = list(dict.fromkeys(native + prior.tolist()))[:100]
        if not matched.issubset(chosen):
            chosen = list(dict.fromkeys(prior.tolist() + native))[:100]
        values, target_ids = engine.features.from_candidates(query, text_order, chosen, numeric,
                                                              allowed=matched if scoped else None)

        extra = np.zeros((CAP, FIELDS), dtype=np.float32)
        text_match = reciprocal(vehicle_text_order, 0.35)
        symptom_match = reciprocal(symptom_order, 0.35)
        semantic_match = reciprocal(vehicle_native, 0.35)
        symptom_tokens = set(engine.matches(description))
        weight = engine.features.weights
        rarity = engine.features.rare
        total = sum(weight.get(w, rarity) for w in sorted(symptom_tokens)) or 1.0
        for k, item in enumerate(target_ids):
            if item < 0:
                break
            fields = engine.features.catalog[item]
            cover = lambda tokens: sum(weight.get(w, rarity) for w in sorted(tokens & symptom_tokens)) / total
            extra[k] = (float(item in matched), text_match.get(item, 0.0),
                        symptom_match.get(item, 0.0), semantic_match.get(item, 0.0),
                        cover(fields[0].tokens), cover(fields[2].tokens), cover(fields[3].tokens),
                        1.0 / (1.0 + .1 * len(self.records[item].get("affected_vehicles", ()))))
        cpu_order = vehicle_text_order
        return np.concatenate((values, extra), axis=1), target_ids, (text_order, native, numeric), cpu_order


def scoped_ranker(workflow, artifact, backend):
    model = artifact / "model.onnx"
    trained = read(artifact / "training.json")
    replay = read(artifact / "physical-scoped.json")
    if not trained.get("eligible") or digest(model) != trained["model_sha256"] or digest(model) != replay["onnx_sha256"]:
        raise ValueError("The scoped reranker must match its selected and replayed artifact")
    if backend == "ncs1" and digest(artifact / "ir/model.bin") != replay["ir_bin_sha256"]:
        raise ValueError("The scoped device graph differs from its replay")
    predicts = workflow.rank.graphs.load(model, artifact / "ir/model", packed=True)
    prep = VehiclePairs(workflow)

    def rank(text, vehicle, *, trace=None):
        year, make, model_name = map(str, vehicle)
        key = year + " " + normalize(make + " " + model_name)
        identity, sep, narrative = text.partition(". ")
        if sep and normalize(identity) == key:
            text = narrative
        value, ids, (lexical, semantic, _), _ = prep.make(key + ". " + text, scoped=True)
        scores = predicts({"pairs": np.ascontiguousarray(value.T[None, :, None, :])}).reshape(-1)
        if scores.shape != (CAP,) or not np.isfinite(scores).all():
            raise RuntimeError("Invalid conditioned reranker output")
        present = ids >= 0
        order = ids[present][np.lexsort((ids[present], -scores[present]))]
        if trace is not None:
            trace.update(lexical=lexical, semantic=semantic, candidates=ids[present].tolist(),
                         reranked=order.tolist(),
                         policy_features=policy_features(value, ids, order, scores, workflow.rank.sources))
        return order

    return rank


def ranks(scores, ids, target):
    ok = ids >= 0
    kept = ids[ok]
    order = kept[np.lexsort((kept, -scores[ok]))]
    at = np.flatnonzero(order == target)
    return int(at[0]+1) if len(at) else CAP + 1


def summarize(values):
    values = np.asarray(values)
    return {"n": len(values), "hit10": int((values <= 10).sum()), "hit1": int((values == 1).sum()),
            "reachable": int((values <= CAP).sum()), "mrr10": float(np.where(values <= 10, 1.0/values, 0.).mean())}


def snapshot(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def train(root, output):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    torch.set_num_threads(3)
    torch.manual_seed(63291)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workflow = open_search(root, "cpu")
    prep = VehiclePairs(workflow)
    origin = root / "owner-reports-training-v1"
    manifest = origin / "queries.jsonl"
    if digest(manifest) != read(origin / "freeze.json")["queries_sha256"]:
        raise ValueError("Historical source changed")
    plan = rows(manifest)
    old_ranks, cpu_ranks = [], []
    targets, features, labels = [], [], []
    positions = {v["id"]: i for i, v in enumerate(workflow.catalog.rows)}

    def pack(x):
        return np.ascontiguousarray(x.T[None, :, None, :])

    for at, case in enumerate(plan, 1):
        x, ids, control_args, cpu_order = prep.make(case["text"])
        old, old_ids = workflow.rank.features.from_candidates(case["text"], *control_args)
        truth = positions[case["standards"][0]]
        old_y = workflow.rank.models["dealership"]({"pairs": pack(old)}).reshape(-1)
        old_ranks.append(ranks(old_y, old_ids, truth))
        cpu_ranks.append(cpu_order.index(truth) + 1 if truth in cpu_order else CAP + 1)
        features.append(x)
        targets.append(ids)
        labels.append(truth)
        if at % 300 == 0:
            print(at, "feature sets", flush=True)
    targets, labels = np.asarray(targets), np.asarray(labels)
    x = torch.from_numpy(np.asarray(features).transpose(0, 2, 1)[:, :, None].copy()).to(device)
    scoped = x[:, BASE, 0] > 0
    good = torch.from_numpy(targets >= 0).to(device)
    target = targets == labels[:, None]
    valid_target = target.any(axis=1)
    y = torch.from_numpy(target.argmax(axis=1)).to(device)
    fit = torch.from_numpy(np.asarray([i for i, r in enumerate(plan) if r["fold"] == "training" and valid_target[i]])).to(device)
    check = np.asarray([i for i, r in enumerate(plan) if r["fold"] == "validation"])
    if not np.all(np.asarray(features)[check, :, BASE][target[check]] == 1.0):
        raise ValueError("No held-out target may force the vehicle hint")

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Conv2d(BASE + FIELDS, 32, 1)
            self.last = nn.Conv2d(32, 1, 1)

        def forward(self, inputs):
            return (3.0 * inputs[:, :1] + self.last(self.first(inputs).relu())).reshape(-1, CAP)

    model = Ranker().to(device)
    checkpoint = torch.load(origin / "weights.pt", map_location=device, weights_only=True)
    with torch.no_grad():
        model.first.weight.zero_()
        model.first.weight[:, :BASE].copy_(checkpoint["first.weight"])
        model.first.bias.copy_(checkpoint["first.bias"])
        model.last.weight.copy_(checkpoint["last.weight"])
        model.last.bias.copy_(checkpoint["last.bias"])
    old = summarize(np.asarray(old_ranks)[check])
    lexical = summarize(np.asarray(cpu_ranks)[check])
    print("Incumbent", old, "conditioned lexical", lexical, flush=True)
    best = None
    history = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.003)
    for epoch in range(1, 26):
        model.train()
        for batch in fit[torch.randperm(len(fit), device=device)].split(44):
            units = model(x[batch])
            complete = units.masked_fill(~good[batch], -90.)
            local = units.masked_fill(~scoped[batch], -90.)
            loss = 0.35 * cross_entropy(complete, y[batch]) + cross_entropy(local, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            estimation = model(x[check]).cpu().numpy()
            valid_scope = scoped[check].cpu().numpy()
        unscoped = summarize([ranks(row, ids, truth) for row, ids, truth in
                            zip(estimation, targets[check], labels[check])])
        local = summarize([ranks(row, np.where(mask, ids, -1), truth) for row, ids, truth, mask in
                           zip(estimation, targets[check], labels[check], valid_scope)])
        evidence = {"epoch": epoch, "unscoped": unscoped, "conditioned": local}
        history.append(evidence)
        eligible = (unscoped["hit10"] >= old["hit10"] and unscoped["mrr10"] > old["mrr10"]
                    and local["hit10"] >= lexical["hit10"] and local["hit1"] >= lexical["hit1"]
                    and local["mrr10"] > lexical["mrr10"])
        key = (eligible, local["mrr10"], unscoped["mrr10"], -epoch)
        if best is None or key > best[0]:
            best = (key, evidence, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    report = {"historical_sha256": digest(manifest), "train": len(fit), "eligible": best[0][0],
              "incumbent": old, "conditioned_lexical": lexical, "selected": best[1], "history": history}
    model.cpu().load_state_dict(best[2])
    model.eval()
    file = output / "model.onnx"
    torch.onnx.export(model, torch.zeros((1, BASE + FIELDS, 1, CAP)), str(file),
                      input_names=["pairs"], output_names=["ranking_scores"], opset_version=9, dynamo=False)
    report["model_sha256"] = digest(file)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    snapshot(output / "training.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


def device(root, output, *, overlap=False, backend="ncs1", fast=False, scoped=False):
    report = read(output / "training.json")
    if not report["eligible"] or digest(output / "model.onnx") != report["model_sha256"]:
        raise ValueError("The candidate must pass the development rule")
    workflow = open_search(root, backend)
    prep = VehiclePairs(workflow, fast=fast)
    graph = workflow.rank.graphs.load(output / "model.onnx", output / "ir/model", packed=True)
    manifest = root / "owner-reports-v1/queries.jsonl"
    if digest(manifest) != read(manifest.parent / "freeze.json")["queries_sha256"]:
        raise ValueError("Regression source changed")
    positions = {v["id"]: i for i, v in enumerate(workflow.catalog.rows)}
    findings = []
    times = []

    pool = ThreadPoolExecutor(max_workers=1) if overlap else None
    try:
        for i, case in enumerate(rows(manifest)):
            start = perf_counter_ns()
            x, ids, control_args, cpu = prep.make(case["text"], pool, scoped=scoped)
            extra = graph({"pairs": np.ascontiguousarray(x.T[None, :, None, :])}).reshape(-1)
            keep = ids >= 0
            winners = ids[keep][np.lexsort((ids[keep], -extra[keep]))]
            workflow.catalog.result("found", "vehicle_residual", winners)
            elapsed = (perf_counter_ns() - start)/1e6
            legacy, legacy_ids = workflow.rank.features.from_candidates(case["text"], *control_args)
            truth = positions[case["standards"][0]]
            legacy_y = workflow.rank.models["dealership"]({"pairs": np.ascontiguousarray(legacy.T[None, :, None, :])}).reshape(-1)
            findings.append({"id": case["id"], "incumbent": ranks(legacy_y, legacy_ids, truth),
                             "cpu_conditioned": cpu.index(truth) + 1 if truth in cpu else CAP + 1,
                             "candidate": ranks(extra, ids, truth),
                             "candidate_conditioned": ranks(extra, np.where(x[:, BASE] > 0, ids, -1), truth)})
            if i >= 18:
                times.append(elapsed)
            if (i+1) % 250 == 0:
                print(i+1, "owner reports", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    summary = {key: summarize([r[key] for r in findings]) for key in findings[0] if key != "id"}
    path = output / ("physical-scoped.json" if scoped else "physical-fast.json" if fast else "physical-overlap.json" if overlap else
                     "physical.json" if backend == "ncs1" else "fp32-regression.json")
    if scoped or fast or overlap or backend == "cpu":
        baseline = read(output / "physical.json")["cases"]
        if len(baseline) != len(findings):
            raise ValueError("The ranked replay cohort changed")
        attributes = ("incumbent", "candidate", "candidate_conditioned", "cpu_conditioned")
        parity = {key: sum(a["id"] == b["id"] and a[key] == b[key]
                          for a, b in zip(baseline, findings)) for key in attributes}
    else:
        parity = {}
    snapshot(path, {**workflow.rank.graphs.identity, "summary": summary, "rank_parity": parity,
             "p95_full_query_ms": float(np.percentile(times, 95)), "manifest_sha256": digest(manifest),
             "onnx_sha256": digest(output / "model.onnx"),
             "ir_bin_sha256": digest(output / "ir/model.bin") if backend == "ncs1" else None, "cases": findings})
    print(json.dumps({"summary": summary, "rank_parity": parity}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "device"))
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--scoped", action="store_true")
    parser.add_argument("--backend", choices=("ncs1", "cpu"), default="ncs1")
    cfg = parser.parse_args()
    if cfg.mode == "train":
        train(cfg.catalog, cfg.output)
    else:
        device(cfg.catalog, cfg.output, overlap=cfg.overlap, backend=cfg.backend, fast=cfg.fast, scoped=cfg.scoped)


if __name__ == "__main__":
    main()

