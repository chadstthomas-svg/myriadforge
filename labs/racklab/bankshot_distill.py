"""Fit small section rerankers on development-only BankShot pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from bankshot import open_search
from bankshot_rank import PAIR_LIMIT, section_features
from bankshot_references import MINILM, MiniLM
from bankshot_trials import get_case_rows, write_json
from local_graphs import digest


def evaluated(ranks):
    return {
        "cases": len(ranks),
        "hit10": sum(1 <= rank <= 10 for rank in ranks),
        "hit1": ranks.count(1),
        "mrr10": sum(1 / rank for rank in ranks if 1 <= rank <= 10) / len(ranks),
    }


def relevant_rank(order, sources, targets):
    returned = list(dict.fromkeys(sources[index] for index in order))[:10]
    return next((rank for rank, value in enumerate(returned, 1) if value in targets), 0)


def collect(workflow, teacher, cases):
    packets = []
    sources = workflow.rank.sources
    for case in cases:
        domain, text = case["domain"], case["text"]
        trace = {"capture_pairs": True}
        result = workflow.search(text, domain, trace=trace)
        if "matrix" not in trace:
            continue
        ids = trace["candidate_ids"]
        matrix = section_features(workflow.rank, trace["ranked_text"], trace["matrix"], ids)
        gold = np.asarray([index >= 0 and sources[index] in case["targets"] for index in ids])
        shortlist = []
        if case["fold"] == "fit" and gold.any():
            positions = {index: pos for pos, index in enumerate(ids) if index >= 0}
            shortlist = list(dict.fromkeys([positions[index] for index in trace["reranked"][:20]]
                                          + np.flatnonzero(gold).tolist()))
        guide = np.full(PAIR_LIMIT, -100.0, dtype=np.float32)
        if shortlist:
            guide[shortlist] = teacher.score(text, [workflow.catalog.rows[ids[pos]] for pos in shortlist])
        baseline = next((rank for rank, hit in enumerate(result["hits"], 1) if hit["id"] in case["targets"]), 0)
        packets.append((case, ids, matrix, gold, guide, baseline))
    return packets


def train_domain(workflow, teacher, cases, output, manifest, domain):
    import torch
    from torch import nn

    packets = collect(workflow, teacher, cases)
    fit = [k for k, p in enumerate(packets) if p[0]["fold"] == "fit" and p[3].any()]
    validation = [k for k, p in enumerate(packets) if p[0]["fold"] == "select"]
    if len(fit) < 20 or len(validation) < 10:
        raise ValueError(f"Too few development pairs for {domain}: {len(fit)}, {len(validation)}")
    x = torch.from_numpy(np.stack([p[2] for p in packets]).transpose(0, 2, 1)[:, :, None].copy())
    valid = torch.from_numpy(np.stack([p[1] >= 0 for p in packets]))
    gold = torch.from_numpy(np.stack([p[3] for p in packets]))
    hints = torch.from_numpy(np.stack([p[4] for p in packets]))
    scored = hints > -90

    torch.manual_seed(7238)
    model = nn.Sequential(nn.Conv2d(x.shape[1], 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))

    class Residual(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers

        def forward(self, values):
            return (3.0 * values[:, :1] + self.layers(values)).reshape(-1, PAIR_LIMIT)

    net = Residual(model)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.003)
    train_ids = torch.tensor(fit, dtype=torch.long)
    baseline = evaluated([packets[index][-1] for index in validation])
    best = None
    history = []
    for epoch in range(1, 21):
        net.train()
        for batch in train_ids[torch.randperm(len(train_ids))].split(16):
            logits = net(x[batch])
            masked = logits.masked_fill(~valid[batch], -100.0)
            supervised = (masked.logsumexp(1) - masked.masked_fill(~gold[batch], -100.0).logsumexp(1)).mean()
            teacher_dist = (hints[batch] / 2.0).softmax(1)
            student_log = (logits.masked_fill(~scored[batch], -100.0) / 2.0).log_softmax(1)
            distillation = (teacher_dist * (teacher_dist.clamp_min(1e-12).log() - student_log)).sum(1).mean()
            opt.zero_grad()
            (supervised + 0.25 * distillation).backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            vectors = net(x[validation]).numpy()
        ranks = []
        for k, scores in zip(validation, vectors):
            case, ids = packets[k][:2]
            present = ids >= 0
            ranked = ids[present][np.lexsort((ids[present], -scores[present]))]
            ranks.append(relevant_rank(ranked, workflow.rank.sources, case["targets"]))
        result = evaluated(ranks)
        eligible = result["hit10"] >= baseline["hit10"] and result["mrr10"] > baseline["mrr10"]
        history.append({"epoch": epoch, "eligible": eligible, **result})
        key = (eligible, result["mrr10"], result["hit10"], -epoch)
        if best is None or key > best[0]:
            best = (key, history[-1], {name: weight.detach().clone() for name, weight in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    output.mkdir()
    path = output / "model.onnx"
    torch.onnx.export(net, torch.zeros((1, x.shape[1], 1, PAIR_LIMIT)), str(path),
                      input_names=["pairs"], output_names=["ranking_scores"], opset_version=9, dynamo=False)
    details = {
        "scope": "development only", "domain": domain, "manifest_sha256": digest(manifest),
        "catalog_sha256": workflow.catalog.revision, "teacher_revision": MINILM,
        "fit": len(fit), "validation": len(validation), "baseline": baseline,
        "eligible": best[0][0], "selected": best[1], "history": history,
        "parameters": sum(weight.numel() for weight in net.parameters()), "model_sha256": digest(path),
    }
    write_json(output / "training.json", details)
    print(domain, json.dumps({name: value for name, value in details.items() if name != "history"}), flush=True)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir()
    teacher = MiniLM(args.device)
    workflow = open_search(args.root, "cpu", ranking="scoped")
    for domain in ("manufacturing", "store_security"):
        cases = get_case_rows(args.manifest, ["fit", "select"], domain)
        train_domain(workflow, teacher, cases, args.output / domain, args.manifest, domain)
