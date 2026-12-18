"""Train only the 33 speech readout weights over the precision-robust state."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from breakshot_robust_fit import load
from local_graphs import digest

STRIDE = 64
THRESHOLDS = (.60, .65, .70, .75, .80, .85)


def states(weight, values):
    x = np.asarray(values, dtype=np.float32)
    z = np.tanh(np.einsum("tf,hf->th", x, weight["input_weight"], optimize=False) + weight["input_bias"])
    a = .05 + .94 * expit(np.einsum("th,dh->td", z, weight["gate_weight"], optimize=False) + weight["gate_bias"])
    tail = (-len(z)) % STRIDE
    hold = np.pad(a.astype(np.float64), ((0, tail), (0, 0)), constant_values=1.).reshape(-1, STRIDE, z.shape[1])
    inject = np.pad((1-a)*z, ((0, tail), (0, 0))).reshape(hold.shape).astype(np.float64)
    suffix = np.cumprod(hold, axis=1)
    run = suffix * np.cumsum(inject / suffix, axis=1)
    save = np.zeros(z.shape[1], np.float64)
    for i in range(len(run)):
        run[i] += suffix[i] * save
        save = run[i, -1].copy()
    return np.concatenate((z, run.reshape(-1, z.shape[1])[:len(z)].astype(np.float32)), axis=1)


def prepared(data, weight):
    return {domain: [(row, states(weight, x), posterior, labels) for row, x, posterior, labels in clips]
            for domain, clips in data.items()}


def timeline(part, weights, bias):
    return {domain: {r["id"]: expit(np.einsum("ti,i->t", inputs, weights, optimize=False) + bias).tolist()
                     for r, inputs, _, _ in clips} for domain, clips in part.items()}


def fit(args):
    import torch
    from torch import nn
    from torch.nn.functional import avg_pool1d, binary_cross_entropy_with_logits

    sys.path.insert(0, str(args.root))
    from train_acoustic import corpus, prior, meets, quality

    original = load(args.input / "weights.npz")
    torch.manual_seed(27641)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = corpus()
    train = prepared(groups["train"], original)
    select = prepared(groups["selection"], original)
    architecture = {"weights": original["output_weight"], "bias": original["output_bias"]}
    baseline = prior.report(select, timeline(select, architecture["weights"], architecture["bias"]), .75)
    v7 = prior.read(args.root / "training.json")["v7"]
    items = []
    strata = {}
    for domain, packs in train.items():
        for _, x, mentor, label in packs:
            for start in range(0, len(x)-STRIDE+1, STRIDE):
                views = label[start:start+STRIDE]
                if not (views >= 0).any():
                    continue
                key = (domain, bool((views > 0).any()))
                strata.setdefault(key, []).append(len(items))
                items.append((x[start:start+STRIDE], mentor[start:start+STRIDE], views))
    xx, yy, zz = (torch.as_tensor(np.stack(v), dtype=torch.float32, device=device) for v in zip(*items))
    pools = [torch.as_tensor(i, dtype=torch.int64, device=device) for _, i in sorted(strata.items())]
    history = []
    best = None
    for quiet_weight in (1.0, 1.35):
        model = nn.Linear(xx.shape[-1], 1).to(device)
        anchor = torch.from_numpy(architecture["weights"]).to(device)
        with torch.no_grad():
            model.weight.copy_(anchor[None])
            model.bias.copy_(torch.as_tensor(architecture["bias"], device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.002)
        for epoch in range(1, 13):
            for _ in range(64):
                take = torch.cat([pool[torch.randint(len(pool), (20,), device=device)] for pool in pools])
                scores = model(xx[take]).squeeze(-1)
                truth = zz[take]
                ref = yy[take]
                desired = torch.where(truth >= 0, .60 * ref + .40 * truth, ref)
                solid = torch.where(truth == 0, quiet_weight, 1.0)
                centre = binary_cross_entropy_with_logits(scores, desired, weight=solid)
                aggregate = avg_pool1d(scores.sigmoid()[:, None], 8, stride=4)
                target = avg_pool1d(desired[:, None], 8, stride=4)
                loss = centre + .7 * (aggregate-target).square().mean() + .002 * (model.weight[0]-anchor).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch not in (4, 8, 12):
                continue
            w = model.weight[0].detach().cpu().numpy().copy()
            b = model.bias.detach().cpu().numpy().copy()
            table = timeline(select, w, b)
            for onset in THRESHOLDS:
                measured = prior.report(select, table, onset)
                eligible = meets(measured, baseline) and meets(measured, v7["selection"])
                priority = (eligible, quality(measured))
                item = {"quiet_weight": quiet_weight, "epoch": epoch, "onset": onset,
                        "selection_eligible": eligible, "metrics": measured}
                history.append(item)
                if best is None or priority > best[0]:
                    best = (priority, item, w, b)
            print(quiet_weight, epoch, "best", best[0], flush=True)
    _, choice, w, b = best
    validation = prepared(groups["validation"], original)
    control = prior.report(validation, timeline(validation, architecture["weights"], architecture["bias"]), .75)
    measured = prior.report(validation, timeline(validation, w, b), choice["onset"])
    eligible = choice["selection_eligible"] and meets(measured, control) and meets(measured, v7["validation"])
    result = {"readout_parameters": len(w) + len(b), "training_windows": len(items),
              "projection_weights_sha256": digest(args.input / "weights.npz"),
              "selection": choice, "baseline_selection": baseline, "validation": measured,
              "baseline_validation": control, "eligible": eligible, "history": history}
    if eligible:
        params = {**original, "output_weight": w, "output_bias": b}
        with (args.output / "weights.npz").open("xb") as file:
            np.savez_compressed(file, **params)
    with (args.output / "readout.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
