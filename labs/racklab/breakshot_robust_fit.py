"""Fit and screen an acoustic projection against measured NCS1 feature errors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from local_graphs import digest

LOW = 0.05
SPAN = 0.94
THRESHOLD = 0.75
PENALTIES = (0., .005, .02, .08, .32, 1.28, 5.12)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def heads(root):
    return load(root / "state-16/weights.npz")


def rollout(weight, acoustic, initial):
    from scipy.special import expit

    x = acoustic.transpose(0, 2, 1)
    z = np.tanh(x @ weight["input_weight"].T + weight["input_bias"])
    retention = LOW + SPAN * expit(z @ weight["gate_weight"].T + weight["gate_bias"])
    state = initial.copy()
    trace = np.empty_like(z)
    for i in range(z.shape[1]):
        keep = retention[:, i]
        state = keep * state + (1.0 - keep) * z[:, i]
        trace[:, i] = state
    p = expit(np.concatenate((z, trace), axis=-1) @ weight["output_weight"] + weight["output_bias"])
    return p, trace


def differences(weight, cpu, device, state, valid, original=None):
    baseline_p, baseline_h = rollout(weight, cpu, state)
    p, h = rollout(weight, device, state)
    mask = np.arange(cpu.shape[2])[None] < valid[:, None]
    dp = np.abs(p[mask] - baseline_p[mask])
    dh = np.abs(h[mask] - baseline_h[mask])
    counts = {"frames": int(mask.sum()), "threshold_differences": int(np.sum((p[mask] >= THRESHOLD)
              != (baseline_p[mask] >= THRESHOLD))), "posterior_p95": float(np.percentile(dp, 95)),
              "posterior_max": float(dp.max()), "state_p95": float(np.percentile(dh, 95)),
              "state_max": float(dh.max())}
    if original:
        score, _ = rollout(original, cpu, state)
        counts["fp32_projection_distortion_p95"] = float(np.percentile(np.abs(score[mask]-baseline_p[mask]), 95))
    return counts


def fit(original, clean, native, count, mask, amount):
    frame_mask = np.arange(clean.shape[2])[None] < count[:, None]
    select = frame_mask & mask[:, None]
    signal = clean.transpose(0, 2, 1)[select].astype(np.float64)
    noisy = native.transpose(0, 2, 1)[select].astype(np.float64)
    mean = signal.mean(axis=0)
    scaling = np.maximum(signal.std(axis=0), 0.25)
    x = (signal - mean) / scaling
    d = (signal - noisy) / scaling
    innovation = np.linalg.norm(d, axis=1)
    scale = max(float(np.quantile(innovation, .95)), 1e-6)
    boost = np.minimum(50., 1 + 5 * (innovation / scale) ** 2)
    covariance = (x.T @ x) / len(x)
    weighted = d * np.sqrt(boost[:, None])
    error = (weighted.T @ weighted) / len(x)
    if np.trace(error) <= 0.0:
        raise ValueError("Native features equal the reference")
    pen = error * np.trace(covariance) / np.trace(error)
    anchor = covariance + .002 * np.eye(x.shape[1])
    original_normalized = (original["input_weight"] * scaling).T
    adjustment = np.linalg.solve(anchor + amount * pen, anchor @ original_normalized).T / scaling
    offset = original["input_bias"] + (original["input_weight"] - adjustment) @ mean
    return {**original, "input_weight": adjustment.astype(np.float32), "input_bias": offset.astype(np.float32)}


def evaluate_quality(root, original, candidate):
    sys.path.insert(0, str(root))
    from train_acoustic import corpus, prior, timelines

    partition, _ = corpus()
    validation = partition["validation"]
    old = prior.report(validation, timelines(validation, original), THRESHOLD)
    new = prior.report(validation, timelines(validation, candidate), THRESHOLD)
    return {"baseline": old, "candidate": new}


def export(root, output, weight):
    import onnx
    from onnx import numpy_helper

    base = root / "slice-fused-height-16/model.onnx"
    graph = onnx.load(base)
    found = set()
    for tensor in graph.graph.initializer:
        if tensor.name not in ("cell_projected_w", "cell_projected_b"):
            continue
        value = numpy_helper.to_array(tensor).copy()
        if tensor.name.endswith("_w"):
            value[:, :128, 0, 0] = weight["input_weight"]
        else:
            value[...] = weight["input_bias"]
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
        found.add(tensor.name)
    if len(found) != 2:
        raise ValueError("Unexpected projection in slice export")
    onnx.checker.check_model(graph)
    with output.open("xb") as stream:
        stream.write(graph.SerializeToString())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("validation_inputs", type=Path)
    args = cli.parse_args()
    root, directory = args.root, args.output
    calibration_path = directory / "calibration.npz"
    hardware = directory / "physical.npz"
    probe = load(calibration_path)
    paired = load(hardware)
    validation = load(args.validation_inputs)
    if (str(paired["calibration_sha"]) != digest(calibration_path)
            or str(paired["validation_sha"]) != digest(args.validation_inputs)):
        raise ValueError("Physical feature input digests changed")
    control = heads(root)
    x, n, valid = probe["clean"], paired["calibration"], probe["valid"]
    def selection(group):
        return sha256(("robust-acoustics-v1/" + group).encode()).digest()[0] % 4 == 0

    selected_sources = np.asarray([selection(str(group)) for group in probe["groups"]])
    fit_sources = ~selected_sources
    if not selected_sources.any() or not fit_sources.any():
        raise ValueError("Missing source split")
    source_sets = (set(probe["groups"][selected_sources]), set(probe["groups"][fit_sources]))
    assert source_sets[0].isdisjoint(source_sets[1])
    validation_groups = {str(key).rsplit(":", 1)[0] for key in validation["ids"]}
    validation_groups = {key.rsplit("-", 1)[0] if key.startswith("mix-") else key for key in validation_groups}
    if (source_sets[0] | source_sets[1]) & validation_groups:
        raise ValueError("Independent probes overlap calibration audio")
    seeds = np.zeros((int(selected_sources.sum()), 16), np.float32)
    selections = []
    base = differences(control, x[selected_sources], n[selected_sources], seeds, valid[selected_sources])
    best = None
    for value in PENALTIES:
        trained = fit(control, x, n, valid, fit_sources, value)
        score = differences(trained, x[selected_sources], n[selected_sources], seeds,
                            valid[selected_sources], control)
        allowed = (value > 0 and score["fp32_projection_distortion_p95"] <= .025
                   and score["threshold_differences"] <= base["threshold_differences"]
                   and score["state_max"] < base["state_max"])
        ranking = (not allowed, score["state_max"], score["state_p95"])
        selections.append({"penalty": value, "within_selection_rule": allowed, **score})
        if value > 0 and (best is None or ranking < best[0]):
            best = (ranking, value, trained)
    summary = {"fit_sources": len(source_sets[1]), "selection_sources": len(source_sets[0]),
               "selection_baseline": base, "choices": selections, "selected_penalty": best[1],
               "selection_passed": not best[0][0], "physical_sha256": digest(hardware)}
    prior = validation["blocks"][:, 129:, 0, 0]
    args_v = validation["latents"] if "latents" in validation else validation["encoded"]
    raw = paired["validation"]
    candidate = best[2]
    independent = {"baseline": differences(control, args_v, raw, prior, validation["valid"]),
                   "candidate": differences(candidate, args_v, raw, prior, validation["valid"], control)}
    summary["independent"] = independent
    print(json.dumps({"choices": selections, "independent": independent}, indent=2), flush=True)
    summary["development_quality"] = evaluate_quality(root, control, candidate)
    export(root, directory / "model.onnx", candidate)
    summary["onnx_sha256"] = digest(directory / "model.onnx")
    with (directory / "weights.npz").open("xb") as file:
        np.savez_compressed(file, **candidate)
    with (directory / "fit.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(summary["development_quality"], indent=2), flush=True)


if __name__ == "__main__":
    main()
