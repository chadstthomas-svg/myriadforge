"""Replay the robust BreakShot graph with its own carried state on each backend."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from local_graphs import digest

FRAMES = 16
WIDTH = 16
STRIDE = 512 * FRAMES
THRESHOLD = .75


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(path, report):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def replay(root, experiment, backend, dataset):
    sys.path.insert(0, str(root))
    from audit_slice_stream import runtime, sources
    from tiny_frontend import input_block, load_wave, magnitudes

    model = experiment / "model.onnx"
    manifest = read(experiment / "fit.json")
    if digest(model) != manifest["onnx_sha256"]:
        raise ValueError("Selected model hash changed")
    if dataset:
        manifest_file = dataset / "manifest.jsonl"
        if digest(manifest_file) != read(dataset / "freeze.json")["manifest_sha256"]:
            raise ValueError("Indoor regression manifest changed")
        parts = []
        for row in map(json.loads, manifest_file.read_bytes().splitlines()):
            clip = dataset / "audio" / row["file"]
            if digest(clip) != row["wav_sha256"]:
                raise ValueError("Audio hash changed")
            parts.append((row["id"], clip, row["samples"]))
        key = "indoor-regression"
    else:
        parts = sources()
        key = "rolling-development"
    identity, predict = runtime(backend, experiment)
    output, meta, processing = [], [], []
    for index, (case_id, path, limit) in enumerate(parts, 1):
        pcm = load_wave(path)[:limit]
        state = np.zeros(WIDTH, np.float32)
        track = []
        blocks = 0
        for at in range(0, len(pcm), STRIDE):
            start = perf_counter_ns()
            signal, valid = input_block(pcm, at, FRAMES)
            ac = magnitudes(signal)
            history = np.broadcast_to(state[None, :, None, None], (1, WIDTH, FRAMES, 4))
            values = predict(np.concatenate((ac, history), axis=1)).astype(np.float32)
            values = values.reshape(WIDTH + 1, FRAMES)[:, :valid]
            if not np.isfinite(values).all() or (values[0] < 0).any() or (values[0] > 1).any():
                raise RuntimeError("Invalid posterior or recurrent state")
            state = values[1:, -1].copy()
            processing.append((perf_counter_ns() - start) / 1e6)
            track.append(values)
            blocks += 1
        record = np.concatenate(track, axis=1)
        output.append(record)
        meta.append({"id": case_id, "frames": record.shape[1], "blocks": blocks})
        if index % 100 == 0:
            print(index, "recordings", flush=True)
    data = np.concatenate(output, axis=1)
    file = experiment / (key + "-" + backend + ".npz")
    with file.open("xb") as handle:
        np.savez_compressed(handle, timeline=data, meta=json.dumps(meta))
    report = {**identity, "onnx_sha256": digest(model), "timeline_sha256": digest(file),
              "backend": backend, "threshold": THRESHOLD, "recordings": len(meta),
              "frames": data.shape[1], "blocks": len(processing),
              "p95_pcm_to_posterior_ms": float(np.percentile(processing[1:], 95))}
    if backend == "ncs1":
        control_path = experiment / (key + "-cpu.npz")
        control_report = read(control_path.with_suffix(".json"))
        if digest(control_path) != control_report["timeline_sha256"] or control_report["onnx_sha256"] != digest(model):
            raise ValueError("CPU control did not use the selected model")
        with np.load(control_path, allow_pickle=False) as control:
            if json.loads(str(control["meta"])) != meta:
                raise ValueError("CPU and NCS1 used different packets")
            expected = control["timeline"]
        delta = np.abs(data - expected)
        agreement = int(np.sum((data[0] >= THRESHOLD) == (expected[0] >= THRESHOLD)))
        sp95 = float(np.percentile(delta[0], 95))
        state = float(np.max(delta[1:]))
        report.update(same_at_threshold=agreement, posterior_p95=sp95, state_max=state,
                      state_p95=float(np.percentile(delta[1:], 95)),
                      passes=agreement/data.shape[1] >= .999 and sp95 <= .017 and state <= .025)
    snapshot(file.with_suffix(".json"), report)
    print(report, flush=True)


def score(root, experiment, dataset):
    sys.path.insert(0, str(root.parents[1] / "voxconverse-test-v1"))
    from score_vox import get_speech_timestamps_from_probs, one

    manifest_file = dataset / "manifest.jsonl"
    if digest(manifest_file) != read(dataset / "freeze.json")["manifest_sha256"]:
        raise ValueError("Indoor regression manifest changed")
    rows = list(map(json.loads, manifest_file.read_bytes().splitlines()))
    evidence = {}
    for backend in ("cpu", "ncs1"):
        source = experiment / ("indoor-regression-" + backend + ".npz")
        details = read(source.with_suffix(".json"))
        if digest(source) != details["timeline_sha256"]:
            raise ValueError("Indoor timeline digest changed")
        with np.load(source, allow_pickle=False) as raw:
            recordings = json.loads(str(raw["meta"]))
            probabilities = raw["timeline"][0]
        if [r["id"] for r in recordings] != [r["id"] for r in rows]:
            raise ValueError("Indoor regression clips changed")
        offset = 0
        totals = defaultdict(int)
        for recording, row in zip(recordings, rows):
            size = recording["frames"]
            if size != (row["samples"]+511)//512:
                raise ValueError("Timeline has an invalid size")
            stamps = get_speech_timestamps_from_probs(
                probabilities[offset:offset+size].tolist(), threshold=THRESHOLD,
                audio_length_samples=row["samples"])
            measured = one(row, [(r["start"], r["end"]) for r in stamps])
            for name in ("expected_events", "missed_events", "false_wakes", "truth", "covered"):
                totals[name] += measured[name]
            offset += size
        evidence[backend] = {**details, **totals, "detected": totals["expected_events"]-totals["missed_events"]}
    snapshot(experiment / "indoor-regression-quality.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "ncs1", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--indoor", type=Path)
    args = parser.parse_args()
    if args.mode == "score":
        if not args.indoor:
            parser.error("Score requires the indoor regression directory")
        score(args.root, args.output, args.indoor)
    else:
        replay(args.root, args.output, args.mode, args.indoor)


if __name__ == "__main__":
    main()
