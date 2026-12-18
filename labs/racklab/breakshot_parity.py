"""Verify short-block static graph parity on fixed indoor development recordings."""
import argparse
import json
from pathlib import Path

import numpy as np

from breakshot import open_stream
from breakshot_replay import replay_file
from local_graphs import digest

ONSET = 0.85


def timeline(root, data, variants, backend, frames):
    stream, identity = open_stream(root, backend, frames=frames, variants=variants)
    manifest = data / "manifest.jsonl"
    freeze = json.loads((data / "freeze.json").read_text(encoding="utf-8"))
    if digest(manifest) != freeze["manifest_sha256"]:
        raise ValueError("Manifest digest changed")
    rows = list(map(json.loads, manifest.read_bytes().splitlines()))
    values = []
    infer = stream.posterior

    def observe(*inputs):
        value = infer(*inputs)
        values.extend(value.tolist())
        return value

    stream.posterior = observe
    chosen = [rows[i] for i in np.linspace(0, len(rows) - 1, 24, dtype=int)]
    for row in chosen:
        wav = data / "audio" / row["file"]
        if digest(wav) != row["wav_sha256"]:
            raise ValueError("Recording changed")
        replay_file(wav, stream)
    return np.asarray(values, dtype=np.float32), identity, [r["id"] for r in chosen]


def metrics(actual, ref):
    if actual.shape != ref.shape or not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise ValueError("Frame count or numeric mismatch")
    delta = np.abs(actual - ref)
    return {"frames": len(ref), "same_at_onset": int(np.sum((actual >= ONSET) == (ref >= ONSET))),
            "posterior_abs_p95": float(np.percentile(delta, 95)), "posterior_abs_max": float(delta.max())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("variants", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", required=True, choices=("cpu", "ncs1"))
    args = cli.parse_args()
    values, identity, ids = timeline(args.root, args.data, args.variants, args.backend, 8)
    ref_file = args.output / "short-parity-fp32.npz"
    if args.backend == "cpu":
        ref, _, prior_ids = timeline(args.root, args.data, args.variants, "cpu", 16)
        if ids != prior_ids:
            raise ValueError("CPU schedules must use the same audio")
        with ref_file.open("xb") as file:
            np.savez_compressed(file, ids=ids, scores=values)
        against = "same weights, 512 ms CPU"
    else:
        with np.load(ref_file, allow_pickle=False) as raw:
            if raw["ids"].tolist() != ids:
                raise ValueError("Device schedule must use the same audio")
            ref = raw["scores"]
        against = "same graph and schedule, 256 ms CPU"
    report = {**identity, **metrics(values, ref), "against": against, "recordings": ids}
    path = args.output / ("short-parity-" + args.backend + ".json")
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "recordings"}, indent=2))


if __name__ == "__main__":
    main()
