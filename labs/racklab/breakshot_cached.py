"""Verify BreakShot with a bounded cache of frame features and a native scan."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from breakshot import FRAME, Stream
from breakshot_bounded import THRESHOLD, compare, save, timeline
from breakshot_bounded_export import STEP_FRAMES, WIDTH
from local_graphs import Graphs, digest


class FeatureCache:
    def __init__(self, frontend, transform, scan, history):
        self.frame, self.magnitudes = frontend
        self.transform = transform
        self.scan = scan
        self.history = history
        self.reset()

    def reset(self):
        self.past = np.empty((1, 2*WIDTH, 0, 1), dtype=np.float32)

    def __call__(self, pcm, previous, previous_context):
        block, count = self.frame(pcm)
        if len(previous):
            block[0, :64] = previous[-64:]
        features = self.transform({"packet": self.magnitudes(block[:STEP_FRAMES])})
        if features.shape != (1, 2*WIDTH, STEP_FRAMES, 1) or not np.isfinite(features).all():
            raise RuntimeError("Invalid acoustic frame features")
        total = self.history + STEP_FRAMES
        packet = np.zeros((1, 2*WIDTH, total, 1), dtype=np.float32)
        packet[:, WIDTH:] = 1.0
        prior = self.past.shape[2]
        packet[:, :, self.history-prior:self.history] = self.past
        packet[:, :, self.history:] = features
        complete = self.scan({"packet": packet}).reshape(-1)
        if complete.shape != (total,) or not np.isfinite(complete).all():
            raise RuntimeError("Invalid cached scan")
        self.past = np.concatenate((self.past, features[:, :, :count]), axis=2)[:, :, -self.history:].copy()
        return complete[self.history:self.history+count]


class CachedStream(Stream):
    def __init__(self, cache):
        self.cache = cache
        block = STEP_FRAMES * FRAME
        super().__init__(cache, onset=THRESHOLD, block=block, history_samples=block)

    def reset(self):
        super().reset()
        self.cache.reset()


def open_cached(root, artifact, backend):
    sys.path[:0] = [str(root), str(root.parent)]
    from native import ncs1_paths, windows_usb_identity
    from tiny_frontend import frame, magnitudes

    cfg = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    bound = cfg["history_frames"]
    if bound not in (128, 160, 192) or cfg["block_frames"] != STEP_FRAMES:
        raise ValueError("The finite scan has an untested layout")

    def prepare():
        result = windows_usb_identity("ncs1")
        ncs1_paths.setup()
        return result

    graphs = Graphs(backend, prepare)
    parts = {}
    for stage, port in (("encoder", "frame_features"), ("scan", "cell_probability")):
        path = artifact / stage
        model = path / "model.onnx"
        if digest(model) != cfg["graph_sha256"][stage]:
            raise ValueError("The {} graph digest changed".format(stage))
        parts[stage] = graphs.load(model, path / "ir/model", output=port, packed=True)
    work = FeatureCache((frame, magnitudes), parts["encoder"], parts["scan"], bound)
    return CachedStream(work), graphs.identity


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend", choices=("cpu", "ncs1"))
    cli.add_argument("root", type=Path)
    cli.add_argument("artifact", type=Path)
    cli.add_argument("--carried", type=Path)
    args = cli.parse_args()
    data, events, p95, authority = timeline(args.root, args.artifact, args.backend, opener=open_cached)
    previous = args.artifact / "development-cpu.npz"
    if args.backend == "cpu":
        if args.carried is None:
            cli.error("--carried is required when comparing CPU time limits")
        with np.load(args.carried, allow_pickle=False) as record:
            reference = record["timeline"][0]
            records = [(r["id"], r["frames"]) for r in json.loads(str(record["meta"]))]
        with previous.open("xb") as f:
            np.savez_compressed(f, data=data, recordings=json.dumps(events))
    else:
        with np.load(previous, allow_pickle=False) as record:
            reference = record["data"]
            records = [tuple(pair) for pair in json.loads(str(record["recordings"]))]
    if records != events:
        raise ValueError("The compared streams used different audio")
    result = {**authority, **compare(data, reference), "processing_p95_ms": p95,
              "control": "carried FP32" if args.backend == "cpu" else "cached FP32"}
    save(args.artifact / ("development-" + args.backend + ".json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
