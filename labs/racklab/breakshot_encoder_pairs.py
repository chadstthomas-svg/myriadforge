"""Collect paired FP32/NCS1 encoder activations for device-robust head training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from local_graphs import Graphs, digest

FRAMES = 16
STEP = 512 * FRAMES


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def encoder(root, backend):
    mini = root.parent
    sys.path.insert(0, str(mini))
    from native import ncs1_paths, windows_usb_identity

    def prepare():
        identity = windows_usb_identity("ncs1")
        ncs1_paths.setup()
        return identity

    graphs = Graphs(backend, prepare)
    acoustic = root / "split-16/acoustic"
    model = graphs.load(acoustic / "model.onnx", acoustic / "ir/model")
    return graphs.identity, model


def choose_training(root):
    mini, hold = root.parent, root.parent.parent
    reports = read(mini / "development.json")
    source = read(hold / "voxconverse-test-v1/stream16/residual-v10/partition.json")
    folders = {r["manifest_sha256"]: hold / r["name"] / "audio" for r in source["sources"][:3]}
    for track in reports["sources"]:
        manifest = mini / track["manifest"]
        if digest(manifest) != track["new_manifest_sha256"]:
            raise ValueError("Source split digest changed")
        training = [r for r in map(json.loads, manifest.read_bytes().splitlines()) if r["fold"] == "train"]
        folder = folders.get(track["source_sha256"], hold / "desed-dev-v2/mixtures")
        indices = np.linspace(0, len(training) - 1, 92 if track["domain"] == "room" else 6, dtype=int)
        for i in indices:
            row = training[i]
            file = folder / row["file"]
            if digest(file) != row["wav_sha256"]:
                raise ValueError("Audio digest changed")
            yield row["id"], file, row["samples"] if track["domain"] == "room" else 16 * STEP


def gather(root, output):
    _, model = encoder(root, "cpu")
    from tiny_frontend import input_block, load_wave, magnitudes

    grams, clean, count, groups = [], [], [], []
    for name, file, limit in choose_training(root):
        audio = load_wave(file)[:limit]
        # The indoor mixtures share a source clip across different overlay conditions.
        group = name.rsplit("-", 1)[0] if name.startswith("mix-") else name
        for offset in range(0, len(audio), STEP):
            block, valid = input_block(audio, offset, FRAMES)
            features = magnitudes(block)
            result = model({"features": features}).reshape(128, FRAMES)
            grams.append(features[0])
            clean.append(result)
            count.append(valid)
            groups.append(group)
    with output.open("xb") as source:
        np.savez_compressed(source, inputs=grams, clean=clean, valid=count, groups=groups)
    print("Captured", len(grams), "training-split blocks from", len(set(groups)), "sources", flush=True)


def device(root, probes, validation, output):
    identity, model = encoder(root, "ncs1")
    with np.load(probes, allow_pickle=False) as pack:
        training = pack["inputs"]
    with np.load(validation, allow_pickle=False) as pack:
        independent = pack["blocks"][:, :129].copy()

    def measure(inputs):
        features = []
        for i, block in enumerate(inputs, 1):
            value = model({"features": block[None]}).reshape(128, FRAMES)
            if not np.isfinite(value).all():
                raise RuntimeError("Invalid native features")
            features.append(value)
            if i % 500 == 0:
                print(i, "of", len(inputs), "encoder calls", flush=True)
        return np.stack(features)

    result = measure(training)
    hold = measure(independent)
    with output.open("xb") as file:
        np.savez_compressed(file, calibration=result, validation=hold,
                            calibration_sha=digest(probes), validation_sha=digest(validation),
                            identity=json.dumps(identity))
    print("Saved", len(result), "calibration and", len(hold), "independent packets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "device"))
    parser.add_argument("root", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--device-output", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        gather(args.root, args.probes)
    elif args.validation and args.device_output:
        device(args.root, args.probes, args.validation, args.device_output)
    else:
        parser.error("device requires validation probes and a distinct output")


if __name__ == "__main__":
    main()
