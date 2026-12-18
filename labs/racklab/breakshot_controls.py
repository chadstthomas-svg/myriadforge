"""Disentangle input/weight rounding from device arithmetic in the acoustic head."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from local_graphs import Graphs, digest

TIME = 16
WIDTH = 16
FREQUENCY = 4


def open_components(root, backend):
    sys.path[:0] = [str(root), str(root.parent)]
    from native import ncs1_paths, windows_usb_identity

    def prepare():
        identity = windows_usb_identity("ncs1")
        ncs1_paths.setup()
        return identity

    graphs = Graphs(backend, prepare)
    fused_artifact = root / "slice-fused-height-16"
    acoustic = root / "split-16/acoustic"
    head = root / "slice-head"
    fused = graphs.load(fused_artifact / "model.onnx", fused_artifact / "ir/model",
                        output="cell_packet_out", packed=True)
    encoder = graphs.load(acoustic / "model.onnx", acoustic / "ir/model")
    decoder = graphs.load(head / "model.onnx", head / "ir/model", output="packet_out")

    def decode(feature, state):
        prior = np.broadcast_to(state[:, None], (WIDTH, TIME))
        combined = np.concatenate((feature, prior), axis=0)[None, :, None, :]
        return decoder({"packet": combined}).reshape(WIDTH + 1, TIME)

    def encode(audio):
        return encoder({"features": audio}).reshape(128, TIME)

    return graphs.identity, fused, encode, decode


def gather(root, output):
    sys.path[:0] = [str(root), str(root.parent)]
    from audit_slice_stream import sources
    from tiny_frontend import input_block, load_wave, magnitudes

    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort

    _, fused, encode, decode = open_components(root, "cpu")
    model = onnx.load(root / "slice-fused-height-16/model.onnx")
    for weight in model.graph.initializer:
        source = numpy_helper.to_array(weight)
        if source.dtype == np.float32:
            clean = source.astype(np.float16).astype(np.float32)
            weight.CopyFrom(numpy_helper.from_array(clean, weight.name))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    rounded = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    keys, packets, fps, half, embedding, split_head, lengths = [], [], [], [], [], [], []
    for name, path, limit in sources():
        pcm = load_wave(path)[:limit]
        state = np.zeros(WIDTH, np.float32)
        for start in range(0, len(pcm), TIME * 512):
            chunk, valid = input_block(pcm, start, TIME)
            audio = magnitudes(chunk)
            history = np.broadcast_to(state[None, :, None, None], (1, WIDTH, TIME, FREQUENCY))
            block = np.concatenate((audio, history), axis=1)
            control = fused({"packet": block}).reshape(WIDTH + 1, TIME)
            limited = rounded.run(["cell_packet_out"], {"packet": block.astype(np.float16).astype(np.float32)})
            feature = encode(audio)
            split_prediction = decode(feature, state)
            state = control[1:, valid - 1].copy()
            packets.append(block)
            fps.append(control)
            half.append(limited[0].reshape(WIDTH + 1, TIME))
            embedding.append(feature)
            split_head.append(split_prediction)
            lengths.append(valid)
            keys.append("{}:{}".format(name, start))
    with output.open("xb") as file:
        np.savez_compressed(file, blocks=np.concatenate(packets), ids=keys, valid=lengths,
                            fp32=fps, rounded=half, encoded=embedding, head=split_head)
    print("Captured", len(packets), "matched-state development blocks", flush=True)


def profile(root, probes, output):
    identity, fused, encode, decode = open_components(root, "ncs1")
    with np.load(probes, allow_pickle=False) as saved:
        blocks, names, valid = saved["blocks"], saved["ids"], saved["valid"]
        baseline, rounded, feature, split_head = saved["fp32"], saved["rounded"], saved["encoded"], saved["head"]
    data = []
    for i, x in enumerate(blocks):
        prediction = fused({"packet": x[None]}).reshape(WIDTH + 1, TIME)
        prior = x[129:, 0, 0]
        encoder = encode(x[None, :129])
        composed = decode(encoder, prior)
        head_only = decode(feature[i], prior)
        n = int(valid[i])

        def peaks(values, ref):
            peak = np.abs(values[:, :n] - ref[:, :n])
            if not np.isfinite(peak).all():
                raise FloatingPointError("Non-finite diagnostic output")
            return {"posterior": float(peak[0].max()), "state": float(peak[1:].max())}

        data.append({
            "id": str(names[i]), "fused_ncs1_vs_fp32": peaks(prediction, baseline[i]),
            "rounded_cpu_vs_fp32": peaks(rounded[i], baseline[i]),
            "native_head_with_clean_features": peaks(head_only, split_head[i]),
            "split_ncs1_vs_same_topology_cpu": peaks(composed, split_head[i]),
            "acoustic_max_abs": float(np.abs(encoder[:, :n] - feature[i, :, :n]).max()),
        })
    field = "fused_ncs1_vs_fp32"
    worst = sorted(data, key=lambda x: -x[field]["state"])[:16]
    details = {**identity, "scope": "matched-prior development controls", "probes_sha256": digest(probes),
               "blocks": len(data), "worst": worst, "rows": data}
    with output.open("x", encoding="utf-8") as file:
        json.dump(details, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({k: v for k, v in details.items() if k not in ("rows", "worst")}))
    print(json.dumps(worst[0], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "device"))
    parser.add_argument("research", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        gather(args.research, args.probes)
    elif args.output:
        profile(args.research, args.probes, args.output)
    else:
        parser.error("device mode requires --output")


if __name__ == "__main__":
    main()

