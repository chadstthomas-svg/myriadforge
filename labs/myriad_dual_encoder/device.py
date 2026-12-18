"""Replay both trained towers on one physical NCS1 or NCS2."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from inputs import byte_tensor, image_tensor, retrieval_vectors, unit

ROOT = Path(__file__).resolve().parents[2]


def ncs1_inputs(args, bundle, names):
    sys.path.insert(0, str(args.ncs1_toolchain.resolve()))
    import ncs1_paths

    ncs1_paths.setup()
    from openvino.inference_engine import IECore, get_version

    core = IECore()
    devices = []
    for name in core.available_devices:
        if name.split(".")[0] != "MYRIAD":
            continue
        identity = str(core.get_metric(name, "FULL_DEVICE_NAME"))
        if "myriad 2" in identity.lower() or "ma2450" in name.lower():
            devices.append((name, identity))
    if len(devices) != 1:
        raise RuntimeError("Expected one physical MA2450, found %r" % devices)
    target, identity = devices[0]
    ir = bundle / "ncs1-ir"
    ir.mkdir(exist_ok=True)
    for name in names:
        subprocess.run([
            sys.executable, str(ncs1_paths.MO / "mo_onnx.py"),
            "--input_model", str(bundle / (name + ".onnx")),
            "--data_type", "FP16", "--output_dir", str(ir),
        ], check=True, timeout=120, env=dict(os.environ, PYTHONPATH=str(ncs1_paths.MO)))

    def load(name):
        path = ir / (name + ".xml")
        network = core.read_network(model=str(path), weights=str(path.with_suffix(".bin")))
        input_name, = network.input_info if hasattr(network, "input_info") else network.inputs
        output_name, = network.outputs
        executable = core.load_network(network, target, num_requests=1)
        return (lambda row: executable.infer({input_name: row})[output_name].copy()), None

    return identity, target, get_version(), load


def ncs2_inputs(args, bundle):
    sys.path.insert(0, str(ROOT / "src"))
    from myriadforge.myriad_x import allocation_properties, require_myriad_x
    from openvino.runtime import AsyncInferQueue, Core, get_version
    from openvino.tools.mo import convert_model

    core = Core()
    identity = require_myriad_x(core)
    props = allocation_properties(args.shaves, args.cmx, args.streams)

    def load(name):
        model = convert_model(str(bundle / (name + ".onnx")), compress_to_fp16=True)
        hardware = args.acceleration == "nce" or (args.acceleration == "text-nce" and name == "text")
        compiled = core.compile_model(model, "MYRIAD",
                                      dict(props, MYRIAD_ENABLE_HW_ACCELERATION=hardware))
        request = compiled.create_infer_request()
        inp, out = compiled.input(0), compiled.output(0)

        def infer(row):
            return request.infer({inp: row})[out].copy()

        def throughput(rows):
            queue = AsyncInferQueue(compiled, 2)
            for row in rows[:2]:
                queue.start_async({inp: row[None]})
            queue.wait_all()
            started = perf_counter()
            for _ in range(3):
                for row in rows:
                    queue.start_async({inp: row[None]})
            queue.wait_all()
            return len(rows) * 3 / (perf_counter() - started)

        return infer, throughput

    return identity, "MYRIAD", get_version(), load


def replay(infer, rows):
    for _ in range(3):
        infer(rows[:1])
    out, durations = [], []
    for row in rows:
        start = perf_counter()
        out.append(infer(row[None]))
        durations.append((perf_counter() - start) * 1000)
    return np.concatenate(out).astype(np.float32), np.percentile(durations, [50, 95])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--lane", required=True, choices=("ncs1", "ncs2"))
    parser.add_argument("--ncs1-toolchain", type=Path, default=ROOT / "tools/ncs1")
    parser.add_argument("--shaves", type=int, default=16)
    parser.add_argument("--cmx", type=int, default=16)
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--acceleration", choices=("shave", "nce", "text-nce"), default="shave",
                        help="NCS2 hardware convolution for neither, both, or only the text tower.")
    parser.add_argument("--image", type=Path, help="Rank supplied captions for this image")
    parser.add_argument("--caption", action="append", help="Candidate caption, repeat for each candidate")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.image) != bool(args.caption):
        parser.error("--image and at least one --caption are used together")
    bundle = args.bundle.resolve()
    info = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
    if info["schema"] != "myriadforge.dual-encoder/1":
        raise ValueError("Expected a dual encoder model bundle")
    if args.lane == "ncs1" and info["variant"] != "portable":
        parser.error("Use the portable variant for the NCS1")
    layout = info["embedding_layout"]
    names = ("image", "text")
    for name in names:
        data = (bundle / (name + ".onnx")).read_bytes()
        if sha256(data).hexdigest() != info["towers"][name]["onnx_sha256"]:
            raise ValueError("ONNX digest did not match the bundle: " + name)

    if args.lane == "ncs1":
        identity, target, version, load = ncs1_inputs(args, bundle, names)
    else:
        identity, target, version, load = ncs2_inputs(args, bundle)

    # Keep both compiled graphs alive for the duration of the replay.
    towers, report, throughput = {}, {}, {}
    for name in names:
        start = perf_counter()
        towers[name], throughput[name] = load(name)
        report[name] = {"prepare_and_load_ms": round((perf_counter() - start) * 1000, 3)}
    if args.image:
        side = info["towers"]["image"]["input_shape"][-1]
        length = info["towers"]["text"]["input_shape"][-1]
        image = towers["image"](image_tensor(args.image, side)[None]).astype(np.float32)
        text = np.concatenate([towers["text"](byte_tensor(caption, length)[None])
                               for caption in args.caption]).astype(np.float32)
        image, text = (retrieval_vectors(value, layout) for value in (image, text))
        scores = (image @ text.T)[0]
        ranking = sorted(zip(args.caption, map(float, scores)), key=lambda pair: -pair[1])
        result = {"schema": "myriadforge.dual-encoder-ranking/1", "variant": info["variant"],
                  "ranking": [{"caption": caption, "cosine": score} for caption, score in ranking]}
    else:
        result = evaluate(bundle, info, towers, report, throughput)
    result.update(lane=args.lane, device=identity, target=target, runtime=version,
                  simulated=False, both_towers_resident=True)
    if args.lane == "ncs2":
        result["allocation"] = dict(shaves=args.shaves, cmx=args.cmx, streams=args.streams,
                                    acceleration=args.acceleration)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    if args.image:
        return 0
    return int(any(tower["min_cosine"] < 0.995 for tower in report.values())
               or result["top1_matches"] != result["examples"])


def evaluate(bundle, info, towers, report, throughput):
    vectors, expected = {}, {}
    replay_file = bundle / "replay.npz"
    fixture_digest = sha256(replay_file.read_bytes()).hexdigest()
    if info.get("fixture_sha256", fixture_digest) != fixture_digest:
        raise ValueError("Replay fixture digest did not match the bundle")
    with np.load(str(replay_file), allow_pickle=False) as fixture:
        labels = fixture["labels"]
        for name, infer in towers.items():
            out, (p50, p95) = replay(infer, fixture[name])
            vectors[name] = out
            if throughput[name] is not None:
                report[name]["two_in_flight_per_s"] = round(throughput[name](fixture[name]), 3)
            expected[name] = fixture["reference_" + name]
            report[name].update(
                p50_ms=round(float(p50), 3), p95_ms=round(float(p95), 3),
                min_cosine=float(np.sum(unit(vectors[name]) * unit(expected[name]), axis=1).min()),
            )
    layout = info["embedding_layout"]
    for embeddings in (vectors, expected):
        for name, value in embeddings.items():
            embeddings[name] = retrieval_vectors(value, layout)
    selected = (vectors["image"] @ vectors["text"].T).argmax(1)
    reference = (expected["image"] @ expected["text"].T).argmax(1)
    return {"schema": "myriadforge.dual-encoder-replay/1", "variant": info["variant"],
            "fixture_sha256": fixture_digest,
            "onnx_sha256": {name: metadata["onnx_sha256"] for name, metadata in info["towers"].items()},
            "towers": report,
            "device_correct": int((selected == labels).sum()),
            "cpu_correct": int((reference == labels).sum()),
            "top1_matches": int((reference == selected).sum()), "examples": len(labels)}


if __name__ == "__main__":
    sys.exit(main())
