"""Dense-conv gate candidates (Lane B, preregistered in MyriadForge
docs/shave/DENSE_CONV_GATE_PREREG.md).

Design target from the paired-gap probes (RESEARCH doc): dense 3x3 conv
sustains 31-50.6 GFLOPS on ma2450 while MobileNetV2's depthwise/1x1 path runs
at 2.5-3.2 GFLOPS. So the candidates keep MobileNetV2-7's TOTAL FLOP budget
(~0.6 GFLOP @ 224x224) but spend ALL of it in dense 3x3 convs.

Subcommands:
  build   - emit seeded ONNX variants + budget manifest (CPU only, no stick)
  probe   - paired-gap probe of each variant on ma2450 (run after the NCS2
            op sweep finishes; USB contention would pollute the timing)

All variants: input [1,3,224,224] FP32, opset 7 (the MO-2020.3 pinned lane),
seeded weights scaled to avoid FP16 accumulator saturation (the documented
quirk), 1000-way output head for top-3 agreement scoring.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import ncs1_paths  # noqa: E402
ncs1_paths.setup()

import numpy as np  # noqa: E402
import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

RNG = np.random.default_rng(20261218)
OUT_DIR = Path("D:/models/ncs-shave-research/dense-gate-variants")
CLASSES = 1000

# (name, description, conv layers as (out_ch, stride) with 3x3 kernels)
VARIANTS = {
    # ~0.34 GFLOP, 0.74M params — the "spend everything on dense convs" design
    "d2-dense-small": [
        (24, 2), (48, 2), (96, 2), (192, 2), (192, 1),
    ],
    # ~0.55 GFLOP, wider mid, more capacity near the head
    "d1-dense-mid": [
        (32, 2), (64, 1), (64, 2), (128, 1), (128, 2), (192, 1),
    ],
    # shallow + wide contrast point
    "d3-dense-shallow": [
        (48, 2), (96, 2), (256, 2), (256, 1),
    ],
}

WEIGHT_BUDGET_MB = 6.7  # MobileNetV2-7's FP16 footprint


def build(name: str, layers) -> onnx.ModelProto:
    nodes, inits = [], []
    prev, spatial, in_ch = "input", 224, 3
    for i, (out_ch, stride) in enumerate(layers):
        w = RNG.standard_normal((out_ch, in_ch, 3, 3)).astype(np.float32) * 0.05
        b = np.zeros(out_ch, dtype=np.float32)
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        conv_out, out = f"c{i}", f"r{i}"
        nodes.append(helper.make_node("Conv", [prev, f"w{i}", f"b{i}"], [conv_out],
                                      kernel_shape=[3, 3],
                                      strides=[stride, stride],
                                      pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [conv_out], [out]))
        spatial = (spatial + 2 * 1 - 3) // stride + 1
        prev, in_ch = out, out_ch
    nodes.append(helper.make_node("GlobalAveragePool", [prev], ["gap"]))
    # MO 2020.3 shape propagation stops at ReduceMean(keepdims=0) -> Gemm;
    # an explicit Reshape keeps the head on the proven path (op matrix: Reshape OK).
    inits.append(numpy_helper.from_array(np.array([1, in_ch], dtype=np.int64), "rshp"))
    nodes.append(helper.make_node("Reshape", ["gap", "rshp"], ["squeeze"]))
    # MO 2020.3's Gemm lowering ignores opset-7 transB=1 (repro'd: MatMul COL_INDEX_DIM
    # mismatch) — store the head weight pre-transposed [in_ch, classes], transB=0 path.
    w_head = RNG.standard_normal((in_ch, CLASSES)).astype(np.float32) * 0.01
    b_head = np.zeros(CLASSES, dtype=np.float32)
    inits += [numpy_helper.from_array(w_head, "whead"),
              numpy_helper.from_array(b_head, "bhead")]
    nodes.append(helper.make_node("Gemm", ["squeeze", "whead", "bhead"], ["output"]))

    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, CLASSES])],
        initializer=inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 7)])
    m.ir_version = 6
    onnx.checker.check_model(m)
    return m


def budget(layers) -> dict:
    """Offline FLOP/param accounting (MACs x2 = FLOPs, conv 3x3 dense)."""
    flops = params = 0
    in_ch, spatial = 3, 224
    for out_ch, stride in layers:
        k = 9
        params += out_ch * in_ch * k + out_ch
        out_spatial = (spatial + 2 - 3) // stride + 1
        flops += out_spatial * out_spatial * out_ch * in_ch * k * 2
        in_ch, spatial = out_ch, out_spatial
    head_p = CLASSES * in_ch + CLASSES
    head_f = CLASSES * in_ch * 2
    return {
        "params": params + head_p,
        "weights_fp16_mb": round((params + head_p) * 2 / 1e6, 3),
        "gflops_224": round((flops + head_f) / 1e9, 3),
    }


def cmd_build() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"registered": "2026-12-18 (preregistered, see MyriadForge docs/shave/DENSE_CONV_GATE_PREREG.md)",
                "seed": 20261218, "control": "mobilenetv2-7 (0.6 GFLOP, 3.5M params, 41.7 ms compute)",
                "weight_budget_mb": WEIGHT_BUDGET_MB, "variants": {}}
    for name, layers in VARIANTS.items():
        b = budget(layers)
        ok = b["weights_fp16_mb"] <= WEIGHT_BUDGET_MB
        manifest["variants"][name] = {**b, "layers": layers, "within_budget": ok}
        path = OUT_DIR / f"{name}.onnx"
        onnx.save(build(name, layers), str(path))
        print(f"{name:<18} {b['gflops_224']:>7} GFLOP  {b['weights_fp16_mb']:>6} MB FP16  "
              f"budget={'OK' if ok else 'OVER'}  -> {path}")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


def cmd_probe() -> int:
    """Paired-gap probe on ma2450 (run only when no other stick job is active).

    Pins MYRIAD.1.1-ma2450 explicitly — both generations are attached and the
    generic MYRIAD target can pick the wrong stick (documented quirk).
    """
    from apps.common.ov import to_ir
    import tempfile

    control = HERE.parents[1] / "models" / "ncs1" / "ir" / "mobilenetv2-7.xml"
    results = {"date": time.strftime("%Y-%m-%d %H:%M"), "device": "MYRIAD.1.1-ma2450",
               "conditions": {}}
    with tempfile.TemporaryDirectory(prefix="dense-gate-probe-") as tmp:
        tmp = Path(tmp)
        # paired-gap model with identical input shape cancels transfer+dispatch
        gap = tmp / "gap224.onnx"
        node = helper.make_node("GlobalAveragePool", ["input"], ["output"])
        g = helper.make_graph([node], "gap224",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1, 1])])
        gm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
        gm.ir_version = 6
        onnx.save(gm, str(gap))
        gap_ir = to_ir(gap, cache_dir=tmp)

        from openvino.inference_engine import IECore
        ie = IECore()

        def p50(ir: Path, runs: int = 40) -> float:
            net = ie.read_network(model=str(ir), weights=str(ir.with_suffix(".bin")))
            exec_net = ie.load_network(network=net, device_name="MYRIAD.1.1-ma2450", num_requests=1)
            in_name = next(iter(net.inputs))
            x = RNG.standard_normal((1, 3, 224, 224)).astype(np.float32)
            for _ in range(5):
                exec_net.requests[0].infer(inputs={in_name: x})
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                exec_net.requests[0].infer(inputs={in_name: x})
                ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            del exec_net
            return round(ts[len(ts) // 2], 2)

        gap_ms = p50(gap_ir)
        results["conditions"]["gap_floor_p50_ms"] = gap_ms
        print(f"gap floor {gap_ms} ms", flush=True)
        time.sleep(3)
        for ir_path in [control, *[OUT_DIR / f"{n}.onnx" for n in VARIANTS]]:
            label = ir_path.stem
            ir = ir_path if ir_path.suffix == ".xml" else to_ir(ir_path, cache_dir=tmp)
            net_ms = p50(ir)
            compute = round(net_ms - gap_ms, 2)
            results["conditions"][label] = {"net_p50_ms": net_ms, "compute_p50_ms": compute}
            print(f"{label:<18} net {net_ms:>7} ms   compute {compute:>7} ms", flush=True)
            time.sleep(3)
    dest = OUT_DIR / "paired_gap_probe.json"
    dest.write_text(json.dumps(results, indent=2))
    print(f"wrote {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "probe"])
    args = ap.parse_args()
    return cmd_build() if args.cmd == "build" else cmd_probe()


if __name__ == "__main__":
    raise SystemExit(main())
