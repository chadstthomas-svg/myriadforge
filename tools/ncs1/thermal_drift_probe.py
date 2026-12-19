"""Thermal drift probe: sustained-load throughput drift on NCS1 and NCS2.

Answers the "does Myriad 2 firmware thermal-throttle SHAVE clocks" question
with the only observable the runtime exposes: latency drift over time under
max-compute load. The paired-gap decomposition localizes any drift — if the
compute share grows while the gap floor stays flat, SHAVE/memory clocks are
throttling; if the gap floor drifts too, the transport/USB side is affected.

Conditions (sequential, same USB port, duty cycle kept continuous):
  ncs1-dense   : d2-dense-small (~36.7 GFLOPS, max SHAVE utilization) 20 min
  ncs1-mobilenet: MobileNetV2-7 (14.4 GFLOPS mixed structure) 15 min
  ncs2-dense   : d2-dense-small on ma2480 20 min
Each condition records cold p50, per-minute p50/p95, gap-floor p50 every
2 min, then a 5 min idle and a recovery p50.

Watchdog: any single inference >10 s aborts the condition (the known
load-hang class) and records it.
"""
from __future__ import annotations

import json
import statistics
import sys
import tempfile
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
from openvino.inference_engine import IECore  # noqa: E402
from apps.common.ov import to_ir  # noqa: E402

DENSE = Path("D:/models/ncs-shave-research/dense-gate-variants/d2-dense-small.onnx")
CONTROL = HERE.parents[1] / "models" / "ncs1" / "ir" / "mobilenetv2-7.xml"


def resolve_device(ie, suffix: str) -> str:
    """The MYRIAD.N index order flips across rescans (observed twice on
    2026-12-18) — the stable pin is the chip suffix, never the index."""
    for d in ie.available_devices:
        if d.endswith(suffix):
            return d
    raise RuntimeError(f"no MYRIAD device ending in {suffix!r}: {ie.available_devices}")


NCS1 = "ma2450"  # suffix resolved at runtime
NCS2 = "ma2480"
VARIANTS = Path("D:/models/ncs-shave-research/dense-gate-variants")
WATCHDOG_S = 10.0

CONDITIONS = [
    ("ncs1-dense", "ma2450", DENSE, 20),
    ("ncs1-mobilenet", "ma2450", CONTROL, 15),
    ("ncs2-dense", "ma2480", DENSE, 20),
]
RNG = np.random.default_rng(7)


def build_gap(tmp: Path) -> Path:
    node = helper.make_node("GlobalAveragePool", ["input"], ["output"])
    g = helper.make_graph([node], "gap224",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
                          [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1, 1])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 6
    p = tmp / "gap224.onnx"
    onnx.save(m, str(p))
    return to_ir(p, cache_dir=tmp)


def measure_p50(ie, ir, device, runs=25):
    net = ie.read_network(model=str(ir), weights=str(ir.with_suffix(".bin")))
    ex = ie.load_network(network=net, device_name=device, num_requests=1)
    name = next(iter(net.inputs))
    x = RNG.standard_normal((1, 3, 224, 224)).astype(np.float32)
    for _ in range(5):
        ex.requests[0].infer(inputs={name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        ex.requests[0].infer(inputs={name: x})
        dt = (time.perf_counter() - t0) * 1000
        ts.append(dt)
        if dt > WATCHDOG_S * 1000:
            break
    del ex
    ts.sort()
    return round(ts[len(ts) // 2], 2), round(ts[int(len(ts) * 0.95)], 2) if len(ts) > 1 else ts[-1]


def soak(ie, ir, device, minutes, gap_ir):
    net = ie.read_network(model=str(ir), weights=str(ir.with_suffix(".bin")))
    ex = ie.load_network(network=net, device_name=device, num_requests=2)
    name = next(iter(net.inputs))
    x = RNG.standard_normal((1, 3, 224, 224)).astype(np.float32)
    samples = []  # (unix_time, ms)
    gap_checkpoints = []
    hang = None
    t_end = time.time() + minutes * 60
    next_gap = time.time() + 120
    aborted = False
    cur = 0
    ex.requests[0].async_infer(inputs={name: x})
    while time.time() < t_end:
        if time.time() >= next_gap and not aborted:
            del ex
            gp50, _ = measure_p50(ie, gap_ir, device, runs=15)
            gap_checkpoints.append({"t_min": round((time.time() - (t_end - minutes * 60)) / 60, 2),
                                    "gap_p50_ms": gp50})
            net = ie.read_network(model=str(ir), weights=str(ir.with_suffix(".bin")))
            ex = ie.load_network(network=net, device_name=device, num_requests=2)
            cur = 0
            ex.requests[0].async_infer(inputs={name: x})
            next_gap = time.time() + 120
            continue
        nxt = 1 - cur
        ex.requests[nxt].async_infer(inputs={name: x})
        t0 = time.perf_counter()
        ex.requests[cur].wait()
        dt = (time.perf_counter() - t0) * 1000
        if dt > WATCHDOG_S * 1000:
            hang = {"at_min": round(minutes * 60 - (t_end - time.time()) / 60, 2), "ms": round(dt, 1)}
            aborted = True
            break
        samples.append((time.time(), dt))
        cur = nxt
    del ex
    per_min = []
    start = samples[0][0] if samples else 0
    buckets: dict[int, list] = {}
    for t, ms in samples:
        buckets.setdefault(int((t - start) // 60), []).append(ms)
    for m in sorted(buckets):
        v = sorted(buckets[m])
        per_min.append({"minute": m, "n": len(v), "p50_ms": round(v[len(v) // 2], 2),
                        "p95_ms": round(v[int(len(v) * 0.95)], 2)})
    return {"per_minute": per_min, "gap_checkpoints": gap_checkpoints, "hang": hang,
            "total_inferences": len(samples)}


def main() -> int:
    ie = IECore()
    out = {"schema": "myriadforge.thermal-drift/1", "date": time.strftime("%Y-%m-%d %H:%M"),
           "host_note": "no watt-meter; drift is the measured proxy; devices resolved by chip suffix "
                        "(MYRIAD.N index order flips across rescans — observed twice today)",
           "conditions": {}}

    def model_ir(model, tmp):
        return model if str(model).endswith(".xml") else to_ir(model, cache_dir=tmp)

    with tempfile.TemporaryDirectory(prefix="thermal-drift-") as tmp:
        gap_ir = build_gap(Path(tmp))
        for name, suffix, model, minutes in CONDITIONS:
            device = resolve_device(ie, suffix)
            cold_p50, _ = measure_p50(ie, model_ir(model, Path(tmp)), device, runs=25)
            gp50, _ = measure_p50(ie, gap_ir, device, runs=25)
            entry = {"device": device, "minutes": minutes,
                     "cold_net_p50_ms": cold_p50, "cold_gap_p50_ms": gp50}
            print(f"[{name}] cold net {cold_p50} ms, gap {gp50} ms — soaking {minutes} min...", flush=True)
            entry.update(soak(ie, model_ir(model, Path(tmp)), device, minutes, gap_ir))
            time.sleep(300)  # 5 min idle
            rec_p50, _ = measure_p50(ie, model_ir(model, Path(tmp)), device, runs=25)
            entry["recovery_net_p50_ms"] = rec_p50
            print(f"[{name}] recovery {rec_p50} ms", flush=True)
            out["conditions"][name] = entry
            dest = HERE.parents[1] / "results" / "thermal_drift_probe.json"
            dest.write_text(json.dumps(out, indent=2))
    print("wrote", HERE.parents[1] / "results" / "thermal_drift_probe.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
