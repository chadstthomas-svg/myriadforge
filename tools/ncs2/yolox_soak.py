"""Thermal soak: sustained YOLOX-tiny detection duty on the NCS2 (ma2480).

The drift probe (tools/ncs1/thermal_drift_probe.py) answered throttling for
max-dense load: NCS1 engages a bang-bang thermal duty cycle at ~minute 10
(p50 flat, p95 doubles, -24% throughput); the NCS2 did NOT engage — but that
graph is transport-bound (the NCE absorbs the dense math, SHAVEs idle,
p50 ~3.5 ms vs ~3.5 ms gap floor). YOLOX-tiny is the opposite regime: a real
detection workload at ~96 ms per 416x416 frame on 8 SHAVE / 8 CMX, i.e.
sustained genuine SHAVE+memory duty. This soak runs it for 12 minutes and
watches the same observable: per-minute p50/p95 drift. Engagement signature
(per the drift probe): p50 stays flat while p95 splits upward and per-minute
inference count drops; recovery p50 restores cold latency.

Methodology matches the drift probe: cold p50 -> 12 min soak (double-buffered
async infer, 10 s single-inference watchdog) -> 5 min idle -> recovery p50.
No paired-gap probe here: the ma2480 dense gap floor (~3.5 ms) tracks the
transport side and would not follow SHAVE-side throttling of this workload.

IR note: the requested vision/ IR (yolox_tiny.xml) declares its input as
[?,3,416,416] but also carries opset14 layer declarations (MaxPool id:222)
that the pinned 2022.3.1 frontend cannot convert — it was found unreadable
at host-side validation 2026-12-19. The ladder therefore falls back to the
campaign-verified IR (D:/models/verify-2026/ir/yolox-tiny.xml, MO convert of
yolox-tiny-op11.onnx, static 1x3x416x416, numerics PASS 2026-12-19, cosine
0.9998 at 96.24 ms, verdicts/yolox-tiny.ncs2.json) and records the fallback
in the JSON (ir_effective / ir_source / ir_fallback_errors).

Run ONLY under the serial-stick protocol (no other process may own a stick):

  cd D:/MyriadForge
  D:/NTVStudy/tools/ncs2/.venv/Scripts/python.exe tools/ncs2/yolox_soak.py

Writes results/yolox_soak.json (schema myriadforge.thermal-drift/1).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent / "src"))  # myriadforge is stdlib-only here

from myriadforge.myriad_x import allocation_properties  # noqa: E402

IR = Path("D:/models/verify-2026/vision/yolox-tiny/yolox_tiny.xml")  # requested artifact
IR_VERIFIED = Path("D:/models/verify-2026/ir/yolox-tiny.xml")  # campaign PASS artifact
SHAPE = [1, 3, 416, 416]  # verified static input (96.24 ms / cosine >= 0.999)
SUFFIX = "ma2480"
SHAVES, CMX_SLICES, STREAMS = 8, 8, 1
MINUTES = 12
WATCHDOG_S = 10.0  # known load-hang class: abort if one inference exceeds this
COLD_RUNS = 25
IDLE_S = 300  # drift-probe recovery protocol; set 0 for a pure 12-minute run
NAME = "ncs2-yolox"
DEST = _HERE.parents[1] / "results" / "yolox_soak.json"
VENV_PY = "D:/NTVStudy/tools/ncs2/.venv/Scripts/python.exe"


def resolve_device(core) -> str:
    """The stable pin is the chip suffix, never the index (MYRIAD.N order
    flips across rescans; 2022.3 may also collapse enumeration to generic
    'MYRIAD' with both sticks attached — qualified names like
    MYRIAD.1.1-ma2480 remain compile-target overrides)."""
    for d in core.available_devices:
        if d.endswith(SUFFIX):
            return d
    for cand in ("MYRIAD.1.1-ma2480", "MYRIAD.1.2-ma2480", "MYRIAD.2.1-ma2480",
                 "MYRIAD.1-ma2480", "MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD.2.1",
                 "MYRIAD.1", "MYRIAD"):
        try:
            # existence probe only: FULL_DEVICE_NAME is "Myriad X" for BOTH
            # NCS1 and NCS2, so the chip id lives in the qualified name; a
            # bare candidate is correct only under the serial-stick protocol
            # (single stick attached), which this run assumes.
            str(core.get_property(cand, "FULL_DEVICE_NAME"))
        except Exception:
            continue
        return cand
    raise RuntimeError(f"no MYRIAD device for suffix {SUFFIX!r}: {core.available_devices}")


def resolve_ir(core):
    """Read the requested IR and pin the verified static input shape; on
    read failure fall back to the campaign-verified IR (host-side only, no
    device touched). Returns (model, effective_ir, source_label, errors)."""
    errors = []
    for ir, label in ((IR, "requested"), (IR_VERIFIED, "campaign-verified-fallback")):
        try:
            model = core.read_model(str(ir))
            if not model.inputs[0].get_partial_shape().is_static:
                model.reshape({model.inputs[0].any_name: list(SHAPE)})
            return model, ir, label, errors
        except Exception as exc:
            errors.append({"ir": str(ir), "error": repr(exc)[:300]})
    raise RuntimeError(f"no readable YOLOX IR; attempts: {errors}")


def compile_yolox(core, device, model):
    """Compile on the resolved stick at 8 SHAVE / 8 CMX (verify ladder rung
    a), falling back to the default allocation (rung b) with the attempt
    recorded. Returns (compiled_model, compile_config)."""
    try:
        props = allocation_properties(SHAVES, CMX_SLICES, STREAMS)
        return core.compile_model(model, device, props), "8shave-8cmx"
    except Exception as exc:
        print(f"[{NAME}] 8/8 compile failed ({exc!r:.160}) — default fallback...", flush=True)
        return core.compile_model(model, device), "default-fallback"


def measure_p50(req, name, x, runs=COLD_RUNS):
    """Sync warmup(5) + timed runs; returns (p50_ms, p95_ms), drift-probe
    bucket conventions (median = mid of sorted, p95 = int(n*0.95) index)."""
    for _ in range(5):
        req.infer({name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        req.infer({name: x})
        dt = (time.perf_counter() - t0) * 1000
        ts.append(dt)
        if dt > WATCHDOG_S * 1000:
            break
    ts.sort()
    p95 = round(ts[int(len(ts) * 0.95)], 2) if len(ts) > 1 else ts[-1]
    return round(ts[len(ts) // 2], 2), p95


def minute_entry(buckets, m):
    v = sorted(buckets[m])
    return {"minute": m, "n": len(v), "p50_ms": round(v[len(v) // 2], 2),
            "p95_ms": round(v[int(len(v) * 0.95)], 2)}


def soak(compiled, name, x, minutes, out):
    """Double-buffered async loop at detection duty; prints each minute's
    p50/p95 line as its wall-clock bucket closes and re-writes the JSON."""
    reqs = [compiled.create_infer_request(), compiled.create_infer_request()]
    buckets: dict[int, list] = {}
    per_min = []
    hang = None
    t_start = time.time()
    t_end = t_start + minutes * 60
    flushed = -1  # highest fully-closed minute bucket

    def flush(m):
        if m in buckets:
            entry = minute_entry(buckets, m)
            per_min.append(entry)
            print(f"[{NAME}] min {entry['minute']}: n={entry['n']} "
                  f"p50={entry['p50_ms']} ms p95={entry['p95_ms']} ms", flush=True)
            cond = out["conditions"][NAME]
            cond["per_minute"] = per_min
            write_out(out)

    cur = 0
    reqs[0].start_async({name: x})
    while time.time() < t_end:
        nxt = 1 - cur
        reqs[nxt].start_async({name: x})
        t0 = time.perf_counter()
        reqs[cur].wait()
        dt = (time.perf_counter() - t0) * 1000
        if dt > WATCHDOG_S * 1000:
            hang = {"at_min": round((time.time() - t_start) / 60, 2), "ms": round(dt, 1)}
            break
        now = time.time()
        b = int((now - t_start) // 60)
        buckets.setdefault(b, []).append(dt)
        if b > flushed:
            for m in range(flushed + 1, b):
                flush(m)
            flushed = b - 1
        cur = nxt
    del reqs
    for m in range(flushed + 1, max(buckets, default=flushed) + 1):
        flush(m)
    return {"per_minute": per_min, "hang": hang, "total_inferences": sum(len(v) for v in buckets.values())}


def write_out(out):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(out, indent=2))


def main() -> int:
    try:
        from openvino.runtime import Core  # noqa: runs only in the NCS2 venv
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"[{NAME}] run under the NCS2 venv python: {VENV_PY} ({exc})")

    out = {"schema": "myriadforge.thermal-drift/1", "date": time.strftime("%Y-%m-%d %H:%M"),
           "host_note": "no watt-meter; drift is the measured proxy (per tools/ncs1/"
                        "thermal_drift_probe.py methodology); OpenVINO 2022.3.1 venv; input pinned "
                        "1x3x416x416 (requested-vs-effective IR recorded per condition); no "
                        "paired-gap probe (the ma2480 dense gap floor ~3.5 ms tracks transport, "
                        "not SHAVE-side throttling); serial-stick protocol",
           "conditions": {}}

    core = Core()
    device = resolve_device(core)
    model, effective_ir, ir_source, ir_errors = resolve_ir(core)
    print(f"[{NAME}] device {device} — compiling {effective_ir.name} ({ir_source}) "
          f"({SHAVES} SHAVE / {CMX_SLICES} CMX, input {SHAPE})...", flush=True)
    compiled, config = compile_yolox(core, device, model)
    name = next(iter(compiled.inputs)).any_name
    x = np.random.default_rng(7).standard_normal(SHAPE).astype(np.float32)

    req = compiled.create_infer_request()
    cold_p50, cold_p95 = measure_p50(req, name, x)
    del req, compiled
    print(f"[{NAME}] cold net {cold_p50} ms (p95 {cold_p95}) — soaking {MINUTES} min...", flush=True)

    entry = {"device": device, "minutes": MINUTES,
             "allocation": {"shaves": SHAVES, "cmx_slices": CMX_SLICES, "streams": STREAMS},
             "input_shape": SHAPE, "ir": str(IR), "ir_effective": str(effective_ir),
             "ir_source": ir_source, "compile_config": config,
             "cold_net_p50_ms": cold_p50, "cold_net_p95_ms": cold_p95}
    if ir_errors:
        entry["ir_fallback_errors"] = ir_errors
    out["conditions"][NAME] = entry
    write_out(out)

    compiled, _ = compile_yolox(core, device, model)
    result = soak(compiled, name, x, MINUTES, out)
    del compiled
    entry.update(result)
    print(f"[{NAME}] soak done: {result['total_inferences']} inferences over {MINUTES} min", flush=True)
    write_out(out)

    if IDLE_S:
        time.sleep(IDLE_S)
    compiled, _ = compile_yolox(core, device, model)
    rec_p50, rec_p95 = measure_p50(compiled.create_infer_request(), name, x)
    del compiled
    entry["recovery_net_p50_ms"] = rec_p50
    entry["recovery_net_p95_ms"] = rec_p95
    print(f"[{NAME}] recovery {rec_p50} ms", flush=True)
    write_out(out)
    print("wrote", DEST, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
