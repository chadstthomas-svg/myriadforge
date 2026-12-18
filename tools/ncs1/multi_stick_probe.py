"""Multi-stick probe: MobileNetV2-7 gate across ma2450 + ma2480 (OpenVINO 2020.3.2).

Both generations are attached simultaneously, so this measures what the roadmap
listed as blocked-on-hardware: single-device baselines vs MULTI across the two
Myriad generations, using the known-good MobileNetV2-7 control (opset 7, FP32 input).

Records JSON per condition: load time, sync p50/p95, async-2 (and MULTI async-4)
throughput. No MULTI tuning knobs are set; this is a first characterization.
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "ov2020"
IE = ROOT / "deployment_tools" / "inference_engine"
RELEASE = IE / "bin" / "intel64" / "Release"
PYAPI = ROOT / "python" / "python3.7"

_path_dirs = [
    Path(__file__).resolve().parent / "redist",
    IE / "external" / "tbb" / "bin",
    RELEASE,
    IE / "bin" / "intel64" / "Debug",
    IE / "external" / "hddl" / "bin",
    ROOT / "deployment_tools" / "ngraph" / "lib",
]
import os

os.environ["PATH"] = os.pathsep.join(str(p) for p in _path_dirs) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(PYAPI))
sys.path.insert(0, str(ROOT / "python" / "python3"))

import numpy as np
from openvino.inference_engine import IECore  # noqa: E402

MODEL = Path(__file__).resolve().parents[2] / "models" / "ncs1" / "ir" / "mobilenetv2-7.xml"
NCS1 = "MYRIAD.1.1-ma2450"
NCS2 = "MYRIAD.1.2-ma2480"
WARMUP = 10
N_SYNC = 100
N_ASYNC = 100

CONDITIONS = [
    ("ma2450-alone", NCS1, 2),
    ("ma2480-alone", NCS2, 2),
    ("multi-both", f"MULTI:{NCS1},{NCS2}", 4),
    ("multi-both-8", f"MULTI:{NCS1},{NCS2}", 8),
    ("multi-fast-first", f"MULTI:{NCS2},{NCS1}", 4),
]


def run_sync(exec_net, input_name, img, n):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        exec_net.requests[0].infer(inputs={input_name: img})
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "p50_ms": round(times[len(times) // 2], 2),
        "p95_ms": round(times[int(len(times) * 0.95)], 2),
        "mean_ms": round(statistics.mean(times), 2),
        "inf_per_s_sync": round(1000.0 / times[len(times) // 2], 1),
    }


def run_async(exec_net, input_name, img, n, inflight):
    t0 = time.perf_counter()
    done = 0
    while done < n:
        idx = done % inflight
        req = exec_net.requests[idx]
        req.wait()
        req.async_infer(inputs={input_name: img})
        done += 1
    for req in exec_net.requests:
        req.wait()
    elapsed = time.perf_counter() - t0
    return {"inf_per_s_async": round(n / elapsed, 1), "elapsed_s": round(elapsed, 2)}


def main():
    ie = IECore()
    devices = ie.available_devices
    print("available:", devices, file=sys.stderr)
    net = ie.read_network(model=str(MODEL), weights=str(MODEL.with_suffix(".bin")))
    input_name = next(iter(net.inputs))
    img = np.random.rand(1, 3, 224, 224).astype(np.float32)

    out = {
        "schema": "myriadforge.multi_stick_probe/1",
        "model": str(MODEL),
        "runtime": "OpenVINO 2020.3.2 IECore",
        "devices_seen": devices,
        "warmup": WARMUP,
        "n_sync": N_SYNC,
        "n_async": N_ASYNC,
        "conditions": {},
    }

    for name, device, inflight in CONDITIONS:
        print(f"[{name}] loading on {device}...", file=sys.stderr)
        entry = {"device": device, "num_requests": inflight}
        try:
            t0 = time.perf_counter()
            exec_net = ie.load_network(network=net, device_name=device, num_requests=inflight)
            entry["load_s"] = round(time.perf_counter() - t0, 2)
            for _ in range(WARMUP):
                exec_net.requests[0].infer(inputs={input_name: img})
            entry.update(run_sync(exec_net, input_name, img, N_SYNC))
            entry.update(run_async(exec_net, input_name, img, N_ASYNC, inflight))
            out["conditions"][name] = entry
            print(f"[{name}] {json.dumps(entry)}", file=sys.stderr)
        except Exception as exc:  # record and continue
            entry["error"] = repr(exc)
            out["conditions"][name] = entry
            print(f"[{name}] ERROR {exc!r}", file=sys.stderr)

    dest = Path(__file__).resolve().parents[2] / "results" / "multi_stick_probe.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}", file=sys.stderr)


if __name__ == "__main__":
    main()
