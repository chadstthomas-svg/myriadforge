"""2026 verification campaign — NCS1 lane verifier (OpenVINO 2020.3.2, IECore).

Same verdict rules as the NCS2 verifier (docs/shave/VERIFY_2026_CAMPAIGN.md):
memory math → MO 2020.3 convert (FP16) → compile on ma2450 → infer seeded
static inputs → OV-CPU (2020.3) reference on the same IR → compare.
Fallback ladder: (a) plain MYRIAD target, (b) HETERO:MYRIAD,CPU.

Candidates must be lowered to opset <=11 with attribute-axes (the
MO 2020.3 ceiling) before this script — see lower_layernorm.py --axes_attr.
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

NCS1_MB = 25.6


def _plain(x):
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def compare(a, b, mode):
    av = _plain(a).astype(np.float64).ravel()
    bv = _plain(b).astype(np.float64).ravel()
    if av.shape != bv.shape:
        return {"match": False, "reason": f"shape {av.shape} vs {bv.shape}"}
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    cos = float(np.dot(av, bv) / denom) if denom else 1.0
    out = {"cosine": round(cos, 6), "max_abs": float(np.abs(av - bv).max())}
    if mode == "topk":
        k = min(3, av.shape[0])
        ta, tb = np.argsort(-av)[:k], np.argsort(-bv)[:k]
        out["match"] = bool(set(ta.tolist()) == set(tb.tolist()))
        out["match_mode"] = f"top{k} set"
    else:
        out["match"] = cos >= 0.999
        out["match_mode"] = "cosine>=0.999"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--compare", choices=("cosine", "topk"), default="cosine")
    args = ap.parse_args()

    verdict = {"schema": "myriadforge.verify-2026/1", "candidate": args.name,
               "date": time.strftime("%Y-%m-%d %H:%M"), "stick": "NCS1 ma2450",
               "onnx": str(args.onnx)}
    file_mb = args.onnx.stat().st_size / 1e6
    data = args.onnx.with_suffix(".data")
    if data.exists():
        file_mb += data.stat().st_size / 1e6
    # the export is FP32; MO 2020.3 compresses to FP16 (halves resident weights),
    # so the envelope gate runs on the produced IR bin size, not the source bytes
    verdict["memory"] = {"source_mb": round(file_mb, 1),
                         "est_fp16_mb": round(file_mb / 2, 1), "ncs1_limit_mb": NCS1_MB,
                         "note": "final memory check = converted IR bin size"}

    from apps.common.ov import to_ir  # 2020.3 lane: mo_onnx.py CLI path
    ir_dir = Path("D:/models/verify-2026/ir-ncs1")
    ir_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        ir = to_ir(args.onnx, cache_dir=ir_dir)
        verdict["convert_s"] = round(time.perf_counter() - t0, 1)
    except Exception as exc:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "MO-convert"
        verdict["error"] = repr(exc)[:400]
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs1.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage")}))
        return 0

    ir_bin_mb = ir.with_suffix(".bin").stat().st_size / 1e6
    verdict["memory"]["ir_fp16_mb"] = round(ir_bin_mb, 1)
    if ir_bin_mb > NCS1_MB:
        verdict["verdict"] = "DISQUALIFIED-MEMORY"
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs1.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "memory")}))
        return 0

    from openvino.inference_engine import IECore
    ie = IECore()
    target = next((d for d in ie.available_devices if d.endswith("ma2450")), None)
    if target is None:
        verdict["verdict"] = "BLOCKED-EXTERNAL"
        verdict["stage"] = "device"
        verdict["error"] = f"no ma2450 in {ie.available_devices}"
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs1.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage")}))
        return 0

    net = ie.read_network(model=str(ir), weights=str(ir.with_suffix(".bin")))
    feeds = {name: np.random.default_rng(0).standard_normal(list(sig.shape)).astype(np.float32)
             for name, sig in net.inputs.items()}
    for label, device in (("myriad", target), ("hetero", f"HETERO:MYRIAD,CPU")):
        try:
            t0 = time.perf_counter()
            ex = ie.load_network(network=net, device_name=device, num_requests=1)
            verdict["compile_s"] = round(time.perf_counter() - t0, 1)
            verdict["compile_config"] = label
            break
        except Exception as exc:
            verdict.setdefault("compile_attempts", []).append(
                {"config": label, "error": repr(exc)[:220]})
    else:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "compile"
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs1.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage")}))
        return 0

    try:
        t0 = time.perf_counter()
        ex.requests[0].infer(feeds)
        infer_ms = (time.perf_counter() - t0) * 1000
        device_out = list(ex.requests[0].outputs.values())
        cpu = ie.load_network(network=net, device_name="CPU", num_requests=1)
        cpu.requests[0].infer(feeds)
        cpu_out = list(cpu.requests[0].outputs.values())
        cmps = [compare(d, c, args.compare) for d, c in zip(device_out, cpu_out)]
        verdict["device_infer_ms"] = round(infer_ms, 2)
        verdict["outputs_compared"] = len(cmps)
        verdict["comparison"] = cmps
        ok = all(c.get("match") for c in cmps)
        verdict["verdict"] = "PASS" if ok else "FAILED-OPEN"
        verdict["stage"] = "numerics"
    except Exception as exc:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "infer"
        verdict["error"] = repr(exc)[:400]

    dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs1.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(verdict, indent=2))
    print(json.dumps({k: verdict.get(k) for k in
                      ("candidate", "verdict", "stage", "memory", "compile_config",
                       "device_infer_ms", "outputs_compared")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
