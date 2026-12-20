"""2026 verification campaign — stick verifier for one ONNX candidate.

Runs in the NCS2 venv (OpenVINO 2022.3.1). Steps per the campaign rules
(docs/shave/VERIFY_2026_CAMPAIGN.md):

  memory math → MO convert (FP16) → compile on ma2480 (8 SHAVE / 8 CMX)
  → infer seeded static inputs → same IR on OV-CPU reference → compare.

Fallback ladder before any FAILED-OPEN verdict: (a) explicit 8/8 config,
(b) default config, (c) HETERO:MYRIAD,CPU. DISQUALIFIED-MEMORY is the only
disqualification, and the memory math is recorded explicitly.

Usage:
  python verify_2026.py <model.onnx> --name whisper-tiny-encoder --compare cosine
  python verify_2026.py <model.onnx> --name bge-small-encoder --compare topk
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NCS1_MB = 25.6
NCS2_MIB = 224


def resolve_device(core, suffix: str) -> str:
    """2022.3 collapses enumeration to generic 'MYRIAD' even with both sticks
    attached — qualified names (MYRIAD.N.N-maXXXX) are compile-target
    overrides. Probe candidates and match the FULL_DEVICE_NAME."""
    candidates = ["MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD.2.1", "MYRIAD.1", "MYRIAD"]
    for cand in candidates:
        try:
            name = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if "Myriad X" in name or "ma2480" in name.lower():
                return cand if cand != "MYRIAD" else "MYRIAD"
        except Exception:
            continue
    raise RuntimeError(f"no Myriad X target found; available={core.available_devices}")


def make_feeds(model):
    feeds = {}
    for inp in model.inputs:
        shape = [int(d) for d in inp.shape]
        rng = np.random.default_rng(0)
        feeds[inp.any_name] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def _plain(x):
    """openvino Tensor -> numpy (Tensor.data view; np.asarray(dtype=) keeps it
    as an object array and crashes float() downstream)."""
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x.data if hasattr(x, "data") else x)


def compare(a: np.ndarray, b: np.ndarray, mode: str) -> dict:
    av, bv = _plain(a).astype(np.float64).ravel(), _plain(b).astype(np.float64).ravel()
    if av.shape != bv.shape:
        return {"match": False, "reason": f"shape {av.shape} vs {bv.shape}"}
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    cos = float(np.dot(av, bv) / denom) if denom else 1.0
    out = {"cosine": round(cos, 6), "max_abs": float(np.abs(av - bv).max())}
    if mode == "topk":
        k = min(3, av.shape[0])
        ta, tb = np.argsort(-av)[:k], np.argsort(-bv)[:k]
        out["top1_match"] = bool(ta[0] == tb[0])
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
    ap.add_argument("--compile-config", choices=("all", "hetero", "default"), default="all",
                    help="restrict the ladder: hetero skips the 8/8 rung that hangs on big graphs")
    args = ap.parse_args()

    verdict = {"schema": "myriadforge.verify-2026/1", "candidate": args.name,
               "date": time.strftime("%Y-%m-%d %H:%M"), "stick": "NCS2 ma2480",
               "onnx": str(args.onnx)}
    file_mb = args.onnx.stat().st_size / 1e6
    for sibling in (args.onnx.with_suffix(".data"), args.onnx.with_suffix(".bin")):
        if sibling.exists():
            file_mb += sibling.stat().st_size / 1e6
    verdict["memory"] = {"fp16_mb": round(file_mb, 1), "ncs1_limit_mb": NCS1_MB,
                         "ncs2_limit_mib": NCS2_MIB,
                         "ncs1": "DISQUALIFIED-MEMORY" if file_mb > NCS1_MB else "fits",
                         "ncs2": "DISQUALIFIED-MEMORY" if file_mb > NCS2_MIB * 1.048 else "fits"}

    from openvino.runtime import Core, serialize
    from openvino.tools.mo import convert_model
    core = Core()

    ir_dir = Path("D:/models/verify-2026/ir")
    ir_dir.mkdir(parents=True, exist_ok=True)
    ir = ir_dir / f"{args.name}.xml"
    if not ir.exists():
        t0 = time.perf_counter()
        try:
            if str(args.onnx).lower().endswith(".xml"):
                # pre-converted IR (e.g. OpenVINO/<model>-fp16-ov): read directly
                m = core.read_model(str(args.onnx))
                serialize(m, str(ir))
            else:
                ov_model = convert_model(str(args.onnx), compress_to_fp16=True)
                serialize(ov_model, str(ir))
            verdict["convert_s"] = round(time.perf_counter() - t0, 1)
        except Exception as exc:
            verdict["verdict"] = "FAILED-OPEN"
            verdict["stage"] = "MO-convert"
            verdict["error"] = repr(exc)[:400]
            dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs2.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(verdict, indent=2))
            print(json.dumps(verdict))
            return 0

    device = resolve_device(core, "ma2480")
    all_attempts = [
        ("8shave-8cmx", {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8}, "MYRIAD"),
        ("default", {}, device),
        ("hetero", {}, "HETERO:MYRIAD,CPU"),
    ]
    attempts = all_attempts if args.compile_config == "all" else [a for a in all_attempts if a[0] == args.compile_config]
    compiled = None
    for label, props, target in attempts:
        t0 = time.perf_counter()
        try:
            target_resolved = target if target != "MYRIAD" else device
            compiled = core.compile_model(str(ir), target_resolved, props)
            verdict["compile_s"] = round(time.perf_counter() - t0, 1)
            verdict["compile_config"] = label
            break
        except Exception as exc:
            verdict.setdefault("compile_attempts", []).append(
                {"config": label, "error": repr(exc)[:220]})
    if compiled is None:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "compile"
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs2.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps(verdict))
        return 0

    feeds = make_feeds(compiled)
    try:
        t0 = time.perf_counter()
        req = compiled.create_infer_request()
        req.infer(feeds)
        infer_ms = (time.perf_counter() - t0) * 1000
        device_out = [req.outputs[i] for i in range(len(req.outputs))]
        # CPU reference on the same IR
        cpu = core.compile_model(str(ir), "CPU")
        cref = cpu.create_infer_request()
        cref.infer(feeds)
        cpu_out = [cref.outputs[i] for i in range(len(cref.outputs))]
        cmps = [compare(d, c, args.compare) for d, c in zip(device_out, cpu_out)]
        verdict["device_infer_ms"] = round(infer_ms, 2)
        verdict["outputs_compared"] = len(cmps)
        verdict["comparison"] = cmps
        ok = all(c.get("match") for c in cmps)
        verdict["verdict"] = "PASS" if ok else "FAILED-OPEN"
        if ok:
            verdict["stage"] = "numerics"
    except Exception as exc:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "infer"
        verdict["error"] = repr(exc)[:400]

    dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs2.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(verdict, indent=2))
    print(json.dumps({k: verdict.get(k) for k in
                      ("candidate", "verdict", "stage", "memory", "compile_config", "device_infer_ms", "outputs_compared")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
