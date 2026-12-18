"""Systematic Myriad X op-support matrix (NCS2_ROADMAP WS1, done empirically).

NCS2 port of tools/ncs1/op_matrix.py: identical 68 minimal per-op ONNX graphs
(imported from the NCS1 module, no duplication), but converted with the
2022.3.1 Model Optimizer (openvino.tools.mo) and compiled on the real ma2480
(Myriad X) with explicit SHAVE/CMX config (the plugin rejects CMX < SHAVE).
Each op runs in its own SUBPROCESS with a timeout, so a firmware hang is
recorded as HANG instead of stalling the sweep.

Usage (ncs2 venv, python 3.10):
  python op_matrix.py                 # run the whole sweep, write op_support.json + docs/NCS2_OPS.md
  python op_matrix.py --op Softplus   # test a single op, print JSON

Output: tools/ncs2/op_support.json + docs/NCS2_OPS.md (generated table).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

TIMEOUT_S = 75
DEVICE = "MYRIAD.1.2-ma2480"
SHAVES = 8
CMX = 8


def _load_ncs1_ops():
    """Import the NCS1 OPS table without wiring the 2020.3 runtime paths."""
    stub = types.SimpleNamespace(setup=lambda: None)
    sys.modules.setdefault("ncs1_paths", stub)
    spec = importlib.util.spec_from_file_location(
        "ncs1_op_matrix", str(HERE.parent / "ncs1" / "op_matrix.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ncs1_op_matrix"] = mod
    spec.loader.exec_module(mod)
    return mod.OPS


def test_one(name: str) -> dict:
    """Child: build, convert, load+infer one op on Myriad X. Prints a JSON line."""
    ops = _load_ncs1_ops()
    family, builder = ops[name]
    with tempfile.TemporaryDirectory(prefix=f"opx-{name}-") as tmp:
        tmp = Path(tmp)
        try:
            model = builder(tmp / f"{name}.onnx")
            p = tmp / f"{name}.onnx"
            import onnx
            onnx.save(model, str(p))
        except Exception as exc:  # noqa: BLE001
            return {"op": name, "family": family, "status": "CHECK_FAIL", "error": str(exc)[:140]}

        try:
            from apps.common.ov import to_ir
            ir = to_ir(p, cache_dir=tmp)
        except Exception as exc:  # noqa: BLE001
            return {"op": name, "family": family, "status": "MO_FAIL", "error": str(exc)[:140]}

        try:
            import numpy as np
            from openvino.runtime import Core

            core = Core()
            compiled = core.compile_model(str(ir), DEVICE, {
                "MYRIAD_NUMBER_OF_SHAVES": SHAVES,
                "MYRIAD_NUMBER_OF_CMX_SLICES": CMX,
            })
            req = compiled.create_infer_request()
            feeds = {}
            for inp in compiled.inputs:
                shape = [int(d) for d in inp.shape]
                if any(d <= 0 for d in shape):
                    return {"op": name, "family": family,
                            "status": "CHECK_FAIL", "error": "input shape not static after MO"}
                feeds[inp.any_name] = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
            req.infer(feeds)
            return {"op": name, "family": family, "status": "OK", "error": ""}
        except Exception as exc:  # noqa: BLE001
            return {"op": name, "family": family, "status": "REJECT", "error": str(exc)[:140]}


def run_child(name: str) -> dict:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--op", name],
            capture_output=True, text=True, timeout=TIMEOUT_S,
            cwd=str(REPO), errors="replace",
        )
        dt = time.perf_counter() - t0
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("{")), None)
        if line is None:
            return {"op": name, "family": _load_ncs1_ops()[name][0], "status": "CRASH",
                    "error": (proc.stderr or proc.stdout)[-140:]}
        res = json.loads(line)
        res["_dt"] = dt
        return res
    except subprocess.TimeoutExpired:
        return {"op": name, "family": _load_ncs1_ops()[name][0], "status": "HANG",
                "error": f"no result within {TIMEOUT_S}s"}


def is_device_transient(res: dict) -> bool:
    """Device-init NC_ERROR is a transient host-USB wedge, not an op verdict."""
    return res["status"] == "REJECT" and ("NC_ERROR" in res.get("error", "")
                                          or "ncDevice" in res.get("error", ""))


def write_outputs(ops: dict, ordered: list[dict]) -> None:
    counts: dict[str, int] = {}
    for r in ordered:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    payload = {
        "schema": "myriadx.op-support/1",
        "chip": "ma2480 (Myriad X, NCS2-class)",
        "runtime": "OpenVINO 2022.3.1 LTS",
        "opset": 11,
        "device": DEVICE,
        "config": {"shaves": SHAVES, "cmx_slices": CMX},
        "date": time.strftime("%Y-%m-%d"),
        "method": "minimal per-op ONNX graph (same builders as NCS1) -> MO 2022 -> MYRIAD load+infer, "
                  "one subprocess per op, chunked with settle pauses; transient NC_ERROR retried once. "
                  "No per-op FORCE_RESET on 2022.3 (key removed upstream) — isolation is subprocess + settle + requeue",
        "summary": counts,
        "results": ordered,
    }
    (HERE / "op_support.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sep = chr(10)
    lines = [
        "# Myriad X op-support matrix (empirical)",
        "",
        f"Generated {payload['date']} by `tools/ncs2/op_matrix.py` on real ma2480 silicon —",
        "OpenVINO 2022.3.1, ONNX opset 11, FP16 IR, explicit 8 SHAVE / 8 CMX config, one minimal",
        f"graph per op (the same builders as [NCS1_OPS](NCS1_OPS.md)), subprocess-per-op with a",
        f"{TIMEOUT_S}s hang timeout. `MO_FAIL` = Model Optimizer could not convert the graph itself;",
        "`REJECT` = converted fine but the MYRIAD plugin refused to compile/infer it; `HANG` = never returned;",
        "`DEVICE_WEDGE` = the host USB path wedged before a verdict could be taken (transient, re-probe later).",
        "",
        f"**Summary:** {json.dumps(counts)} of {len(ordered)} ops.",
        "",
        "| Op | Family | Status | Detail |",
        "|---|---|---|---|",
    ]
    for r in ordered:
        err = (r.get("error", "") or "").replace("|", "/")[:80]
        lines.append(f"| `{r['op']}` | {r['family']} | {r['status']} | {err} |")
    lines += ["", "Unknown ops in a graph should be assumed HETERO-fallback until probed.",
              "", "_This table is generated - do not edit by hand._"]
    (REPO / "docs" / "NCS2_OPS.md").write_text(sep.join(lines) + sep, encoding="utf-8")
    print(f"{sep}wrote op_support.json + docs/NCS2_OPS.md — {json.dumps(counts)}", flush=True)


def run_sweep() -> int:
    ops = _load_ncs1_ops()
    results: dict[str, dict] = {}
    requeue: list[str] = []
    names = list(ops)

    print(f"pass 1: {len(names)} ops (chunks of 8, 10 s settle between)", flush=True)
    for i, name in enumerate(names):
        if i > 0 and i % 8 == 0:
            print("  ... settling 10 s (rapid firmware boots wedge the host USB path)", flush=True)
            time.sleep(10)
        res = run_child(name)
        dt = res.pop("_dt", 0.0)
        if is_device_transient(res):
            requeue.append(name)
            print(f"[{i + 1}/{len(names)}] {name:<20} DEVICE-TRANSIENT - re-queued", flush=True)
            continue
        results[name] = res
        print(f"[{i + 1}/{len(names)}] {name:<20} {res['status']:<10} ({dt:.1f}s) "
              f"{res.get('error', '')[:70]}", flush=True)

    if requeue:
        print(f"{sep}settle 20 s, then re-run {len(requeue)} device-transient ops".replace(sep, "\n"), flush=True)
        time.sleep(20)
        for i, name in enumerate(requeue):
            res = run_child(name)
            res.pop("_dt", 0.0)
            if is_device_transient(res):
                res["status"] = "DEVICE_WEDGE"
                res["error"] = "unmeasurable this session (host USB transient)"
            results[name] = res
            print(f"[re {i + 1}/{len(requeue)}] {name:<20} {res['status']:<10} "
                  f"{res.get('error', '')[:70]}", flush=True)
            if i < len(requeue) - 1:
                time.sleep(8)

    ordered = [results[name] for name in names if name in results]
    write_outputs(ops, ordered)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", help="test a single op and print JSON")
    args = ap.parse_args()
    if args.op:
        ops = _load_ncs1_ops()
        if args.op not in ops:
            print(json.dumps({"error": f"unknown op {args.op}"}))
            return 2
        print(json.dumps(test_one(args.op)))
        return 0
    return run_sweep()


if __name__ == "__main__":
    raise SystemExit(main())
