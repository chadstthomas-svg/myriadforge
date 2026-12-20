"""Parity-verify a prepared HF Llama checkpoint on the NCS2 (native graph path).

The repo's tiny_llama.py builds llama2.c checkpoints (interleaved RoPE) as a
native OpenVINO graph — no ONNX, no Model Optimizer, so the MO convert and
MYRIAD compile-hang walls that block HF exports do not apply. This runner
extends that path to the split-layout RoPE family (SmolLM2 / SLM4ALL /
GPT-NeoX-style HF Llamas) and runs the campaign parity gate: greedy next-token
choices, device vs the same graph on OV-CPU, over seeded token-ID contexts.

Usage (NCS2 venv):
  python verify_hf_llama.py <prepared-ckpt-dir> --name SmolLM2-135M --contexts 24 --steps 8

Verdict JSON per docs/shave/VERIFY_2026_CAMPAIGN.md rules.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from openvino.runtime import Core, opset8 as op

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from decoder_checkpoint import load_prepared  # noqa: E402


def constant(value):
    return op.constant(np.asarray(value, dtype=np.float32))


def rms_norm(x, weight):
    variance = op.reduce_mean(op.multiply(x, x), [-1], True)
    return op.multiply(op.divide(x, op.sqrt(op.add(variance, constant(1e-5)))), constant(weight))


def dense(x, weight):
    return op.matmul(x, constant(weight), False, True)


def make_model_split_rope(weights, context):
    """tiny_llama.make_model with split-layout (GPT-NeoX) RoPE: the halves
    rotate as [x1*cos - x2*sin, x2*cos + x1*sin], cos/sin per half-dim."""
    d, heads, width = weights.dim, weights.heads, weights.head_dim
    embedded = op.parameter([context, d], np.float32, name="embedded")
    select = op.parameter([1, context], np.float32, name="last_row")
    embedded.output(0).get_tensor().set_names({"embedded"})
    select.output(0).get_tensor().set_names({"last_row"})

    freq = weights.theta ** (-np.arange(0, width, 2, dtype=np.float32) / width)
    angle = np.repeat(np.arange(context)[:, None] * freq, 2, axis=-1)
    cos, sin = constant(np.cos(angle)[None]), constant(np.sin(angle)[None])
    mask = constant(np.triu(np.full((context, context), -10_000.0), k=1))
    scale = constant(width ** -0.5)
    shared = np.arange(heads, dtype=np.int32) // (heads // weights.kv_heads)

    def split_heads(x, count):
        return op.transpose(op.reshape(x, [context, count, width], False), [1, 0, 2])

    def rotate_split(x):
        # x is [heads, context, width]; slice the FEATURE axis (last)
        w2 = width // 2
        h0 = op.slice(x, [0], [w2], [1], [2])
        h1 = op.slice(x, [w2], [width], [1], [2])
        cos0 = op.slice(cos, [0], [w2], [1], [2])
        sin0 = op.slice(sin, [0], [w2], [1], [2])
        r0 = op.subtract(op.multiply(h0, cos0), op.multiply(h1, sin0))
        r1 = op.add(op.multiply(h1, cos0), op.multiply(h0, sin0))
        return op.concat([r0, r1], 2)

    x = embedded
    for layer in range(weights.layers):
        normalized = rms_norm(x, weights.att_norm[layer])
        q = rotate_split(split_heads(dense(normalized, weights.wq[layer]), heads))
        k = rotate_split(split_heads(dense(normalized, weights.wv[layer]), weights.kv_heads))
        v = split_heads(dense(normalized, weights.wv[layer]), weights.kv_heads)
        if weights.kv_heads != heads:
            k = op.gather(k, shared, 0)
            v = op.gather(v, shared, 0)
        scores = op.multiply(op.matmul(q, k, False, True), scale)
        probability = op.softmax(op.add(scores, mask), -1)
        attention = op.matmul(probability, v, False, False)
        joined = op.reshape(op.transpose(attention, [1, 0, 2]), [context, d], False)
        x = op.add(x, dense(joined, weights.wo[layer]))
        normalized = rms_norm(x, weights.ffn_norm[layer])
        up = dense(normalized, weights.w1[layer])
        gated = op.multiply(op.multiply(up, op.sigmoid(up)), dense(normalized, weights.w3[layer]))
        x = op.add(x, dense(gated, weights.w2[layer]))
    last = op.matmul(select, rms_norm(x, weights.final_norm), False, False)
    output = dense(last, weights.output) if getattr(weights, "tied", False) or hasattr(weights, "output") and weights.output is not weights.embed else last
    return Model([output], [embedded, select], "HF Llama SplitRoPE")


from openvino.runtime import Model  # noqa: E402


def resolve_device(core, suffix: str) -> str:
    for cand in ("MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD.1", "MYRIAD"):
        try:
            name = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if ("Myriad X" in name or "ma2480" in name.lower()) if suffix == "ma2480" else ("ma2450" in name.lower()):
                return cand
        except Exception:
            continue
    raise RuntimeError(f"no {suffix} device; available={core.available_devices}")


def greedy(model, weights, prompt_ids, steps, context):
    """Greedy decode with the tiny_llama generate() feeding convention."""
    embedded = np.zeros((context, weights.dim), np.float32)
    select = np.zeros((1, context), np.float32)
    history = list(prompt_ids)
    chosen = []
    for _ in range(steps):
        # residual-magnitude scaling: SmolLM2 residual stabilizes at |x|~19k and
        # RMSNorm squares it — x^2 = 3.6e8 overflows FP16 (max 65504) -> Inf -> the
        # norm collapses to zero -> silent all-zero output. |x| must stay < 256.
        # /128 = power of two (exact in FP16), |x| -> ~150, x^2 ~ 22.5k, and
        # RMSNorm is scale-invariant so every block computes the same function.
        embedded[: len(history)] = weights.embed[history] / 128.0
        select.fill(0)
        select[0, len(history) - 1] = 1
        logits = model({"embedded": embedded, "last_row": select})
        if not isinstance(logits, np.ndarray):
            logits = np.asarray(list(logits.values())[0])
        nxt = int(np.argmax(logits))
        chosen.append(nxt)
        history.append(nxt)
        if len(history) >= context:
            break
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--contexts", type=int, default=24)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--context-len", type=int, default=32)
    args = ap.parse_args()

    verdict = {"schema": "myriadforge.verify-2026/1", "candidate": args.name,
               "date": time.strftime("%Y-%m-%d %H:%M"), "stick": "NCS2 ma2480",
               "path": "native graph (tiny_llama split-rope port)", "context_len": args.context_len}
    weights = load_prepared(args.ckpt)
    verdict["spec"] = {k: getattr(weights, k) for k in
                       ("dim", "layers", "heads", "kv_heads", "vocab", "tied", "rope_layout")}
    verdict["memory"] = {"params_m": round(weights.parameters / 1e6, 1),
                         "fp16_mb": round(weights.parameters * 2 / 1e6, 1),
                         "ncs2_limit_mib": 224}

    model = make_model_split_rope(weights, args.context_len)
    core = Core()
    device = resolve_device(core, "ma2480")
    t0 = time.perf_counter()
    try:
        compiled = core.compile_model(model, device, {"MYRIAD_NUMBER_OF_SHAVES": 8,
                                                      "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
        verdict["compile_s"] = round(time.perf_counter() - t0, 1)
    except Exception as exc:
        verdict["verdict"] = "FAILED-OPEN"
        verdict["stage"] = "compile"
        verdict["error"] = repr(exc)[:300]
        dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs2-native.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage")}))
        return 0
    cpu = core.compile_model(model, "CPU")

    rng = np.random.default_rng(20261219)
    match = total = 0
    t0 = time.perf_counter()
    for c in range(args.contexts):
        prompt = rng.integers(1000, 40000, size=6).tolist()
        d_ids = greedy(compiled, weights, prompt, args.steps, args.context_len)
        c_ids = greedy(cpu, weights, prompt, args.steps, args.context_len)
        match += sum(a == b for a, b in zip(d_ids, c_ids))
        total += len(c_ids)
    infer_s = time.perf_counter() - t0
    verdict["parity"] = {"contexts": args.contexts, "steps": args.steps,
                         "matches": match, "total": total,
                         "ratio": round(match / total, 4)}
    verdict["session_s"] = round(infer_s, 1)
    verdict["verdict"] = "PASS" if match == total else ("FAILED-OPEN" if match / total < 0.95 else "PASS-RUNAROUND")
    verdict["stage"] = "numerics"
    dest = Path("D:/models/verify-2026/verdicts") / f"{args.name}.ncs2-native.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(verdict, indent=2))
    print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "parity", "compile_s", "session_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
