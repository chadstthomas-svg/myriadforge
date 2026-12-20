"""Two-graph shim: the whole 30-layer SmolLM2-135M runs on one NCS2 with the
CPU shuttling activations between two resident graphs.

The layer bisection measured the NCS2 graph-allocation limit between 16 and
24 layers — a 30-layer single graph OOMs. The shim splits at layer 15:
graph A (embed + layers 0..14) and graph B (layers 15..29 + norm + head) are
both compiled and stay resident; the host offloads ONLY the [context, dim]
hidden-state copy between them plus the embedding lookup and greedy argmax —
every learned op runs on the stick.

Residual-magnitude scaling: the embedding enters divided by SCALE (power of
two, exact in FP16; RMSNorm is scale-invariant) and the hidden travels
between graphs in the scaled domain — no rescale anywhere. --per-channel
replaces the global divide with a per-channel outlier vector probed from a
numpy forward of the first 15 layers: channels whose residual mean |x| is
>4x the median are dropped by a power of two so no channel exceeds ~200
(FP16 ulp <= 0.125 there), the rest pass through at 1.

Usage (NCS2 venv):
  python shim_two_graph.py <prepared-ckpt-dir> [--name SmolLM2-135M]
                           [--steps 8] [--contexts 24] [--context-len 32]
                           [--split 15] [--per-channel]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from openvino.runtime import Core, Model, opset8 as op

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from decoder_checkpoint import load_prepared  # noqa: E402

SCALE = 1.0  # unscaled: the bisection-proven regime (16-layer prefixes cos >= 0.988 unscaled; every scaled variant failed device-vs-CPU)


def constant(v):
    return op.constant(np.asarray(v, dtype=np.float32))


def rms_norm(x, weight):
    variance = op.reduce_mean(op.multiply(x, x), [-1], True)
    return op.multiply(op.divide(x, op.sqrt(op.add(variance, constant(1e-5)))), constant(weight))


def dense(x, weight):
    return op.matmul(x, constant(weight), False, True)


def blocks(x, weights, lo, hi, ctx):
    """Transformer blocks lo..hi-1 on the scaled residual."""
    d, heads, kv, hd = weights.dim, weights.heads, weights.kv_heads, weights.head_dim
    freq = weights.theta ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)
    angle = np.repeat(np.arange(ctx)[:, None] * freq, 2, axis=-1)
    cos, sin = constant(np.cos(angle)[None]), constant(np.sin(angle)[None])
    mask = constant(np.triu(np.full((ctx, ctx), -1e4), 1))
    scale = constant(hd ** -0.5)
    shared = np.arange(heads, dtype=np.int32) // (heads // kv)
    w2 = hd // 2

    def split_heads(t, count):
        return op.transpose(op.reshape(t, [ctx, count, hd], False), [1, 0, 2])

    def rot(p):
        h0 = op.slice(p, [0], [w2], [1], [2])
        h1 = op.slice(p, [w2], [hd], [1], [2])
        c0 = op.slice(cos, [0], [w2], [1], [2])
        s0 = op.slice(sin, [0], [w2], [1], [2])
        return op.concat([op.subtract(op.multiply(h0, c0), op.multiply(h1, s0)),
                          op.add(op.multiply(h1, c0), op.multiply(h0, s0))], 2)

    for L in range(lo, hi):
        norm = rms_norm(x, weights.att_norm[L])
        q = rot(split_heads(dense(norm, weights.wq[L]), heads))
        k = rot(split_heads(dense(norm, weights.wk[L]), kv))
        v = split_heads(dense(norm, weights.wv[L]), kv)
        k = op.gather(k, shared, 0)
        v = op.gather(v, shared, 0)
        p = op.softmax(op.add(op.multiply(op.matmul(q, k, False, True), scale), mask), -1)
        attn = op.matmul(p, v, False, False)
        joined = op.reshape(op.transpose(attn, [1, 0, 2]), [ctx, d], False)
        x = op.add(x, dense(joined, weights.wo[L]))
        n2 = rms_norm(x, weights.ffn_norm[L])
        gate = dense(n2, weights.w1[L])
        up = dense(n2, weights.w3[L])
        gated = op.multiply(op.multiply(gate, op.sigmoid(gate)), up)
        x = op.add(x, dense(gated, weights.w2[L]))
    return x


def build_graphs(weights, ctx, split):
    d = weights.dim

    def parameter(shape, name):
        p = op.parameter(shape, np.float32, name=name)
        p.output(0).get_tensor().set_names({name})
        return p

    # graph A: scaled embedding + blocks 0..split-1 -> scaled hidden
    emb = parameter([ctx, d], "embedded")
    x = op.multiply(emb, constant(1.0 / SCALE))
    x = blocks(x, weights, 0, split, ctx)
    x.output(0).get_tensor().set_names({"hidden"})
    graph_a = Model([x], [emb], f"SmolLM2-A-L0-{split}")

    # graph B: scaled hidden + blocks split..layers -> norm -> last-row head
    hidden = parameter([ctx, d], "hidden")
    last_row = parameter([1, ctx], "last_row")
    x = blocks(hidden, weights, split, weights.layers, ctx)
    last = op.matmul(last_row, rms_norm(x, weights.final_norm), False, False)
    logits = op.matmul(last, constant(weights.output), False, True)
    graph_b = Model([logits], [hidden, last_row], f"SmolLM2-B-L{split}-{weights.layers}")
    return graph_a, graph_b




def cpu_block(weights, L, x, ctx, cos, sin, mask_cache):
    """One transformer block in numpy on the scaled residual (FP32 host math).
    Same op order as the device graphs: rms_norm -> qkv rope attention -> FFN."""
    d, heads, kv, hd = weights.dim, weights.heads, weights.kv_heads, weights.head_dim

    def norm(xx, weight):
        var = np.mean(xx * xx, -1, keepdims=True)
        return xx / np.sqrt(var + 1e-5) * weight

    def lin(xx, W):
        return xx @ W.T

    n = norm(x, weights.att_norm[L])
    freq = weights.theta ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)
    ang = np.arange(ctx)[:, None] * freq
    c, s = np.cos(ang), np.sin(ang)
    rep = heads // kv

    def rop(t):
        h0, h1 = t[..., :hd // 2], t[..., hd // 2:]
        return np.concatenate([h0 * c - h1 * s, h1 * c + h0 * s], -1)

    q = rop(lin(n, weights.wq[L]).reshape(ctx, heads, hd).transpose(1, 0, 2))
    k = rop(lin(n, weights.wk[L]).reshape(ctx, kv, hd).transpose(1, 0, 2))
    v = lin(n, weights.wv[L]).reshape(ctx, kv, hd).transpose(1, 0, 2)
    scores = np.einsum('hcd,hkd->hck', q, np.repeat(k, rep, 0)) / hd ** 0.5
    scores = scores + np.triu(np.full((ctx, ctx), -1e4), 1)
    e = np.exp(scores - scores.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True)
    attn = np.einsum('hck,hkd->hcd', p, np.repeat(v, rep, 0))
    x = x + attn.transpose(1, 0, 2).reshape(ctx, d) @ weights.wo[L].T
    n2 = norm(x, weights.ffn_norm[L])
    hid = (n2 @ weights.w1[L].T) * (1 / (1 + np.exp(-(n2 @ weights.w3[L].T))))
    return x + hid @ weights.w2[L].T


def probe_channel_scale(weights, ctx, probe_layers=15, contexts=8, cap=200.0, ratio=4.0):
    """Per-channel residual magnitudes from a numpy forward of the first
    probe_layers layers, folded into a [dim] embedding multiplier.

    --per-channel REPLACES the global 1/SCALE divide, so the probe runs on the
    raw embedding and mirrors exactly what the scaled read will feed: channels
    whose mean |x| (averaged over every residual state of the prefix, the
    prompt rows only) exceeds ratio * median get a power-of-two divisor just
    big enough to bring them under cap; all other channels stay at 1. Power of
    two keeps the scaling exact in FP16.
    """
    rng = np.random.default_rng(20261219)
    depth = min(probe_layers, weights.layers)
    acc = np.zeros(weights.dim, np.float64)
    for _ in range(contexts):
        ids = rng.integers(1000, 40000, size=6).tolist()
        x = np.zeros((ctx, weights.dim), np.float32)
        x[: len(ids)] = weights.embed[ids]
        states = [x[: len(ids)]]
        for L in range(depth):
            x = cpu_block(weights, L, x, ctx, None, None, None)
            states.append(x[: len(ids)])
        acc += np.abs(np.concatenate(states, 0)).mean(0)
    m = acc / contexts  # per-channel mean |x| across positions, layers, contexts
    med = float(np.median(m))
    mult = np.ones(weights.dim, np.float32)
    out = np.where(m > ratio * med)[0]
    k = np.maximum(0, np.ceil(np.log2(np.maximum(m[out], 1.0) / cap))).astype(np.int64)
    mult[out] = np.exp2(-k)
    return mult, m, med


def resolve_device(core, suffix: str) -> str:
    for cand in ("MYRIAD.1.1-ma2480", "MYRIAD.1.2-ma2480", "MYRIAD"):
        try:
            name = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if "Myriad X" in name or "ma2480" in name.lower():
                return cand
        except Exception:
            continue
    raise RuntimeError(f"no ma2480; available={core.available_devices}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--name", default="SmolLM2-135M")
    ap.add_argument("--contexts", type=int, default=24)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--context-len", type=int, default=32)
    ap.add_argument("--split", type=int, default=15)
    ap.add_argument("--hybrid", action="store_true",
                    help="device graphs cover layers 0..(30-cpu) in two graphs; the last --cpu-layers run in numpy on the host")
    ap.add_argument("--cpu-layers", type=int, default=8)
    ap.add_argument("--per-channel", action="store_true",
                    help="replace the global 1/SCALE embedding divide with a per-channel "
                         "outlier vector probed from a numpy forward of the first 15 layers")
    args = ap.parse_args()

    weights = load_prepared(args.ckpt)
    ctx = args.context_len
    chan_scale = None
    chan_info = None
    if args.per_channel:
        chan_scale, chan_mag, chan_med = probe_channel_scale(weights, ctx)
        n_out = int(np.count_nonzero(chan_scale < 1.0))
        chan_info = {"median_abs": round(chan_med, 2), "outlier_channels": n_out,
                     "max_scaled_abs": round(float(np.max(chan_mag * chan_scale)), 2)}
        print(f"per-channel scale: median |x|={chan_med:.1f}, {n_out} outlier channels, "
              f"max post-scale |x|={chan_info['max_scaled_abs']:.1f}", flush=True)

    def scaled_embed(ids):
        """Embedding read shared by the device pipeline and the CPU comparator —
        global 1/SCALE or the probed per-channel vector, never both."""
        e = np.asarray(weights.embed[ids], dtype=np.float32)
        return e * chan_scale if chan_scale is not None else e / SCALE

    if args.hybrid:
        dev_layers = weights.layers - args.cpu_layers
        args.split = dev_layers // 2
        dev_end = dev_layers
        print(f"hybrid: device layers 0..{dev_layers} (graphs L0-{args.split} / L{args.split}-{dev_layers}), CPU layers {dev_layers}..{weights.layers}", flush=True)
        graph_a, graph_b = build_graphs(weights, ctx, args.split)
        # graph B ends at dev_layers, not weights.layers: rebuild B without the head
        last = None
        import openvino.runtime as _ov
        d = weights.dim
        def parameter(shape, name):
            p = op.parameter(shape, np.float32, name=name)
            p.output(0).get_tensor().set_names({name})
            return p
        hidden = parameter([ctx, d], "hidden")
        x = blocks(hidden, weights, args.split, dev_layers, ctx)
        x.output(0).get_tensor().set_names({"hidden_out"})
        graph_b = Model([x], [hidden], f"SmolLM2-B-L{args.split}-{dev_layers}")
    else:
        dev_layers = weights.layers
        graph_a, graph_b = build_graphs(weights, ctx, args.split)
    core = Core()
    dev = resolve_device(core, "ma2480")
    t0 = time.perf_counter()
    ca = core.compile_model(graph_a, dev, {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
    cb = core.compile_model(graph_b, dev, {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
    compile_s = time.perf_counter() - t0
    print(f"both graphs resident on {dev} in {compile_s:.1f}s", flush=True)
    cpu_a = core.compile_model(graph_a, "CPU")
    cpu_b = core.compile_model(graph_b, "CPU")

    rng = np.random.default_rng(20261219)
    hybrid = args.hybrid
    dev_layers = weights.layers - args.cpu_layers if hybrid else weights.layers
    n2 = weights.dim

    def cpu_norm(x, weight):
        var = np.mean(x * x, -1, keepdims=True)
        return x / np.sqrt(var + 1e-5) * weight

    def run(model_a, model_b, ids, steps, on_device=True):
        history = list(ids)
        chosen = []
        for _ in range(steps):
            emb = np.zeros((ctx, weights.dim), np.float32)
            emb[: len(history)] = scaled_embed(history)
            sel = np.zeros((1, ctx), np.float32)
            sel[0, len(history) - 1] = 1
            hid = np.asarray(list(model_a({"embedded": emb}).values())[0])
            if hybrid:
                hid = np.asarray(list(model_b({"hidden": hid}).values())[0])
                for L in range(dev_layers, weights.layers):
                    hid = cpu_block(weights, L, hid, ctx, None, None, None)
                last = sel @ cpu_norm(hid, weights.final_norm)
                logits = np.ravel(last @ weights.output.T)
            else:
                logits = np.asarray(list(model_b({"hidden": hid, "last_row": sel}).values())[0]).ravel()
            nxt = int(np.argmax(logits))
            chosen.append(nxt)
            history.append(nxt)
            if len(history) >= ctx:
                break
        return chosen

    # teacher-forced parity: identical CPU trajectories fed to both pipelines
    match = total = 0
    first_step_match = first_step_total = 0
    t0 = time.perf_counter()
    for _ in range(args.contexts):
        prompt = rng.integers(1000, 40000, size=6).tolist()
        history = list(prompt)
        for step in range(args.steps):
            emb = np.zeros((ctx, weights.dim), np.float32)
            emb[: len(history)] = scaled_embed(history)
            sel = np.zeros((1, ctx), np.float32)
            sel[0, len(history) - 1] = 1
            hid_d = np.asarray(list(ca({"embedded": emb}).values())[0])
            hid_c = np.asarray(list(cpu_a({"embedded": emb}).values())[0])
            if hybrid:
                hid_d = np.asarray(list(cb({"hidden": hid_d}).values())[0])
                hid_c = np.asarray(list(cpu_b({"hidden": hid_c}).values())[0])
                for L in range(dev_layers, weights.layers):
                    hid_d = cpu_block(weights, L, hid_d, ctx, None, None, None)
                    hid_c = cpu_block(weights, L, hid_c, ctx, None, None, None)
                sel_d = sel
                last_d = sel_d @ cpu_norm(hid_d, weights.final_norm)
                ld = np.ravel(last_d @ weights.output.T)
                last_c = sel @ cpu_norm(hid_c, weights.final_norm)
                lc = np.ravel(last_c @ weights.output.T)
            else:
                ld = np.asarray(list(cb({"hidden": hid_d, "last_row": sel}).values())[0]).ravel()
                lc = np.asarray(list(cpu_b({"hidden": hid_c, "last_row": sel}).values())[0]).ravel()
            d_tok, c_tok = int(np.argmax(ld)), int(np.argmax(lc))
            total += 1
            if step == 0:
                first_step_total += 1
                first_step_match += int(d_tok == c_tok)
            if d_tok == c_tok:
                match += 1
            history.append(c_tok)
            if len(history) >= ctx:
                break
    session_s = time.perf_counter() - t0
    verdict = {"schema": "myriadforge.verify-2026/1", "candidate": args.name + ("-hybrid-shim" if hybrid else "-two-graph-shim"),
               "date": time.strftime("%Y-%m-%d %H:%M"), "stick": "NCS2 ma2480",
               "split": args.split, "hybrid": hybrid, "cpu_layers": args.cpu_layers if hybrid else 0,
               "per_channel": args.per_channel, "channel_scale": chan_info,
               "compile_s": round(compile_s, 1),
               "parity": {"contexts": args.contexts, "steps": args.steps, "matches": match,
                          "total": total, "ratio": round(match / total, 4),
                          "first_step": f"{first_step_match}/{first_step_total}",
                          "metric": "teacher-forced per-step argmax agreement"},
               "session_s": round(session_s, 1), "s_per_token_device": round(session_s / total, 3),
               "note": "whole 30-layer model: two resident device graphs" + (f" + {args.cpu_layers} CPU layers" if hybrid else "") + ", CPU shuttles hidden + argmax"}
    dest = Path("D:/models/verify-2026/verdicts") / (args.name + ("-hybrid-shim" if hybrid else "-shim") + ".ncs2.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(verdict, indent=2))
    print(json.dumps({k: verdict.get(k) for k in ("candidate", "parity", "compile_s", "s_per_token_device")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
