"""Bisect where the SmolLM2 graph output goes to zero on the MYRIAD.

Builds prefix graphs (0..30 layers) of the same split-rope Llama, compiles
each on ma2480 + CPU, and compares outputs layer by layer. Diagnostic for
the verify-2026 silent-zero failure.
"""
import sys
from pathlib import Path

import numpy as np
from openvino.runtime import Core, Model, opset8 as op

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from decoder_checkpoint import load_prepared  # noqa: E402

CTX = 32


def constant(v):
    return op.constant(np.asarray(v, dtype=np.float32))


def rms_norm(x, weight):
    var = op.reduce_mean(op.multiply(x, x), [-1], True)
    return op.multiply(op.divide(x, op.sqrt(op.add(var, constant(1e-5)))), constant(weight))


def dense(x, weight):
    return op.matmul(x, constant(weight), False, True)


def build(w, n_layers):
    d, heads, kv, hd = w.dim, w.heads, w.kv_heads, w.head_dim
    cos = np.cos(np.arange(CTX)[:, None] * (w.theta ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)))[None]
    sin = np.sin(np.arange(CTX)[:, None] * (w.theta ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)))[None]
    cos_c, sin_c = constant(cos), constant(sin)
    shared = np.arange(heads, dtype=np.int32) // (heads // kv)
    mask = constant(np.triu(np.full((CTX, CTX), -1e4), 1))
    scale = constant(hd ** -0.5)
    w2 = hd // 2

    def rot(p):
        h0 = op.slice(p, [0], [w2], [1], [2])
        h1 = op.slice(p, [w2], [hd], [1], [2])
        c0 = op.slice(cos_c, [0], [w2], [1], [2])
        s0 = op.slice(sin_c, [0], [w2], [1], [2])
        return op.concat([op.subtract(op.multiply(h0, c0), op.multiply(h1, s0)),
                          op.add(op.multiply(h1, c0), op.multiply(h0, s0))], 2)

    def split_heads(x, count):
        return op.transpose(op.reshape(x, [CTX, count, hd], False), [1, 0, 2])

    embedded = op.parameter([CTX, d], np.float32, name="embedded")
    select = op.parameter([1, CTX], np.float32, name="last_row")
    x = embedded
    for L in range(n_layers):
        norm = rms_norm(x, w.att_norm[L])
        q = rot(split_heads(dense(norm, w.wq[L]), heads))
        k = rot(split_heads(dense(norm, w.wk[L]), kv))
        v = split_heads(dense(norm, w.wv[L]), kv)
        k = op.gather(k, shared, 0)
        v = op.gather(v, shared, 0)
        p = op.softmax(op.add(op.multiply(op.matmul(q, k, False, True), scale), mask), -1)
        attn = op.matmul(p, v, False, False)
        joined = op.reshape(op.transpose(attn, [1, 0, 2]), [CTX, d], False)
        x = op.add(x, dense(joined, w.wo[L]))
        n2 = rms_norm(x, w.ffn_norm[L])
        up = dense(n2, w.w1[L])
        w3v = dense(n2, w.w3[L])
        gated = op.multiply(op.multiply(up, op.sigmoid(up)), w3v)  # silu(gate)*up, matching tiny_llama
        x = op.add(x, dense(gated, w.w2[L]))
    last = op.matmul(select, rms_norm(x, w.final_norm), False, False)
    return Model([op.matmul(last, constant(w.output), False, True)], [embedded, select], f"bisect-{n_layers}")


def main() -> int:
    w = load_prepared(Path(sys.argv[1] if len(sys.argv) > 1 else "D:/models/verify-2026/SmolLM2-135M.ckpt"))
    core = Core()
    rng = np.random.default_rng(20261219)
    ids = rng.integers(1000, 40000, size=6).tolist()
    emb = w.embed[ids + [100] * (CTX - len(ids))].astype(np.float32)
    sel = np.zeros((1, CTX), np.float32)
    sel[0, len(ids) - 1] = 1
    feeds = {"embedded": emb, "last_row": sel}

    for n in (0, 1, 2, 4, 8, 16, 24, 30):
        try:
            m = build(w, n)
            cm = core.compile_model(m, "MYRIAD.1.1-ma2480",
                                    {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
            out = np.asarray(list(cm(feeds).values())[0]).ravel()
            cpu = np.asarray(list(core.compile_model(m, "CPU")(feeds).values())[0]).ravel()
            cosv = float(out @ cpu / (np.linalg.norm(out) * np.linalg.norm(cpu) + 1e-12)) if np.abs(out).max() else 0.0
            print(f"layers={n:02d}: dev|{np.abs(out).max():9.3f}| cpu|{np.abs(cpu).max():9.3f}| "
                  f"dev argmax {np.argmax(out):6d} cpu argmax {np.argmax(cpu):6d} cos {cosv:.4f}", flush=True)
        except Exception as e:
            print(f"layers={n:02d}: ERROR {str(e)[:110]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
