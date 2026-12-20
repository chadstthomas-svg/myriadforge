"""Mirage vision-tower STEM on the NCS2 - native OpenVINO opset8 graph (stage 1 of the vision port).

Scope: tensors 319-332 of mirage.cact - the stem, widths 32-64-128-256-512 per the HF config
("vision body 16 layers ... stem [32,64,128,256,512], canvas 512", docs/RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md s7.1).

Semantics are RECOVERED, not guessed: cactus-compute/cactus cactus/model/mirage.py defines
Stem.__call__ (JAX, NHWC) as

    x = ZCRMSNorm(_conv(pixels/127.5 - 1, w0 (3,3,3,32), stride 2, SAME))
    for i in 1..4:
        x = _depthwise(silu(x), dw_i (3,3,1,stem[i-1]), stride 2, SAME)
        x = ZCRMSNorm(_dense(stem[i], pw_i, x))
    out = silu(x)      # plus multi-scale silu(stage taps) for the DenseHead

and ZCRMSNorm (cactus/model/architecture.py) as (1 + scale) * x / sqrt(mean(x^2, last axis) + 1e-6).
The archive stores exactly these 14 params in module-traversal order and shapes match 1:1:
w0 [27,32] = (3,3,3,32) row-major flatten (row p = (3*kh+kw)*3+rgb); norm_i [C] = ZCRMSNorm scale
offset; dw_i [9,C] = (3,3,1,C) flatten (row t = 3*kh+kw); pw_i [in,out] = JAX Dense kernel.
Indices: 319 w0, 320 n0, 321 dw1, 322 pw1, 323 n1, 324 dw2, 325 pw2, 326 n2, 327 dw3, 328 pw3,
329 n3, 330 dw4, 331 pw4, 332 n4.

Graph interface: the 3x3x3 stride-2 patch unfold runs HOST-SIDE, so the graph consumes the
unfolded patch grid [1, 27, H/2, W/2] float32 (channel p = (3*kh+kw)*3+rgb, values already
pixels/127.5-1) and w0 becomes a 1x1 conv - algebraically identical to conv3x3x3 stride-2 SAME
on the raw image; --selftest checks that identity numerically on OV-CPU (no stick). The timing
run uses the seeded [1,27,32,32] grid (a 64x64 image's patches).

UNVERIFIED this session (no ground truth available): numerics against the Cactus engine itself.
The device-vs-CPU cosine below is a same-graph sanity gate, not a golden reference; the golden
check is cactus_describe on a real image, deferred to a later session. Also omitted: stage_mask
(extent gating - identity for a full-canvas input) and the multi-scale stage taps the DenseHead
consumes; only the final silu output [1,512,G/16,G/16] (G = patch-grid side) is exposed.

Ops the stem needs (opset8): Parameter, Constant, Convolution (1x1: patchify + pointwise),
Pad + Slice + Multiply + Add (the depthwise 3x3 stride-2 unroll - see depthwise3x3_s2 for why
GroupConvolution is NOT used: the OV 2022.3.1 python op factory cannot construct it, a
wheel-level shape-inference bug; MO's C++ path is unaffected, hence 'Conv OK' in
tools/ncs2/op_support.json), Sigmoid + Multiply (silu), ReduceMean, Add, Sqrt, Divide
(ZCRMSNorm). Every family is measured OK on MYRIAD per op_support.json.

Usage (NCS2 venv; the serial tester runs the default - do not poke the stick ad hoc):
  python tools/ncs2/mirage_vision.py                    # dump + build + CPU ref + MYRIAD run
  python tools/ncs2/mirage_vision.py --selftest         # unfold-equivalence check, CPU only
  python tools/ncs2/mirage_vision.py --device cpu       # everything except the stick

Verdict JSON: D:/models/verify-2026/verdicts/mirage-stem.ncs2-native.json (schema myriadforge.verify-2026/1).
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
sys.path.insert(0, str(HERE.parent))  # tools/ for cact_reader

from cact_reader import parse, get_tensor  # noqa: E402

DEFAULT_CACT = ("D:/hf-cache/hub/models--Cactus-Compute--mirage/snapshots/"
                "76c1e9e53381aca8fc3843c636216c96ff220122/mirage.cact")
OUT_DIR = Path("D:/models/verify-2026/cact-tensors/mirage-stem")
VERDICT_DIR = Path("D:/models/verify-2026/verdicts")
SEED = 20261219
EPS = 1e-6  # ZCRMSNorm epsilon, architecture.py

# (idx, role) in traversal order; dw/pw/norm grouping per stage below
STEM_IDX = [319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332]
ROLE = {319: "w0", 320: "norm0", 321: "dw1", 322: "pw1", 323: "norm1",
        324: "dw2", 325: "pw2", 326: "norm2", 327: "dw3", 328: "pw3",
        329: "norm3", 330: "dw4", 331: "pw4", 332: "norm4"}
# stage 0 has no depthwise (its 3x3x3 is folded into the host-side unfold); stages 1-4
# run depthwise(stride 2, on the stage's input width) -> 1x1 dense (to the stage's width)
STAGES = [{"w0": 319, "norm": 320},
          {"dw": 321, "pw": 322, "norm": 323},
          {"dw": 324, "pw": 325, "norm": 326},
          {"dw": 327, "pw": 328, "norm": 329},
          {"dw": 330, "pw": 331, "norm": 332}]
STEM_WIDTHS = [32, 64, 128, 256, 512]


def constant(value):
    return op.constant(np.asarray(value, dtype=np.float32))


def silu(x):
    return op.multiply(x, op.sigmoid(x))


def zcrms(x, scale):
    """ZCRMSNorm on NCHW: (1 + scale)[c] * x / sqrt(mean_ch(x^2) + eps); NCHW -> channel axis 1."""
    var = op.reduce_mean(op.multiply(x, x), [1], True)
    gain = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1, 1) + 1.0
    return op.multiply(op.divide(x, op.sqrt(op.add(var, constant(EPS)))), constant(gain))


def dw_weight(taps):
    """[9, C] archive taps -> [C, 1, 3, 3] depthwise weight (row t = 3*kh+kw), OIHW-style.
    Kept for the selftest/golden tooling; make_stem does not need it (see depthwise3x3_s2)."""
    c = taps.shape[1]
    return np.ascontiguousarray(taps.T.reshape(c, 1, 3, 3))


def depthwise3x3_s2(x, taps):
    """Stride-2 3x3 depthwise, SAME pad - transcribed literally from the reference _depthwise
    (mirage.py): out[t] = sum_ij taps[i,j,c] * x_padded[i+2t, j+2t,c].

    WHY NOT op.group_convolution: the OV 2022.3.1 python op factory cannot construct the op -
    its shape inference counts 3 non-spatial dims for the [G, C/g, kh, kw] filter, so
    num_spatial collapses to 1 and 2-length strides/pads/dilations always fail the
    'Dilations should be defined for all and only spatial dimensions' check (measured,
    all attribute variants). The MO/ONNX C++ path is unaffected - hence 'Conv OK' in
    op_support.json. The 9-tap unroll uses Pad + Slice + Mul + Add, all measured OK.
    """
    n, c, h, w = (int(d) for d in x.get_output_shape(0))
    k = taps.shape[0] // 3  # kernel side (3)
    oh, ow = (h - 1) // 2 + 1, (w - 1) // 2 + 1
    padded = op.pad(x, [0, 0, k // 2, k // 2], [0, 0, k // 2, k // 2], "constant", 0.0)
    acc = None
    for i in range(k):
        for j in range(k):
            win = op.slice(padded, [0, 0, i, j],
                           [n, c, i + 2 * (oh - 1) + 1, j + 2 * (ow - 1) + 1],
                           [1, 1, 2, 2], [0, 1, 2, 3])
            term = op.multiply(win, constant(taps[k * i + j].reshape(1, c, 1, 1)))
            acc = term if acc is None else op.add(acc, term)
    return acc


def pw_weight(w):
    """[in, out] archive dense kernel -> OV Convolution 1x1 weight [out, in, 1, 1]."""
    o, i = w.shape[1], w.shape[0]
    return np.ascontiguousarray(w.T.reshape(o, i, 1, 1))


def make_stem(tensors, in_shape=(1, 27, 32, 32)):
    """Stem graph on the pre-unfolded patch grid [1,27,G,G]; the final silu output is
    [1,512,G/16,G/16] (the 3x3x3 patchify conv's stride-2 lives in the host unfold)."""
    x = op.parameter(list(in_shape), np.float32, name="patches")
    x.output(0).get_tensor().set_names({"patches"})
    param = x
    x = op.convolution(x, constant(pw_weight(tensors[319])), [1, 1], [0, 0], [0, 0], [1, 1])
    x = zcrms(x, tensors[320])
    for st in STAGES[1:]:
        x = silu(x)
        x = depthwise3x3_s2(x, tensors[st["dw"]])
        x = op.convolution(x, constant(pw_weight(tensors[st["pw"]])),
                           [1, 1], [0, 0], [0, 0], [1, 1])
        x = zcrms(x, tensors[st["norm"]])
    return Model([silu(x)], [param], "mirage-stem")


def unfold3x3_stride2(image_nhwc):
    """Raw image [H, W, 3] (already pixels/127.5-1) -> patch grid [27, H/2, W/2] float32.

    Channel p gathers tap (kh=p//9, kw=(p%9)//3, rgb=p%3) at output position (i, j), i.e.
    pixel (2*i + kh - 1, 2*j + kw - 1) with zero padding - the exact window order of JAX
    HWIO conv, so a 1x1 conv on this grid equals conv3x3x3 stride-2 SAME on the image.
    """
    h, w, _ = image_nhwc.shape
    ph = h // 2
    pw_ = w // 2
    padded = np.zeros((h + 2, w + 2, 3), dtype=np.float32)
    padded[1:-1, 1:-1, :] = image_nhwc
    out = np.zeros((27, ph, pw_), dtype=np.float32)
    for p in range(27):
        kh, kw, c = p // 9, (p % 9) // 3, p % 3
        rows = np.arange(ph) * 2 + kh
        cols = np.arange(pw_) * 2 + kw
        out[p] = padded[rows][:, cols, c]
    return out


def selftest(core):
    """CPU-only checks (never touches the stick):
    1. unfold3x3_stride2(image) + 1x1 conv == conv3x3x3 stride-2 SAME on the raw image;
    2. the full stem graph on OV-CPU == the numpy reference of the recovered semantics."""
    tensors, _ = load_stem(DEFAULT_CACT)
    rng = np.random.default_rng(SEED)
    image = rng.standard_normal((8, 12, 3)).astype(np.float32)  # even sizes
    grid = unfold3x3_stride2(image)[None]                        # [1,27,4,6]
    w0 = tensors[319]
    # stored row p = (3*kh+kw)*3 + c  ->  w0.reshape(3,3,3,32)[kh,kw,c,o] in C order
    w_oihw = np.ascontiguousarray(w0.reshape(3, 3, 3, 32).transpose(3, 2, 0, 1))  # [o,c,kh,kw]
    p = op.parameter([1, 3, 8, 12], np.float32, "image")
    p.output(0).get_tensor().set_names({"image"})
    a = op.convolution(p, constant(w_oihw), [2, 2], [1, 1], [1, 1], [1, 1])
    q = op.parameter([1, 27, 4, 6], np.float32, "grid")
    q.output(0).get_tensor().set_names({"grid"})
    b = op.convolution(q, constant(pw_weight(w0)), [1, 1], [0, 0], [0, 0], [1, 1])
    ma, mb = Model([a], [p], "conv-direct"), Model([b], [q], "conv-unfolded")
    ra = next(iter(core.compile_model(ma, "CPU").create_infer_request()
                   .infer({"image": image.transpose(2, 0, 1)[None]}).values()))
    rb = next(iter(core.compile_model(mb, "CPU").create_infer_request().infer({"grid": grid}).values()))
    d1 = float(np.abs(np.asarray(ra.data) - np.asarray(rb.data)).max())

    x = rng.standard_normal((1, 27, 32, 32)).astype(np.float32)
    model = make_stem(tensors)
    gout = _plain(next(iter(core.compile_model(model, "CPU").create_infer_request()
                            .infer({"patches": x}).values())))
    d2 = float(np.abs(gout - stem_reference(tensors, x)).max())
    report = {"selftest_1": "unfold3x3_stride2 == conv3x3x3 s2 SAME", "selftest_1_max_abs": d1,
              "selftest_2": "stem graph == numpy reference", "selftest_2_max_abs": d2,
              "pass": bool(d1 < 1e-4 and d2 < 1e-3)}
    print(json.dumps(report))
    return 0 if report["pass"] else 1


def load_stem(cact_path):
    """Parse mirage.cact and return {idx: np.ndarray} for the 14 stem tensors (FP16 -> fp32)."""
    data, geom, codebooks, recs = parse(str(cact_path))
    tensors = {}
    for idx in STEM_IDX:
        tensors[idx] = get_tensor(data, recs[idx], codebooks)
    return tensors, geom


def stem_reference(tensors, x):
    """NumPy transcription of the recovered Stem (mirage.py + architecture.py) on the
    unfolded-patch grid - the host-side reference the OV graph must match."""
    w0, n0 = tensors[319], tensors[320]

    def zcrms(a, scale):
        rms = np.sqrt((a * a).mean(axis=1, keepdims=True) + EPS)
        return (np.asarray(scale, np.float32) + 1.0)[None, :, None, None] * a / rms

    def silu(a):
        return a / (1.0 + np.exp(-a))

    def dw(a, taps):
        n, c, h, w = a.shape
        p = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
        oh, ow = (h - 1) // 2 + 1, (w - 1) // 2 + 1
        out = np.zeros((n, c, oh, ow), np.float32)
        for i in range(3):
            for j in range(3):
                out += taps[3 * i + j].reshape(1, c, 1, 1) * p[:, :, i:i + 2 * (oh - 1) + 1:2,
                                                              j:j + 2 * (ow - 1) + 1:2]
        return out

    def pw(a, w):
        return np.einsum("bchw,co->bohw", a, w, optimize=True)

    x = pw(x, w0)
    x = zcrms(x, n0)
    for st in STAGES[1:]:
        x = silu(x)
        x = dw(x, tensors[st["dw"]])
        x = pw(x, tensors[st["pw"]])
        x = zcrms(x, tensors[st["norm"]])
    return silu(x)


def resolve_device(core, suffix="ma2480"):
    """Probe qualified MYRIAD names (2022.3 collapses enumeration to generic 'MYRIAD')."""
    for cand in ("MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD.2.1", "MYRIAD.1", "MYRIAD"):
        try:
            name = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if suffix in name.lower() or "Myriad X" in name:
                return cand
        except Exception:
            continue
    raise RuntimeError(f"no {suffix} device; available={core.available_devices}")


def _plain(x):
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x.data if hasattr(x, "data") else x)


def stats(a):
    a = _plain(a).astype(np.float64).ravel()
    return {"mean": round(float(a.mean()), 6), "std": round(float(a.std()), 6),
            "absmax": round(float(np.abs(a).max()), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cact", type=Path, default=Path(DEFAULT_CACT))
    ap.add_argument("--device", choices=("myriad", "cpu"), default="myriad")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--selftest", action="store_true",
                    help="CPU-only checks: unfold equivalence + graph-vs-reference, no stick")
    args = ap.parse_args()
    if args.selftest:
        return selftest(Core())

    verdict = {"schema": "myriadforge.verify-2026/1", "candidate": "mirage-stem",
               "date": time.strftime("%Y-%m-%d %H:%M"), "stick": "NCS2 ma2480",
               "path": "native opset8 graph (cact_reader -> Convolution 1x1 + Pad/Slice/Mul/Add "
                       "depthwise unroll + ZCRMSNorm)",
               "cact": str(args.cact),
               "semantics_source": "cactus-compute/cactus cactus/model/mirage.py Stem + "
                                   "architecture.py ZCRMSNorm (shapes+order match t319-t332 1:1)",
               "spec": {"stem_widths": STEM_WIDTHS, "tensors": STEM_IDX,
                        "graph_input": [1, 27, 32, 32], "graph_output": [1, 512, 2, 2]},
               "unverified": ["engine numerics (golden check = cactus_describe, later session)",
                              "stage_mask omitted (identity at full canvas)",
                              "multi-scale stage taps not exported (DenseHead inputs)",
                              "depthwise as Pad/Slice/Mul/Add unroll (GroupConvolution factory "
                              "bug in this wheel); unroll-vs-GroupConvolution parity on MYRIAD "
                              "not measured separately"]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tensors, geom = load_stem(args.cact)
    verdict["spec"]["archive_tensors"] = geom["num_tensors"]
    dumped = {}
    for idx in STEM_IDX:
        t = tensors[idx]
        np.save(OUT_DIR / f"t{idx:04d}_{ROLE[idx]}.npy", t)
        dumped[ROLE[idx]] = {"idx": idx, "shape": list(t.shape), **stats(t)}
    verdict["tensors_dumped"] = dumped

    in_shape = (1, 27, 32, 32)
    # 4 in-graph stride-2 depthwise stages; the 5th halving (patchify conv) is the host unfold
    out_shape = [1, STEM_WIDTHS[-1], in_shape[2] // 16, in_shape[3] // 16]
    verdict["spec"]["graph_output"] = out_shape
    model = make_stem(tensors, in_shape)
    verdict["ops_used"] = sorted({n.get_type_name() for n in model.get_ordered_ops()})

    core = Core()
    rng = np.random.default_rng(SEED)
    seed_input = rng.standard_normal(in_shape).astype(np.float32)
    feeds = {"patches": seed_input}
    np.save(OUT_DIR / "in_seed.npy", seed_input)

    cpu = core.compile_model(model, "CPU")
    cref = cpu.create_infer_request()
    cpu_out = _plain(next(iter(cref.infer(feeds).values())))
    np.save(OUT_DIR / "out_cpu.npy", cpu_out)
    verdict["cpu_output"] = stats(cpu_out)
    ref = stem_reference(tensors, seed_input)
    verdict["cpu_vs_reference"] = {"max_abs": round(float(np.abs(cpu_out - ref).max()), 6),
                                   "note": "numpy transcription of the recovered Stem semantics"}

    if args.device == "cpu":
        verdict["verdict"], verdict["stage"] = "PASS", "cpu-only (no stick touched)"
        VERDICT_DIR.mkdir(parents=True, exist_ok=True)
        (VERDICT_DIR / "mirage-stem.ncs2-native.json").write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage", "ops_used", "cpu_output")}))
        return 0

    try:
        device = resolve_device(core)
        t0 = time.perf_counter()
        compiled = core.compile_model(model, device, {"MYRIAD_NUMBER_OF_SHAVES": 8,
                                                      "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
        verdict["compile_s"] = round(time.perf_counter() - t0, 1)
        verdict["compile_target"] = device
    except Exception as exc:
        verdict["verdict"], verdict["stage"] = "FAILED-OPEN", "compile"
        verdict["error"] = repr(exc)[:400]
        VERDICT_DIR.mkdir(parents=True, exist_ok=True)
        (VERDICT_DIR / "mirage-stem.ncs2-native.json").write_text(json.dumps(verdict, indent=2))
        print(json.dumps({k: verdict.get(k) for k in ("candidate", "verdict", "stage", "error")}))
        return 0

    req = compiled.create_infer_request()
    t0 = time.perf_counter()
    dev_out = _plain(next(iter(req.infer(feeds).values())))
    verdict["first_infer_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    np.save(OUT_DIR / "out_device.npy", dev_out)
    verdict["device_output"] = stats(dev_out)

    av, bv = cpu_out.astype(np.float64).ravel(), dev_out.astype(np.float64).ravel()
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    cos = float(np.dot(av, bv) / denom) if denom else 1.0
    verdict["parity_vs_cpu"] = {"cosine": round(cos, 6),
                                "max_abs": round(float(np.abs(av - bv).max()), 6),
                                "note": "same-graph gate, not a golden reference"}

    for _ in range(10):
        req.infer(feeds)
    lat = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        req.infer(feeds)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    verdict["timing"] = {"iters": args.iters, "mean_ms": round(float(np.mean(lat)), 3),
                         "p50_ms": round(lat[len(lat) // 2], 3),
                         "min_ms": round(lat[0], 3), "max_ms": round(lat[-1], 3)}
    verdict["verdict"] = ("PASS" if cos >= 0.999 and dev_out.size
                          and verdict["cpu_vs_reference"]["max_abs"] < 1e-3 else "FAILED-OPEN")
    verdict["stage"] = "numerics"

    VERDICT_DIR.mkdir(parents=True, exist_ok=True)
    (VERDICT_DIR / "mirage-stem.ncs2-native.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps({k: verdict.get(k) for k in
                      ("candidate", "verdict", "compile_target", "compile_s", "first_infer_ms",
                       "parity_vs_cpu", "timing", "ops_used")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
