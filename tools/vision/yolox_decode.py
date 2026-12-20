"""YOLOX-tiny detection decode: raw [1, N, 85] device output -> boxes JSON.

The detector runs on the NCS2 (MYRIAD ma2480) and returns anchors only:
  85 = 4 box coords (center cx, cy, w, h in input pixels) + 1 objectness
       + 80 COCO class scores. Objectness/class scores arrive sigmoided from
       the graph; the score multiply, center-xywh -> corner-xyxy conversion
       and NMS are deterministic host post-processing (this file).

Modes:
  --selftest  synthetic [1, N, 85] arrays with planted boxes; asserts NMS
              keeps the planted boxes and suppresses their near-duplicate.
              No stick needed.
  --device    compile the IR on the NCS2, infer once on a seeded input,
              decode, and write vision/yolox-detect.json.

Anchor-count note: the device-verified IR (D:/models/verify-2026/ir/
yolox-tiny.xml, converted from yolox-tiny-op11.onnx) reports [1, 3549, 85]
at 416x416 (grids 52^2 + 26^2 + 13^2, strides 8/16/32). The decoder is
anchor-count agnostic and equally accepts [1, 8400, 85] (the 640x640 grid).

NCS2 venv (OpenVINO 2022.3.1):
  D:/NTVStudy/tools/ncs2/.venv/Scripts/python.exe tools/vision/yolox_decode.py --device
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

DEFAULT_MODEL = "D:/models/verify-2026/vision/yolox-tiny/yolox_tiny.xml"
# Verifier-serialized IR (tools/ncs2/verify_2026.py -> ir/yolox-tiny.xml, the
# one that compiled and PASSed at 96.24 ms). The requested IR carries opset14
# MaxPools that OpenVINO 2022.3.1 cannot read, so it is the load fallback.
FALLBACK_MODEL = "D:/models/verify-2026/ir/yolox-tiny.xml"

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two [4] corner-format boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list:
    """Greedy NMS over corner-format boxes; returns kept indices, best first."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-12)
        order = rest[iou <= iou_threshold]
    return keep


def decode_yolox(raw: np.ndarray, box_format: str = "xywh",
                 score_threshold: float = 0.25,
                 iou_threshold: float = 0.45,
                 top_n: int = 100) -> list:
    """Decode a raw [1, N, 85] (or [N, 85]) YOLOX output into detections.

    Returns dicts {class_id, class_name, score, bbox:[x1,y1,x2,y2]} sorted by
    score descending, top-N after per-class NMS (YOLOX demo semantics: the
    graph picks argmax class per anchor; NMS runs independently per class).
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 3:
        raw = raw[0]
    if raw.ndim != 2 or raw.shape[1] < 85:
        raise ValueError(f"expected [N, 85] anchors, got {raw.shape}")
    # columns 4..84 are post-sigmoid scores, bounded by [0, 1]; a transposed
    # [1, 85, N] tensor smuggles box coordinates into those columns, so the
    # bound doubles as a layout guard (rejects rather than misdecodes).
    if raw[:, 4:].max() > 1.0 + 1e-3 or raw[:, 4:].min() < -1e-3:
        raise ValueError(
            f"score columns 4..84 must lie in [0, 1] (post-sigmoid); got range "
            f"[{raw[:, 4:].min():.4g}, {raw[:, 4:].max():.4g}] for shape "
            f"{raw.shape} — tensor looks transposed or mis-normalized")
    boxes_raw = raw[:, :4]
    obj = raw[:, 4:5]
    cls = raw[:, 5:]
    scores_all = obj * cls
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(raw)), class_ids]
    if box_format == "xywh":  # center cx, cy, w, h -> corner xyxy
        cx, cy, w, h = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    elif box_format == "xyxy":  # already corner format, passthrough
        boxes = boxes_raw
    else:
        raise ValueError(f"unknown box_format {box_format!r}")
    mask = scores > score_threshold
    boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
    keep = []
    for cid in np.unique(class_ids):
        sel = np.nonzero(class_ids == cid)[0]
        keep.extend(sel[_nms(boxes[sel], scores[sel], iou_threshold)])
    keep = sorted(keep, key=lambda i: -scores[i])[:top_n]
    return [
        {
            "class_id": int(class_ids[i]),
            "class_name": COCO_NAMES[class_ids[i]] if class_ids[i] < len(COCO_NAMES)
                          else str(int(class_ids[i])),
            "score": round(float(scores[i]), 4),
            "bbox": [round(float(v), 2) for v in boxes[i]],
        }
        for i in keep
    ]


def _plain(x) -> np.ndarray:
    """openvino Tensor -> numpy (mirror of tools/ncs2/verify_2026.py)."""
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x.data if hasattr(x, "data") else x)


def _resolve_device(core, requested: str) -> str:
    """Qualified MYRIAD.N.N-maXXXX names are compile-target overrides; probe
    candidates and match FULL_DEVICE_NAME if the requested one is not present
    (same ladder as tools/ncs2/verify_2026.py)."""
    try:
        name = str(core.get_property(requested, "FULL_DEVICE_NAME"))
        if "MYRIAD" in name.upper():
            return requested
    except Exception:
        pass
    for cand in ("MYRIAD.1.1-ma2480", "MYRIAD.1.2-ma2480",
                 "MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD.2.1", "MYRIAD"):
        try:
            name = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if "Myriad X" in name or "ma2480" in name.lower():
                return cand
        except Exception:
            continue
    raise RuntimeError(f"no MYRIAD ma2480 target found; available={core.available_devices}")


def run_device(args) -> int:
    from openvino.runtime import Core

    summary = {
        "schema": "myriadforge.yolox-detect/1",
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "model_requested": args.model,
        "device_requested": args.device_name,
        "seed": args.seed,
        "decode": {
            "box_format": args.box_format,
            "score_threshold": args.score_threshold,
            "iou_threshold": args.iou_threshold,
            "top_n": args.top_n,
        },
    }
    core = Core()
    t0 = time.perf_counter()
    model = None
    for label, path in (("requested", args.model), ("fallback", args.fallback_model)):
        try:
            model = core.read_model(path)
            summary["ir_used"] = path
            summary["ir_source"] = label
            break
        except Exception as exc:
            summary.setdefault("load_errors", []).append({"ir": path, "error": repr(exc)[:220]})
    if model is None:
        print(json.dumps({"verdict": "FAILED-OPEN", "stage": "read_model", **summary}))
        return 2
    summary["read_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    device = _resolve_device(core, args.device_name)
    summary["device_used"] = device
    compiled = None
    attempts = [
        ("8shave-8cmx", {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8}),
        ("default", {}),
    ]
    for label, props in attempts:
        try:
            compiled = core.compile_model(model, device, props)
            summary["compile_config"] = label
            break
        except Exception as exc:
            summary.setdefault("compile_attempts", []).append(
                {"config": label, "error": repr(exc)[:220]})
    if compiled is None:
        print(json.dumps({"verdict": "FAILED-OPEN", "stage": "compile", **summary}))
        return 2
    summary["compile_s"] = round(time.perf_counter() - t0, 2)

    inputs = list(compiled.inputs)
    shape = [int(d) for d in inputs[0].shape]
    if any(d < 1 for d in shape):
        print(json.dumps({"verdict": "FAILED-OPEN", "stage": "input_shape",
                          "detail": f"dynamic shape {shape}", **summary}))
        return 2
    summary["input_shape"] = shape
    rng = np.random.default_rng(args.seed)
    feeds = {inp.any_name: rng.standard_normal([int(d) for d in inp.shape]).astype(np.float32)
             for inp in inputs}

    t0 = time.perf_counter()
    req = compiled.create_infer_request()
    req.infer(feeds)
    summary["first_infer_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    out_idx = 0
    for i, o in enumerate(compiled.outputs):
        try:
            dims = [int(d) for d in o.partial_shape]
        except Exception:
            continue
        if len(dims) == 3 and dims[-1] == 85:
            out_idx = i
            break
    raw = _plain(req.outputs[out_idx])
    summary["output_shape"] = list(raw.shape)

    t0 = time.perf_counter()
    detections = decode_yolox(raw, args.box_format, args.score_threshold,
                              args.iou_threshold, args.top_n)
    summary["decode"]["decode_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    summary["decode"]["anchors"] = int(raw.shape[-2] if raw.ndim == 3 else raw.shape[0])
    summary["detections"] = detections
    summary["verdict"] = "OK"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    summary["output"] = str(out_path)
    print(json.dumps(summary))
    return 0


def _plant(n_anchors: int, seed: int):
    """Synthetic [1, n_anchors, 85] raw output with planted boxes + a
    near-duplicate that per-class NMS must suppress."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.0, 0.002, size=(1, n_anchors, 85)).astype(np.float32)
    planted = [  # (anchor_idx, cxcywh, obj, class_id, class_score)
        (1234 % n_anchors, (200.0, 150.0, 60.0, 120.0), 0.95, 15, 0.90),
        (5555 % n_anchors, (350.0, 300.0, 100.0, 80.0), 0.90, 2, 0.85),
        (7000 % n_anchors, (80.0, 350.0, 40.0, 40.0), 0.85, 55, 0.95),
    ]
    duplicate = (1240 % n_anchors, (201.0, 151.0, 61.0, 121.0), 0.93, 15, 0.85)
    expected = []
    for idx, cxcywh, obj, cid, cscore in planted + [duplicate]:
        raw[0, idx, 0:4] = cxcywh
        raw[0, idx, 4] = obj
        raw[0, idx, 5 + cid] = cscore
        cx, cy, w, h = cxcywh
        expected.append({
            "anchor": idx,
            "class_id": cid,
            "score": round(obj * cscore, 4),
            "bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            "expect_kept": (idx, cid) in [(p[0], p[3]) for p in planted],
        })
    return raw, expected


def run_selftest(args) -> int:
    failures = []
    for n_anchors in (8400, 3549):  # 640-grid per brief + 416-grid device truth
        raw, expected = _plant(n_anchors, args.seed)
        dets = decode_yolox(raw, args.box_format, args.score_threshold,
                            args.iou_threshold, args.top_n)
        tag = f"[selftest N={n_anchors}]"

        # planted IoU sanity: the duplicate really overlaps anchor 1234
        dup = expected[3]
        plant0 = expected[0]
        overlap = iou_xyxy(np.array(dup["bbox"]), np.array(plant0["bbox"]))
        if overlap <= args.iou_threshold:
            failures.append(f"{tag} fixture broken: dup IoU {overlap:.3f} <= {args.iou_threshold}")

        kept = [d for d in dets]
        if len(kept) != 3:
            failures.append(f"{tag} expected 3 detections after NMS, got {len(kept)}: {kept}")
        scores = [d["score"] for d in kept]
        if scores != sorted(scores, reverse=True):
            failures.append(f"{tag} detections not score-descending: {scores}")
        if sum(1 for d in kept if d["class_id"] == 15) != 1:
            failures.append(f"{tag} near-duplicate of class 15 survived NMS: "
                            f"{[d for d in kept if d['class_id'] == 15]}")
        for exp in expected:
            if not exp["expect_kept"]:
                continue
            match = [d for d in kept
                     if d["class_id"] == exp["class_id"]
                     and abs(d["score"] - exp["score"]) <= 1e-4
                     and max(abs(a - b) for a, b in zip(d["bbox"], exp["bbox"])) <= 1e-3]
            if not match:
                failures.append(f"{tag} planted box not recovered: {exp} among {kept}")
        again = decode_yolox(raw, args.box_format, args.score_threshold,
                             args.iou_threshold, args.top_n)
        if again != dets:
            failures.append(f"{tag} decode not deterministic")
        # negative: transposed layout [1, 85, N] must be rejected, not misdecoded
        try:
            decode_yolox(np.ascontiguousarray(raw.transpose(0, 2, 1)))
            failures.append(f"{tag} transposed [1,85,N] input was accepted")
        except ValueError:
            pass
        print(f"{tag} detections={len(dets)} "
              f"classes={[d['class_name'] for d in dets]} "
              f"scores={[d['score'] for d in dets]} OK")

    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        print("SELFTEST FAIL")
        return 1
    print("SELFTEST PASS")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="YOLOX-tiny raw-output decode (boxes) for the NCS2 MYRIAD port")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--device", action="store_true",
                   help="compile IR on the stick, infer once, decode, write JSON")
    g.add_argument("--selftest", action="store_true",
                   help="decode planted synthetic outputs, assert NMS (no stick)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--fallback-model", default=FALLBACK_MODEL)
    p.add_argument("--device-name", default="MYRIAD.1.1-ma2480")
    p.add_argument("--output", default=str(REPO_ROOT / "vision" / "yolox-detect.json"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--score-threshold", type=float, default=0.25)
    p.add_argument("--iou-threshold", type=float, default=0.45)
    p.add_argument("--top-n", type=int, default=100)
    p.add_argument("--box-format", choices=("xywh", "xyxy"), default="xywh",
                   help="raw box coords: xywh = center cx,cy,w,h; xyxy = corners")
    args = p.parse_args()
    return run_device(args) if args.device else run_selftest(args)


if __name__ == "__main__":
    sys.exit(main())
