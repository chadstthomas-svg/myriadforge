"""Replay exact mono PCM holdout windows on BreakShot's ONNX and NCS1 backends.

The manifest contains one already-framed PCM16 window per row. Clip-level
speech fires describe this screening cohort and its actual audio exposure.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter_ns
import wave

import numpy as np

from eval_vad import HOP, RATE, WIN_FRAMES, logmel
from vad_spec import ACCEPTANCE, CLASSES, CLASS_IDX, FIRE_THRESHOLD


SAMPLES = (WIN_FRAMES - 1) * HOP + 400


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_features(row, root):
    path = (root / row["wav"]).resolve()
    if root not in path.parents or sha256(path) != row["sha256"]:
        raise ValueError("Fixture path or checksum mismatch: {}".format(row["id"]))
    with wave.open(str(path), "rb") as wav:
        shape = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes())
        if shape != (1, 2, RATE, SAMPLES):
            raise ValueError("Expected a fixed mono PCM16 window: {}".format(row["id"]))
        samples = np.frombuffer(wav.readframes(SAMPLES), dtype="<i2").astype(np.float32)
    return logmel(samples / 32768.0)[None, ...]


def cold_usb_identity():
    command = [
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-PnpDevice -PresentOnly | Where-Object InstanceId -like 'USB*VID_03E7*' | "
        "Select-Object -ExpandProperty InstanceId",
    ]
    output = subprocess.check_output(command, text=True, timeout=15)
    ids = re.findall(r"^USB\\VID_03E7&PID_([0-9A-F]{4})\\", output,
                     flags=re.I | re.M)
    if [device.upper() for device in ids] != ["2150"]:
        raise RuntimeError("Expected one cold Intel NCS1 with product ID 2150; found {}".format(ids))
    return "03E7:2150"


def runner(args, model, digest):
    if args.backend == "cpu":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda features: sess.run(None, {name: features})[0], {
            "runtime": "ONNX Runtime " + ort.__version__,
            "onnx_sha256": digest,
            "intra_op_threads": 1,
        }

    identity = cold_usb_identity()
    sys.path.insert(0, str(args.toolchain.resolve()))
    import ncs1_paths
    ncs1_paths.setup()
    from openvino.inference_engine import IECore
    ir = args.bundle / "ir" / digest
    xml, binary = ir / "model.xml", ir / "model.bin"
    core = IECore()
    network = core.read_network(model=str(xml), weights=str(binary))
    name = list(network.input_info if hasattr(network, "input_info") else network.inputs)[0]
    executable = core.load_network(network=network, device_name="MYRIAD", num_requests=1)
    return lambda features: next(iter(executable.infer({name: features}).values())), {
        "runtime": "OpenVINO 2020.3.2 MYRIAD",
        "cold_usb_id": identity,
        "onnx_sha256": digest,
        "xml_sha256": sha256(xml),
        "bin_sha256": sha256(binary),
    }


def percentiles(values):
    p50, p95 = np.percentile(values, (50, 95))
    return {"p50_ms": round(float(p50), 4), "p95_ms": round(float(p95), 4)}


def labels_from_output(output):
    logits = np.asarray(output,dtype=np.float64).reshape(-1)
    if logits.shape != (len(CLASSES),) or not np.isfinite(logits).all():
        raise ValueError("Expected three finite model logits")
    normalized = np.exp(logits-logits.max())
    confidence = float(normalized[CLASS_IDX["speech"]] / normalized.sum())
    prediction = CLASSES[int(np.argmax(logits))]
    return prediction, confidence, prediction == "speech" and confidence >= FIRE_THRESHOLD


def summarize(rows):
    total = len(rows)
    confusion = Counter((row["label"],row["prediction"]) for row in rows)
    speech = sum(row["label"] == "speech" for row in rows)
    true_fire = sum(row["label"] == "speech" and row["speech_fire"] for row in rows)
    false_fire = sum(row["label"] != "speech" and row["speech_fire"] for row in rows)
    return {
        "windows": total,
        "speech_windows": speech,
        "argmax_accuracy": sum(a == b for a,b in confusion.elements()) / total,
        "confusion": {a: {b: confusion[a,b] for b in CLASSES} for a in CLASSES},
        "speech_fires": true_fire,
        "speech_recall": None if not speech else true_fire/speech,
        "false_fires": false_fire,
        "non_speech_windows": total-speech,
        "non_speech_audio_s": round((total-speech)*SAMPLES/RATE,3),
    }


def evaluate(args):
    manifest = args.manifest.resolve()
    rows = [json.loads(s) for s in manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Require nonempty fixture rows with unique IDs")
    if any(row["label"] not in CLASS_IDX for row in rows):
        raise ValueError("Unrecognized fixture class")
    model = args.bundle/"model.onnx"
    digest = sha256(model)
    info = json.loads((args.bundle/"model.json").read_text(encoding="utf-8"))
    if info["onnx_sha256"] != digest:
        raise ValueError("Bundle model digest differs from metadata")
    start = perf_counter_ns()
    run, provenance = runner(args, model, digest)
    setup_ms = (perf_counter_ns()-start)/1e6
    feature_ms, exec_ms = [], []
    warm = load_features(rows[0],manifest.parent)
    for _ in range(5):
        run(warm)
    predictions = []
    for row in rows:
        t0 = perf_counter_ns()
        features = load_features(row,manifest.parent)
        t1 = perf_counter_ns()
        out = run(features)
        t2 = perf_counter_ns()
        prediction, confidence, fire = labels_from_output(out)
        feature_ms.append((t1-t0)/1e6)
        exec_ms.append((t2-t1)/1e6)
        predictions.append({"id":row["id"],"label":row["label"],"group":row["group"],
                            "prediction":prediction,"speech_confidence":confidence,"speech_fire":fire})
    groups = dict.fromkeys(row["group"] for row in rows)
    result = {
        "manifest_sha256": sha256(manifest),
        "speech_threshold": FIRE_THRESHOLD,
        "speech_recall_target": ACCEPTANCE["speech_recall_min"],
        "backend": args.backend,
        **provenance,
        "setup_ms": round(setup_ms, 3),
        "frontend_with_wav_io_and_checksum": percentiles(feature_ms),
        "backend_infer_after_five_warmups": percentiles(exec_ms),
        "cohorts": {g:summarize([r for r in predictions if r["group"]==g]) for g in groups},
        "predictions": predictions,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(result,output,indent=2,allow_nan=False)
        output.write("\n")
    print(json.dumps({k:result[k] for k in ("backend","backend_infer_after_five_warmups","cohorts")}),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest",type=Path,required=True)
    cli.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parent/"bundles"/"vad")
    cli.add_argument("--backend",choices=("cpu","myriad"),required=True)
    cli.add_argument("--toolchain",type=Path,default=Path("D:/NTVStudy/tools/ncs1"))
    cli.add_argument("--out",type=Path,required=True)
    evaluate(cli.parse_args())
