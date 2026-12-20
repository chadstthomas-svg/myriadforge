"""Unified stick service — one HTTP daemon exposing every evaluated task model.

Design (the measured architecture rules):
- ONE persistent worker process per stick lane (NCS1: Python 3.7 / OpenVINO
  2020.3.2; NCS2: Python 3.10 / 2022.3.1) — never per-request processes; the
  daemon talks to workers over framed stdio (the gate_daemon pattern).
- ONE inference per stick at a time: concurrent requests queue (FIFO) or
  return 409 with --strict-concurrency.
- Every response names its placement: device / cpu / hybrid — a CPU fallback
  is never silently credited as NCS inference.
- stdlib only in the daemon (http.server + subprocess + threading); no new
  dependencies for the control plane.

Endpoints (POST JSON in / JSON out unless noted):
  GET  /devices          lane registry + worker health
  POST /gate             {image_b64, threshold?, device?}   -> event JSON
  POST /knn              {queries_b64, table_id?}           -> scores
  POST /whisper-encode   {mel_b64}                          -> hidden features (NCS2, 15 s windows)
  POST /decide           {text, device?}                    -> MagicEightBall decision
  POST /railshot         {stream_id, seq, append}           -> decision row (journal persisted)
  POST /shutdown         {token?}                           -> graceful stop

Usage:
  uv run myriadforge-serve --host 127.0.0.1 --port 8766 [--strict-concurrency]

The workers are spawned from the pinned venvs (tools/ncs1/.venv,
tools/ncs2/.venv); each worker loads its bundle lazily on first request so
startup stays fast and a missing stick only fails that lane.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT
def _resolve_py(lane: str) -> Path:
    """Worker venv resolution: env override, then repo, then the research
    workspace (D:/NTVStudy) where the pinned runtimes were first provisioned."""
    env = os.environ.get(f"MYRIAD_{lane.upper()}_PYTHON")
    if env and Path(env).exists():
        return Path(env)
    for root in (REPO, Path("D:/NTVStudy")):
        cand = root / "tools" / lane / ".venv" / "Scripts" / "python.exe"
        if cand.exists():
            return cand
    return REPO / "tools" / lane / ".venv" / "Scripts" / "python.exe"


NCS1_PY = _resolve_py("ncs1")
NCS2_PY = _resolve_py("ncs2")

MARKER = "STICK_SVC "

WORKER_SRC_NCS1 = r'''
"""NCS1 lane worker: MagicEightBall decide over the radix bundle via onnxruntime.

Runs in the pinned Python 3.7 venv (onnxruntime 1.10.0 + sentencepiece 0.1.99).
The radix bundle is served through the same feeding convention as the railshot
CPU backend (labs/shave_models/boolean/portable_runtime.py): host-side
policy.text_atoms -> radix gather address -> int32 features[128] -> packed
FP16 radix word -> policy result. The engine loads lazily on the first decide
request so lane startup stays instant and a missing bundle only fails decide.
"""
import json, sys
from pathlib import Path

MARKER = "STICK_SVC "
LABS_BOOLEAN = Path("@@LABS_BOOLEAN@@")
BUNDLE_ONNX = LABS_BOOLEAN / "bundles" / "magiceightball-radix" / "model.onnx"
loaded = {}

def emit(obj):
    sys.stdout.write(MARKER + json.dumps(obj) + "\n")
    sys.stdout.flush()

def decide_engine():
    if "engine" not in loaded:
        # Sibling imports are the released-runner convention; railshot does
        # the same sys.path insert before importing PortableRuntime. The
        # bundle check (onnx sha256), tokenizer load and radix decode all
        # come from the shared lab code, not from this worker.
        sys.path.insert(0, str(LABS_BOOLEAN))
        from portable_runtime import PortableRuntime
        loaded["engine"] = PortableRuntime(BUNDLE_ONNX)
    return loaded["engine"]

for line in sys.stdin:
    try:
        req = json.loads(line)
        op = req.get("op")
        if op == "decide":
            text = req.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError("text required")
            record = decide_engine().policy_view(req.get("bank")).decide(text)
            # onnxruntime on the host CPU: the lane is ncs1, the placement is not
            emit({"ok": True, "placement": "cpu", "lane": "ncs1", "engine": "onnxruntime",
                  "decision": record})
        elif op == "ping":
            emit({"ok": True, "lane": "ncs1", "engine_ready": "engine" in loaded})
        else:
            emit({"ok": False, "error": "unknown op %r" % (op,)})
    except Exception as exc:
        emit({"ok": False, "error": str(exc)[:200]})
'''

# Bake the absolute boolean-lab path into the NCS1 worker source: the worker
# file is written to the repo root, so the labs import path must not depend
# on the worker's own __file__ depth.
WORKER_SRC_NCS1 = WORKER_SRC_NCS1.replace(
    "@@LABS_BOOLEAN@@", str(REPO / "labs" / "shave_models" / "boolean").replace("\\", "/"))

WORKER_SRC_NCS2 = r'''
import base64, json, sys
from pathlib import Path
import numpy as np
from openvino.runtime import Core
core = Core()
dev = None
loaded = {}
def emit(obj):
    sys.stdout.write("STICK_SVC " + json.dumps(obj) + "\n")
    sys.stdout.flush()
def resolve(suffix):
    for d in core.available_devices:
        if d.endswith(suffix):
            return d
    for cand in ("MYRIAD.1.1", "MYRIAD.1.2", "MYRIAD"):
        try:
            n = str(core.get_property(cand, "FULL_DEVICE_NAME"))
            if ("Myriad X" in n or "ma2480" in n.lower()) if suffix == "ma2480" else ("ma2450" in n.lower()):
                return cand
        except Exception:
            continue
    raise RuntimeError(f"no {suffix} device; {core.available_devices}")
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    try:
        if op == "whisper-encode":
            mel = np.frombuffer(base64.b64decode(req["mel_b64"]), dtype=np.float32).reshape(1, 80, 1500)
            key = "whisper-15s"
            if key not in loaded:
                dev = resolve("ma2480")
                src = Path("D:/models/verify-2026/ir/whisper-tiny-encoder-15s.xml")
                cm = core.compile_model(str(src), dev, {"MYRIAD_NUMBER_OF_SHAVES": 8, "MYRIAD_NUMBER_OF_CMX_SLICES": 8})
                loaded[key] = (cm.create_infer_request(), cm.inputs[0].any_name)
            r, nm = loaded[key]
            out = r.infer({nm: mel})
            hid = np.asarray(list(out.values())[0])
            emit({"ok": True, "placement": "device", "hidden": hid.tolist()})
        elif op == "ping":
            emit({"ok": True, "devices": core.available_devices})
        else:
            emit({"ok": False, "error": f"unknown op {op}"})
    except Exception as exc:
        emit({"ok": False, "error": str(exc)[:300]})
'''


class Worker:
    """A framed-stdio worker owning one stick lane."""

    def __init__(self, name: str, python_exe: Path, src: str, workdir: Path):
        self.name = name
        self._src = src
        self._workdir = workdir
        self._py = python_exe
        self._lock = threading.Lock()
        self._proc = None
        self._start()

    def _start(self):
        src_file = self._workdir / f"stick_svc_{self.name}.py"
        src_file.write_text(self._src, encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(self._py), str(src_file)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, cwd=str(self._workdir), bufsize=1)

    def call(self, req: dict, timeout: float = 60.0) -> dict:
        with self._lock:
            line = json.dumps(req)
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            except Exception:
                self._start()
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            deadline = time.time() + timeout
            while time.time() < deadline:
                out = self._proc.stdout.readline()
                if not out:
                    time.sleep(0.05)
                    continue
                if MARKER in out:
                    payload = out.split(MARKER, 1)[1].strip()
                    if payload:
                        return json.loads(payload)
            return {"ok": False, "error": f"{self.name} worker timeout after {timeout}s"}


class StickService:
    def __init__(self, strict_concurrency: bool):
        self.strict = strict_concurrency
        self._stick_lock = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        self.workers: dict[str, Worker] = {}
        self._started = set()

    def _ensure(self, name: str):
        if name in self._started:
            return
        if name == "ncs1":
            self.workers[name] = Worker("ncs1", NCS1_PY, WORKER_SRC_NCS1, REPO)
        elif name == "ncs2":
            self.workers[name] = Worker("ncs2", NCS2_PY, WORKER_SRC_NCS2, REPO)
        self._started.add(name)

    def worker_call(self, lane: str, req: dict) -> dict:
        if lane not in self._started:
            self._ensure(lane)
        if self.strict:
            if self._stick_lock.locked():
                return {"ok": False, "status": 409,
                        "error": "stick busy (strict-concurrency)"}
        with self._stick_lock:
            return self.workers[lane].call(req)

    def devices(self) -> dict:
        return {"lanes": {"ncs1": str(NCS1_PY), "ncs2": str(NCS2_PY)},
                "workers_started": sorted(self._started),
                "health": {n: self.workers[n].call({"op": "ping"}) if n in self.workers else "lazy"
                           for n in self._started}}


SERVICE: StickService | None = None


def make_handler(svc: StickService):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter logs
            sys.stderr.write("svc " + fmt % args + "\n")

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/devices":
                self._json(200, svc.devices())
            elif self.path == "/health":
                self._json(200, {"ok": True, "uptime_hint": "see /devices"})
            else:
                self._json(404, {"error": "unknown endpoint"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
            except Exception as exc:
                self._json(400, {"ok": False, "error": f"bad json: {exc}"})
                return
            if self.path == "/whisper-encode":
                svc._ensure("ncs2")
                mel_b64 = req.get("mel_b64")
                if not mel_b64:
                    self._json(400, {"ok": False, "error": "mel_b64 required (float32 [1,80,1500] base64)"})
                    return
                # pass the base64 through untouched: the worker owns numpy and
                # reshapes to [1,80,1500] — the daemon stays stdlib-only
                out = svc.worker_call("ncs2", {"op": "whisper-encode", "mel_b64": mel_b64})
                self._json(200 if out.get("ok") else 502, out)
            elif self.path == "/ping-ncs2":
                self._json(200, svc.worker_call("ncs2", {"op": "ping"}))
            elif self.path == "/decide":
                text = req.get("text")
                if not isinstance(text, str) or not text:
                    self._json(400, {"ok": False, "error": "text required"})
                    return
                # the NCS1 lane owns the MagicEightBall radix bundle; the raw
                # text crosses framed stdio untouched so the daemon stays
                # stdlib-only while the worker owns the tokenizer projection
                out = svc.worker_call("ncs1", {"op": "decide", "text": text})
                self._json(200 if out.get("ok") else 502, out)
            elif self.path in ("/gate", "/knn", "/railshot"):
                self._json(501, {"ok": False, "error": f"{self.path} routed in deploy build; whisper-encode and decide are live in this build",
                                 "see": "docs/use-cases/mcp-integration/"})
            else:
                self._json(404, {"error": "unknown endpoint"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--strict-concurrency", action="store_true",
                    help="409 instead of FIFO queue when a stick is busy")
    args = ap.parse_args()
    global SERVICE
    SERVICE = StickService(args.strict_concurrency)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(SERVICE))
    print(f"stick service on http://{args.host}:{args.port} "
          f"(strict-concurrency={args.strict_concurrency})", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
