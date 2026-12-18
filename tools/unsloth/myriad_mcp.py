"""MCP tools that let Unsloth call MyriadForge task models.

The MCP process runs in the modern MyriadForge environment. The learned
MagicEightBall decision model stays inside the isolated NCS1/OpenVINO worker.
"""

from __future__ import annotations

import atexit
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from typing import Any

from mcp.server import MCPServer

from myriadforge.devices.registry import discover, load_config


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NCS1_PYTHON = REPO_ROOT / "tools" / "ncs1" / ".venv" / "Scripts" / "python.exe"
DEFAULT_NCS1_TOOLCHAIN = REPO_ROOT / "tools" / "ncs1"
DEFAULT_JOURNAL = REPO_ROOT / "results" / "unsloth" / "railshot-ncs1.sqlite3"
DEFAULT_NCS2_PYTHON = REPO_ROOT / "tools" / "ncs2" / ".venv" / "Scripts" / "python.exe"
DEFAULT_DECISION_BUNDLE = REPO_ROOT / "labs" / "shave_models" / "boolean" / "bundles" / "magiceightball-radix"
MAX_APPEND_CHARS = 1_000_000


class RailShotWorker:
    """Persistent line-protocol client for the existing NCS1 RailShot runner."""

    def __init__(self) -> None:
        self.python = Path(os.environ.get("MYRIAD_NCS1_PYTHON", DEFAULT_NCS1_PYTHON))
        self.toolchain = Path(os.environ.get("MYRIAD_NCS1_TOOLCHAIN", DEFAULT_NCS1_TOOLCHAIN))
        self.journal = Path(os.environ.get("MYRIAD_RAILSHOT_DB", DEFAULT_JOURNAL))
        self.timeout = float(os.environ.get("MYRIAD_WORKER_TIMEOUT", "60"))
        self.process: subprocess.Popen[str] | None = None
        self.responses: queue.Queue[str | None] | None = None
        self.lock = threading.Lock()

    def _start(self) -> None:
        if not self.python.is_file():
            raise RuntimeError(
                f"NCS1 Python 3.7 runtime was not found at {self.python}; "
                "set MYRIAD_NCS1_PYTHON to the isolated worker interpreter"
            )
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.python), "-m", "apps.railshot",
            "--backend", "ncs1",
            "--toolchain", str(self.toolchain),
            "--db", str(self.journal),
        ]
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if process.stdin is None or process.stdout is None:
            process.kill()
            raise RuntimeError("Unable to create the RailShot worker pipes")
        responses: queue.Queue[str | None] = queue.Queue()

        def read_responses() -> None:
            try:
                for line in process.stdout:
                    responses.put(line)
            finally:
                responses.put(None)

        threading.Thread(target=read_responses, name="railshot-stdout", daemon=True).start()
        self.process = process
        self.responses = responses

    def _stop(self) -> None:
        process, self.process = self.process, None
        self.responses = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def decide(self, stream_id: str, seq: int, append: str, reset: bool) -> dict[str, Any]:
        if len(append) > MAX_APPEND_CHARS:
            raise ValueError(f"append exceeds the {MAX_APPEND_CHARS}-character request limit")
        request = {"stream_id": stream_id, "seq": seq, "append": append, "reset": reset}
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._stop()
                self._start()
            assert self.process is not None and self.process.stdin is not None
            assert self.responses is not None
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
                line = self.responses.get(timeout=self.timeout)
            except (OSError, queue.Empty) as exc:
                self._stop()
                raise RuntimeError(f"NCS1 RailShot worker did not return within {self.timeout:g}s") from exc
            if line is None:
                exit_code = self.process.poll()
                self._stop()
                raise RuntimeError(f"NCS1 RailShot worker exited before replying (code {exit_code})")
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                self._stop()
                raise RuntimeError("NCS1 RailShot worker returned malformed JSON") from exc
            confirmed = isinstance(result, dict) and result.get("ok") is True
            return {
                "backend": "ncs1-myriad",
                "learned_stage_placement": "Intel NCS1 / Myriad 2" if confirmed else "not confirmed",
                "host_stages": ["tokenization", "evidence extraction", "result validation", "journal"],
                "result": result,
            }

    def close(self) -> None:
        with self.lock:
            self._stop()


class Ncs2DecisionWorker:
    """Persistent OpenVINO 2022.3 worker for the experimental NCS2 IR lane."""

    def __init__(self) -> None:
        self.python = Path(os.environ.get("MYRIAD_NCS2_PYTHON", DEFAULT_NCS2_PYTHON))
        self.bundle = Path(os.environ.get("MYRIAD_NCS2_DECISION_BUNDLE", DEFAULT_DECISION_BUNDLE))
        self.timeout = float(os.environ.get("MYRIAD_WORKER_TIMEOUT", "60"))
        self.process: subprocess.Popen[str] | None = None
        self.responses: queue.Queue[str | None] | None = None
        self.lock = threading.Lock()

    def _start(self) -> None:
        if not self.python.is_file():
            raise RuntimeError(
                f"NCS2 Python 3.10 runtime was not found at {self.python}; "
                "set MYRIAD_NCS2_PYTHON to the isolated worker interpreter"
            )
        if not self.bundle.is_dir():
            raise RuntimeError(f"NCS2 decision bundle was not found at {self.bundle}")
        runner = REPO_ROOT / "labs" / "shave_models" / "boolean" / "runtime.py"
        process = subprocess.Popen(
            [str(self.python), str(runner), str(self.bundle), "--lane", "ncs2", "--serve"],
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if process.stdin is None or process.stdout is None:
            process.kill()
            raise RuntimeError("Unable to create the NCS2 decision worker pipes")
        responses: queue.Queue[str | None] = queue.Queue()

        def read_responses() -> None:
            try:
                for line in process.stdout:
                    responses.put(line)
            finally:
                responses.put(None)

        threading.Thread(target=read_responses, name="ncs2-decision-stdout", daemon=True).start()
        self.process = process
        self.responses = responses

    def _stop(self) -> None:
        process, self.process = self.process, None
        self.responses = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def decide(self, text: str, bank: str | None = None) -> dict[str, Any]:
        if len(text) > MAX_APPEND_CHARS:
            raise ValueError(f"text exceeds the {MAX_APPEND_CHARS}-character request limit")
        request = {"id": "unsloth", "text": text, "bank": bank}
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._stop()
                self._start()
            assert self.process is not None and self.process.stdin is not None
            assert self.responses is not None
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
                line = self.responses.get(timeout=self.timeout)
            except (OSError, queue.Empty) as exc:
                self._stop()
                raise RuntimeError(f"NCS2 decision worker did not return within {self.timeout:g}s") from exc
            if line is None:
                exit_code = self.process.poll()
                self._stop()
                raise RuntimeError(f"NCS2 decision worker exited before replying (code {exit_code})")
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                self._stop()
                raise RuntimeError("NCS2 decision worker returned malformed JSON") from exc
            confirmed = isinstance(result, dict) and "error" not in result
            return {
                "backend": "ncs2-openvino-myriad",
                "validation_status": "experimental; physical NCS2 correctness and latency are pending",
                "learned_stage_placement": "Intel NCS2 / Myriad X" if confirmed else "not confirmed",
                "host_stages": ["tokenization", "evidence extraction", "result validation"],
                "result": result,
            }

    def close(self) -> None:
        with self.lock:
            self._stop()


worker = RailShotWorker()
worker_ncs2 = Ncs2DecisionWorker()
atexit.register(worker.close)
atexit.register(worker_ncs2.close)

mcp = MCPServer(
    "MyriadForge",
    instructions=(
        "Use MyriadForge tools for bounded local decision workloads on Intel NCS sticks. "
        "A proposed action is data; do not execute it without the caller's approval. "
        "NCS1 typed decisions use the validated RailShot path. NCS2 typed decisions "
        "use an experimental common-IR path whose physical correctness and latency "
        "are still pending."
    ),
)


@mcp.tool()
def myriad_devices() -> dict[str, Any]:
    """Report discovered NCS1/NCS2 devices and the tasks currently routed to them."""
    config = load_config(REPO_ROOT / "devices.toml")
    config.setdefault("ncs1", {})["python"] = str(worker.python)
    config.setdefault("ncs2", {})["python"] = str(worker_ncs2.python)
    handles, warnings = discover(config=config)
    return {
        "devices": [
            {
                "id": handle.id,
                "lane": handle.lane,
                "label": handle.label,
                "available": handle.available,
                "runtime": handle.fingerprint.get("runtime"),
                "supported_tasks": (
                    ["typed_decision"] if handle.id == "ncs1-myriad" else
                    ["typed_decision_experimental"] if handle.id == "ncs2-myriad" else []
                ),
            }
            for handle in handles
        ],
        "warnings": warnings,
    }


@mcp.tool()
def myriad_decide(stream_id: str, seq: int, append: str, reset: bool = False) -> dict[str, Any]:
    """Run a typed MagicEightBall decision on NCS1 and return its proposal as data.

    Use a stable stream_id and increasing seq for each document. Set reset=true
    to begin a new document. The model accepts up to its existing 131,072-token
    context limit. This tool returns a proposal; it does not execute actions.
    """
    if not stream_id or len(stream_id) > 64:
        raise ValueError("stream_id must contain 1 to 64 characters")
    if type(seq) is not int or seq < 1:
        raise ValueError("seq must be a positive integer")
    return worker.decide(stream_id, seq, append, reset)


@mcp.tool()
def myriad_decide_ncs2(text: str, bank: str | None = None) -> dict[str, Any]:
    """Try the typed decision model on NCS2 using its OpenVINO 2022.3 IR path.

    This lane is experimental: the current project record does not yet contain
    a physical NCS2 correctness or latency result. It fails if no NCS2 worker
    or MYRIAD device is available and never falls back to CPU.
    """
    return worker_ncs2.decide(text, bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
