"""MCP bridge from Unsloth and other local hosts to MyriadForge's NCS lanes."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from threading import Lock, Thread
from time import perf_counter
from typing import Literal
import wave

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    root: Path
    ncs1_python: Path
    ncs2_python: Path
    embedding_checkpoint: Path | None = None
    ncs1_toolchain: Path | None = None
    ncs1_device: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.environ.get("MYRIADFORGE_ROOT", ROOT)).expanduser().resolve()
        return cls(
            root=root,
            ncs1_python=Path(os.environ.get(
                "MYRIAD_NCS1_PYTHON", root / "tools/ncs1/.venv/Scripts/python.exe"
            )).expanduser().resolve(),
            ncs2_python=Path(os.environ.get(
                "MYRIAD_NCS2_PYTHON", root / "tools/ncs2/.venv/Scripts/python.exe"
            )).expanduser().resolve(),
            embedding_checkpoint=(
                Path(os.environ["MYRIAD_EMBEDDINGGEMMA_CHECKPOINT"]).expanduser().resolve()
                if os.environ.get("MYRIAD_EMBEDDINGGEMMA_CHECKPOINT") else None
            ),
            ncs1_toolchain=Path(os.environ.get(
                "MYRIAD_NCS1_TOOLCHAIN", root / "tools/ncs1"
            )).expanduser().resolve(),
            ncs1_device=os.environ.get("MYRIAD_NCS1_DEVICE") or None,
        )


class WorkerProtocolError(RuntimeError):
    """The worker can no longer be trusted to answer the pending request."""


class JsonLineProcess:
    """A serialized JSONL client for a resident legacy-runtime worker."""

    def __init__(self, command: list[str], cwd: Path, *, ready: bool = False,
                 startup_timeout: float = 120, output_prefix: str | None = None):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        self.process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.responses: queue.Queue[str | None] = queue.Queue()
        self.output_prefix = output_prefix
        self.errors: deque[str] = deque(maxlen=40)
        self.error_lock = Lock()
        self.request_lock = Lock()
        self.stdout_thread = Thread(target=self._read_stdout, daemon=True)
        self.stderr_thread = Thread(target=self._read_stderr, daemon=True)
        self.stdout_thread.start()
        self.stderr_thread.start()
        if ready:
            try:
                response = self._receive(startup_timeout)
                if response.get("status") != "ready":
                    raise RuntimeError("Device worker failed startup: " + str(response))
            except BaseException:
                self.close()
                raise

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            line = line.rstrip("\r\n")
            if self.output_prefix is not None:
                if not line.startswith(self.output_prefix):
                    continue
                line = line[len(self.output_prefix):]
            self.responses.put(line)
        self.responses.put(None)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            with self.error_lock:
                self.errors.append(line.rstrip())

    def _receive(self, timeout: float) -> dict:
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty as error:
            raise WorkerProtocolError("Device worker timed out: " + self._stderr_tail()) from error
        if line is None:
            raise WorkerProtocolError("Device worker exited: " + self._stderr_tail())
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise WorkerProtocolError("Device worker returned invalid JSON: " + line[:300]) from error
        if not isinstance(value, dict):
            raise WorkerProtocolError("Device worker returned a non-object response")
        if "error" in value:
            raise RuntimeError(str(value["error"]))
        return value

    def _stderr_tail(self) -> str:
        with self.error_lock:
            return "\n".join(self.errors)[-2400:]

    def request(self, payload: dict, timeout: float = 45) -> dict:
        with self.request_lock:
            if self.process.poll() is not None:
                raise RuntimeError("Device worker is not running: " + self._stderr_tail())
            assert self.process.stdin is not None
            try:
                self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                self.close()
                raise WorkerProtocolError("Could not send request to device worker: " + self._stderr_tail()) from error
            try:
                return self._receive(timeout)
            except WorkerProtocolError:
                self.close()
                raise

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                self.process.wait(timeout=4)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=4)
        self.stdout_thread.join(timeout=1)
        self.stderr_thread.join(timeout=1)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()


class EmbeddingService:
    """Keep the host text encoder and NCS2 projection worker resident."""

    def __init__(self, settings: Settings):
        if settings.embedding_checkpoint is None:
            raise RuntimeError(
                "Set MYRIAD_EMBEDDINGGEMMA_CHECKPOINT to a local EmbeddingGemma 2 snapshot"
            )
        if not settings.embedding_checkpoint.is_dir():
            raise RuntimeError("EmbeddingGemma checkpoint directory does not exist")
        if not settings.ncs2_python.is_file():
            raise RuntimeError("NCS2 Python runtime not found: " + str(settings.ncs2_python))
        if str(settings.root) not in sys.path:
            sys.path.append(str(settings.root))
        try:
            from apps.embeddinggemma2.__main__ import Encoder, Myriad, normalize, prompt

            self.encoder = Encoder(settings.embedding_checkpoint, threads=2)
        except ImportError as error:
            raise RuntimeError(
                "EmbeddingGemma needs the MyriadForge checkout, NumPy, PyTorch, and "
                "Transformers in the MCP host Python"
            ) from error
        weights = self.encoder.weights("head")
        self.worker = Myriad(settings.ncs2_python, weights, block=16, shaves=16)
        self._prompt = prompt
        self._normalize = normalize

    def encode(self, texts: list[str], kind: str, dimension: int) -> dict:
        prompts = [self._prompt({"kind": kind, "text": text}) for text in texts]
        start = perf_counter()
        values = self.encoder.encode(
            prompts, max_tokens=128, batch=min(8, len(prompts)), worker=self.worker
        )
        self.worker.requests.clear()
        vectors = self._normalize(values, dimension)
        return {
            "schema": "myriadforge.embedding/1",
            "model": "google/embeddinggemma-2",
            "dimension": dimension,
            "kind": kind,
            "vectors": vectors.tolist(),
            "placement": {
                "text_backbone": "host CPU",
                "output_projection": "NCS2 Myriad X",
                "full_model_on_device": False,
            },
            "ncs2": self.worker.identity,
            "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        }

    def close(self) -> None:
        self.worker.close()


class MyriadBackend:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self._lock = Lock()
        self._ncs1_model: str | None = None
        self._ncs1_worker: JsonLineProcess | None = None
        self._embedding: EmbeddingService | None = None

    def _probe_lane(self, lane: str, python: Path, toolchain: Path) -> dict:
        if not python.is_file():
            return {
                "lane": lane,
                "status": "toolchain_missing",
                "python": str(python),
            }
        command = [
            str(python),
            str(self.settings.root / "tools/unsloth/runtime_probe.py"),
            lane,
            str(toolchain),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=str(self.settings.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=25,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"lane": lane, "status": "runtime_timeout", "python": str(python)}
        except OSError as error:
            return {"lane": lane, "status": "runtime_error", "error": str(error)}
        response = _last_json_object(result.stdout)
        if response is None:
            detail = (result.stderr or result.stdout).strip()[-1800:]
            return {
                "lane": lane,
                "status": "runtime_error",
                "python": str(python),
                "error": detail or "Runtime probe did not return JSON",
            }
        response["python"] = str(python)
        return response

    def devices(self) -> dict:
        ncs1_toolchain = self.settings.ncs1_toolchain or self.settings.root / "tools/ncs1"
        ncs1 = self._probe_lane("ncs1", self.settings.ncs1_python, ncs1_toolchain)
        try:
            ncs1["selected_ncs1_device"] = select_ncs1_target(
                ncs1, self.settings.ncs1_device
            )
        except RuntimeError as error:
            ncs1["ncs1_target_error"] = str(error)
        ncs2 = self._probe_lane(
            "ncs2", self.settings.ncs2_python, self.settings.root / "tools/ncs2"
        )
        return {
            "schema": "myriadforge.devices/1",
            "lanes": {"ncs1": ncs1, "ncs2": ncs2},
            "tasks": {
                "ncs1": [
                    "MagicEightBall support-policy decisions",
                    "SLURP intent classification",
                    "8-class spoken command classification",
                ],
                "ncs2": ["EmbeddingGemma 2 output projection offload"],
            },
            "embedding_checkpoint_configured": bool(
                self.settings.embedding_checkpoint and self.settings.embedding_checkpoint.is_dir()
            ),
            "limitations": [
                "The NCS1 speech model classifies eight isolated words; it does not transcribe speech.",
                "NCS2 embeddings keep tokenization and the transformer text backbone on the host.",
            ],
        }

    def _ncs1_target(self) -> str:
        toolchain = self.settings.ncs1_toolchain or self.settings.root / "tools/ncs1"
        probe = self._probe_lane("ncs1", self.settings.ncs1_python, toolchain)
        return select_ncs1_target(probe, self.settings.ncs1_device)

    def _get_ncs1_worker(self, model: str) -> JsonLineProcess:
        if (self._ncs1_worker is not None and self._ncs1_model == model
                and self._ncs1_worker.process.poll() is None):
            return self._ncs1_worker
        if self._ncs1_worker is not None:
            self._ncs1_worker.close()
            self._ncs1_worker = None
            self._ncs1_model = None
        if not self.settings.ncs1_python.is_file():
            raise RuntimeError("NCS1 Python runtime not found: " + str(self.settings.ncs1_python))
        target = self._ncs1_target()
        if model == "policy":
            command = [
                str(self.settings.ncs1_python),
                str(self.settings.root / "labs/shave_models/boolean/runtime.py"),
                str(self.settings.root / "labs/shave_models/boolean/bundles/"
                    "magiceightball-ncs1-compact.m8b"),
                "--toolchain",
                str(self.settings.ncs1_toolchain or self.settings.root / "tools/ncs1"),
                "--serve",
                "--release-stick",
                "ncs1",
                "--target",
                target,
            ]
            worker = JsonLineProcess(command, self.settings.root)
        else:
            bundle = self.settings.root / "labs/shave_models/bundles" / model
            command = [
                str(self.settings.ncs1_python),
                str(self.settings.root / "labs/shave_models/device.py"),
                str(bundle),
                "--toolchain",
                str(self.settings.ncs1_toolchain or self.settings.root / "tools/ncs1"),
                "--serve",
                "--target",
                target,
            ]
            worker = JsonLineProcess(
                command, self.settings.root, ready=True, output_prefix="MYRIAD_MCP "
            )
        self._ncs1_worker = worker
        self._ncs1_model = model
        return worker

    def classify_intent(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise ValueError("text must contain 1 to 4096 characters")
        with self._lock:
            result = self._get_ncs1_worker("intent").request({"text": text})
        result["placement"] = "NCS1 Myriad 2"
        result["interpretation"] = "Intent proposal only; no action was executed."
        return result

    def decide_support_policy(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > 131072:
            raise ValueError("text must contain 1 to 131072 characters")
        with self._lock:
            result = self._get_ncs1_worker("policy").request(
                {"text": text}, timeout=120
            )
        result["placement"] = "NCS1 Myriad 2"
        result["interpretation"] = (
            "Specialized MagicEightBall support policy; not a general-purpose LLM. "
            "Any proposed action is returned as data and was not executed."
        )
        return result

    def classify_voice_command(self, wav_path: str) -> dict:
        if not isinstance(wav_path, str) or not wav_path.strip():
            raise ValueError("wav_path must be a local WAV file path")
        path = Path(wav_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("wav_path must name an existing .wav file")
        try:
            with wave.open(str(path), "rb") as stream:
                if stream.getsampwidth() != 2 or stream.getnchannels() != 1:
                    raise ValueError("Expected 16-bit PCM mono WAV")
                if stream.getframerate() <= 0 or stream.getnframes() <= 0:
                    raise ValueError("WAV must contain audio samples")
                if stream.getnframes() > stream.getframerate():
                    raise ValueError("The NCS1 command model accepts clips up to one second")
        except wave.Error as error:
            raise ValueError("Could not read WAV file: " + str(error)) from error
        with self._lock:
            result = self._get_ncs1_worker("voice").request({"wav": str(path)})
        result["placement"] = "NCS1 Myriad 2"
        result["interpretation"] = (
            "Eight-word command classification only; this is not Whisper transcription."
        )
        return result

    def embed_texts(
        self,
        texts: list[str],
        kind: str = "document",
        dimension: int = 256,
    ) -> dict:
        if not isinstance(texts, list) or not 1 <= len(texts) <= 16:
            raise ValueError("texts must contain 1 to 16 strings")
        if any(not isinstance(text, str) or not text.strip() or len(text) > 4096 for text in texts):
            raise ValueError("Each text must contain 1 to 4096 characters")
        if kind not in ("query", "document"):
            raise ValueError("kind must be query or document")
        if dimension not in (128, 256, 512, 768):
            raise ValueError("dimension must be 128, 256, 512, or 768")
        with self._lock:
            if self._embedding is None:
                self._embedding = EmbeddingService(self.settings)
            try:
                return self._embedding.encode(texts, kind, dimension)
            except (OSError, RuntimeError):
                self._embedding.close()
                self._embedding = None
                raise

    def close(self) -> None:
        with self._lock:
            if self._ncs1_worker is not None:
                self._ncs1_worker.close()
                self._ncs1_worker = None
            if self._embedding is not None:
                self._embedding.close()
                self._embedding = None


def _last_json_object(output: str) -> dict | None:
    for line in reversed(output.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def select_ncs1_target(probe: dict, preferred: str | None = None) -> str:
    devices = probe.get("myriad_devices", [])
    names = probe.get("device_names", {})
    if probe.get("status") != "ready" or not isinstance(devices, list):
        raise RuntimeError(
            "NCS1 runtime/device is unavailable: " + str(probe.get("status", "unknown"))
        )

    def is_myriad2(device: str) -> bool:
        description = str(names.get(device) or "").lower()
        return "myriad 2" in description or "ma2450" in device.lower()

    if preferred is not None:
        if preferred not in devices:
            raise RuntimeError("Requested NCS1 device is not visible: " + preferred)
        if not is_myriad2(preferred):
            raise RuntimeError("Requested target is not an NCS1 / Myriad 2: " + preferred)
        return preferred
    matches = [device for device in devices if is_myriad2(device)]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(
        "Expected one NCS1 / Myriad 2 (MA2450), found %s. Set MYRIAD_NCS1_DEVICE "
        "to a visible MA2450 target." % matches
    )


def create_server(backend: MyriadBackend | None = None):
    """Create the MCP server; imports the optional SDK only when requested."""
    try:
        from mcp.server import MCPServer
    except ImportError as error:
        raise RuntimeError(
            "Install the optional Unsloth bridge dependency with: uv sync --extra unsloth"
        ) from error

    device_backend = backend or MyriadBackend()
    server = MCPServer(
        "MyriadForge",
        instructions=(
            "These tools send selected inference tasks to Intel NCS1/NCS2 devices. "
            "Use myriad_devices first. Intent and voice results are proposals only. "
            "The voice classifier is not speech transcription. EmbeddingGemma's text "
            "backbone runs on the host; only its output projection runs on NCS2."
        ),
    )

    @server.tool()
    def myriad_devices() -> dict:
        """Report NCS1/NCS2 runtime, device, model, and supported-task availability."""
        return device_backend.devices()

    @server.tool()
    def myriad_classify_intent(text: str) -> dict:
        """Classify a short utterance with the evaluated NCS1 SLURP intent model."""
        return device_backend.classify_intent(text)

    @server.tool()
    def myriad_policy_decision(text: str) -> dict:
        """Evaluate a support-policy decision with the physically replayed NCS1 model."""
        return device_backend.decide_support_policy(text)

    @server.tool()
    def myriad_classify_voice_command(wav_path: str) -> dict:
        """Classify one isolated command word from a local 16-bit mono WAV on NCS1."""
        return device_backend.classify_voice_command(wav_path)

    @server.tool()
    def myriad_embed_texts(
        texts: list[str],
        kind: Literal["query", "document"] = "document",
        dimension: Literal[128, 256, 512, 768] = 256,
    ) -> dict:
        """Create normalized EmbeddingGemma 2 vectors with the output head offloaded to NCS2."""
        return device_backend.embed_texts(texts, kind, dimension)

    return server, device_backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="Use stdio for local MCP hosts or Streamable HTTP for Unsloth Studio",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (loopback only)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.transport == "streamable-http" and args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("The unauthenticated HTTP server may only bind to loopback")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    server, backend = create_server()
    try:
        if args.transport == "stdio":
            server.run(transport="stdio")
        else:
            server.run(transport="streamable-http", host=args.host, port=args.port)
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
