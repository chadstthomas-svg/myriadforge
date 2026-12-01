import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import wave

import pytest

from myriadforge.unsloth_mcp import (
    JsonLineProcess,
    MyriadBackend,
    Settings,
    _last_json_object,
    create_server,
)


def test_settings_read_lane_and_checkpoint_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("MYRIADFORGE_ROOT", str(tmp_path))
    monkeypatch.setenv("MYRIAD_NCS1_PYTHON", str(tmp_path / "legacy" / "python.exe"))
    monkeypatch.setenv("MYRIAD_NCS1_TOOLCHAIN", str(tmp_path / "legacy-toolchain"))
    monkeypatch.setenv("MYRIAD_NCS1_DEVICE", "MYRIAD.1.2-ma2450")
    monkeypatch.setenv("MYRIAD_NCS2_PYTHON", str(tmp_path / "modern" / "python.exe"))
    monkeypatch.setenv("MYRIAD_EMBEDDINGGEMMA_CHECKPOINT", str(tmp_path / "gemma"))

    settings = Settings.from_env()

    assert settings.root == tmp_path
    assert settings.ncs1_python == tmp_path / "legacy" / "python.exe"
    assert settings.ncs1_toolchain == tmp_path / "legacy-toolchain"
    assert settings.ncs1_device == "MYRIAD.1.2-ma2450"
    assert settings.ncs2_python == tmp_path / "modern" / "python.exe"
    assert settings.embedding_checkpoint == tmp_path / "gemma"


def test_last_json_object_ignores_runtime_banner():
    output = 'OpenVINO startup message\n{"status":"ready","lane":"ncs2"}\n'
    assert _last_json_object(output) == {"status": "ready", "lane": "ncs2"}
    assert _last_json_object("no JSON here") is None


def test_ncs1_target_selection_uses_myriad_2_identity():
    from myriadforge.unsloth_mcp import select_ncs1_target

    probe = {
        "status": "ready",
        "myriad_devices": ["MYRIAD.1.1-ma2480", "MYRIAD.1.2-ma2450"],
        "device_names": {
            "MYRIAD.1.1-ma2480": "Intel Movidius Myriad X VPU",
            "MYRIAD.1.2-ma2450": "Intel Movidius Myriad 2 VPU",
        },
    }
    assert select_ncs1_target(probe) == "MYRIAD.1.2-ma2450"
    with pytest.raises(RuntimeError, match="not an NCS1"):
        select_ncs1_target(probe, "MYRIAD.1.1-ma2480")
    with pytest.raises(RuntimeError, match="Expected one NCS1"):
        select_ncs1_target({
            "status": "ready",
            "myriad_devices": ["MYRIAD"],
            "device_names": {},
        })


def test_jsonl_process_keeps_one_worker_for_multiple_requests(tmp_path):
    child = tmp_path / "worker.py"
    child.write_text(
        "import json, sys\n"
        "print(json.dumps({'status': 'ready'}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    value = json.loads(line)\n"
        "    print(json.dumps({'echo': value}), flush=True)\n",
        encoding="utf-8",
    )
    worker = JsonLineProcess([sys.executable, str(child)], tmp_path, ready=True)
    try:
        assert worker.request({"n": 1}) == {"echo": {"n": 1}}
        assert worker.request({"n": 2}) == {"echo": {"n": 2}}
    finally:
        worker.close()
    assert worker.process.poll() == 0


def test_jsonl_process_filters_runtime_stdout_noise(tmp_path):
    child = tmp_path / "marked-worker.py"
    child.write_text(
        "import json, sys\n"
        "print('OpenVINO startup banner', flush=True)\n"
        "print('DEVICE_MCP ' + json.dumps({'status': 'ready'}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    value = json.loads(line)\n"
        "    print('DEVICE_MCP ' + json.dumps({'echo': value}), flush=True)\n",
        encoding="utf-8",
    )
    worker = JsonLineProcess(
        [sys.executable, str(child)], tmp_path, ready=True, output_prefix="DEVICE_MCP "
    )
    try:
        assert worker.request({"n": 1}) == {"echo": {"n": 1}}
    finally:
        worker.close()


def test_jsonl_process_discards_worker_after_timeout(tmp_path):
    child = tmp_path / "unresponsive-worker.py"
    child.write_text(
        "import sys\n"
        "for line in sys.stdin:\n"
        "    pass\n",
        encoding="utf-8",
    )
    worker = JsonLineProcess([sys.executable, str(child)], tmp_path)
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            worker.request({"n": 1}, timeout=0.1)
        assert worker.process.poll() is not None
        with pytest.raises(RuntimeError, match="not running"):
            worker.request({"n": 2})
    finally:
        worker.close()


def test_voice_command_input_is_checked_before_device_start(tmp_path):
    backend = MyriadBackend(Settings(tmp_path, tmp_path / "ncs1.exe", tmp_path / "ncs2.exe"))
    invalid = tmp_path / "not-a-wave.wav"
    invalid.write_text("not audio", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read WAV"):
        backend.classify_voice_command(str(invalid))

    too_long = tmp_path / "too-long.wav"
    with wave.open(str(too_long), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * 16001)
    with pytest.raises(ValueError, match="up to one second"):
        backend.classify_voice_command(str(too_long))


def test_embedding_request_validation_does_not_load_model(tmp_path):
    backend = MyriadBackend(Settings(tmp_path, tmp_path / "ncs1.exe", tmp_path / "ncs2.exe"))

    with pytest.raises(ValueError, match="1 to 16"):
        backend.embed_texts([])
    with pytest.raises(ValueError, match="dimension"):
        backend.embed_texts(["hello"], dimension=42)
    assert backend._embedding is None


def test_mcp_tools_are_discoverable_and_call_backend_in_process():
    pytest.importorskip("mcp")
    class FakeBackend:
        def devices(self):
            return {"schema": "myriadforge.devices/1", "ready": True}

        def classify_intent(self, text):
            return {"proposal": "weather_query", "text": text}

        def decide_support_policy(self, text):
            return {"answers": {"may_route": True}, "text": text}

        def classify_voice_command(self, wav_path):
            return {"proposal": "stop", "wav_path": wav_path}

        def embed_texts(self, texts, kind, dimension):
            return {"vectors": [[0.0] * dimension for _ in texts], "kind": kind}

    server, _ = create_server(FakeBackend())

    async def exercise():
        from mcp import Client

        async with Client(server) as client:
            listing = await client.list_tools()
            names = {tool.name for tool in listing.tools}
            assert names == {
                "myriad_devices",
                "myriad_classify_intent",
                "myriad_policy_decision",
                "myriad_classify_voice_command",
                "myriad_embed_texts",
            }
            result = await client.call_tool("myriad_classify_intent", {"text": "Will it rain?"})
            payload = result.structured_content
            if payload is None:
                payload = json.loads(result.content[0].text)
            assert payload["proposal"] == "weather_query"
            assert payload["text"] == "Will it rain?"

    asyncio.run(exercise())


def test_streamable_http_endpoint_works_with_mcp_client():
    pytest.importorskip("mcp")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = os.environ.copy()
    environment["MYRIADFORGE_ROOT"] = str(Path(__file__).resolve().parents[1])
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "myriadforge.unsloth_mcp",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if process.poll() is not None:
                detail = process.stderr.read() if process.stderr else ""
                pytest.fail("MCP HTTP server exited during startup: " + detail[-2000:])
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        else:
            pytest.fail("MCP HTTP server did not open its loopback port")

        async def exercise():
            from mcp import Client

            async with Client("http://127.0.0.1:%d/mcp" % port) as client:
                result = await client.call_tool("myriad_devices", {})
                payload = result.structured_content
                if payload is None:
                    payload = json.loads(result.content[0].text)
                assert payload["schema"] == "myriadforge.devices/1"
                assert set(payload["lanes"]) == {"ncs1", "ncs2"}

        asyncio.run(exercise())
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process.stderr:
            process.stderr.close()
