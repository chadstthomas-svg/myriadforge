# Unsloth + Myriad MCP bridge

This first adapter lets Unsloth chat call MyriadForge through MCP. It exposes
device discovery and typed-decision models. The verified NCS1 graph runs
through the existing RailShot worker. An experimental NCS2 graph uses the
common ONNX-to-IR path with OpenVINO 2022.3; its physical correctness and
latency have not been qualified yet. Both legacy runtimes stay in separate
worker processes.

This is an Unsloth-facing tool integration. It does not yet add Myriad models
to Unsloth's NPU model picker, and it does not expose Whisper or embedding
models until those task runners are registered and qualified.

## Prerequisites

- Python 3.11+ and `uv` for the MCP control process.
- The MyriadForge NCS1 OpenVINO 2020.3.2 environment and NCS1 artifact from the
  existing RailShot setup.
- The MyriadForge NCS2 OpenVINO 2022.3.1 environment and SentencePiece for the
  experimental NCS2 tool.
- A connected physical stick for the corresponding tool. Both lanes are strict
  device execution and return an error if the worker cannot initialize; neither
  silently switches to CPU.
- Current stable MCP Python SDK (`mcp` 2.x).

## Connect from Unsloth

Install the optional MCP dependency in the modern MyriadForge environment, then
start the server from the repository root:

```powershell
uv sync --extra unsloth
$env:MYRIAD_NCS1_PYTHON = 'D:\MyriadForge\tools\ncs1\.venv\Scripts\python.exe'
$env:MYRIAD_NCS1_TOOLCHAIN = 'D:\MyriadForge\tools\ncs1'
uv run python tools\unsloth\myriad_mcp.py
```

For a local stdio connection, add a custom MCP server in Unsloth with the
command `uv` and arguments:

```text
run, --project, D:\MyriadForge, python, tools\unsloth\myriad_mcp.py
```

Set `MYRIAD_NCS1_PYTHON` and `MYRIAD_NCS1_TOOLCHAIN` in that server's
environment. If Unsloth is running with Remote Access or LAN access enabled,
use the local Streamable HTTP transport instead of launching a local command:

```powershell
uv run --extra unsloth python tools\unsloth\myriad_mcp.py `
  --transport streamable-http --host 127.0.0.1 --port 8765
```

Add `http://127.0.0.1:8765/mcp` as the MCP server URL in Unsloth. Keep the
server bound to loopback.

The server registers three tools:

- `myriad_devices` reports detected NCS1/NCS2 lanes and the tasks currently
  registered for each. NCS2 typed decisions are marked experimental.
- `myriad_decide` accepts ordered text fragments and returns the existing
  NCS1 typed decision result. Use a stable `stream_id`, increment `seq`, and
  set `reset=true` to begin a new document. The returned action is a proposal
  only.
- `myriad_decide_ncs2` submits a complete text document to the experimental
  NCS2 decision graph. The worker keeps the model loaded between requests. The
  result is explicitly marked experimental until physical NCS2 replay passes.

Environment overrides:

| Variable | Default | Purpose |
|---|---|---|
| `MYRIAD_NCS1_PYTHON` | `tools/ncs1/.venv/Scripts/python.exe` | Isolated legacy worker interpreter |
| `MYRIAD_NCS1_TOOLCHAIN` | `tools/ncs1` | OpenVINO 2020.3.2 toolchain root |
| `MYRIAD_RAILSHOT_DB` | `results/unsloth/railshot-ncs1.sqlite3` | Durable stream journal |
| `MYRIAD_NCS2_PYTHON` | `tools/ncs2/.venv/Scripts/python.exe` | Isolated NCS2 worker interpreter |
| `MYRIAD_NCS2_DECISION_BUNDLE` | `labs/shave_models/boolean/bundles/magiceightball-radix` | Common ONNX/IR decision bundle |
| `MYRIAD_WORKER_TIMEOUT` | `60` | Per-decision worker response timeout in seconds |

## Current boundary

The NCS1 typed-decision artifact is the qualified starting model. The NCS2
tool can compile and attempt the common IR graph on the physical device, but
the project still needs a physical correctness/latency replay before calling
that path validated. Whisper, general embeddings, and VLM tasks are future
adapters. Each must declare preprocessing, learned-stage placement, quality
thresholds, and device/host fallback before it is exposed.
