# Unsloth MCP bridge for Intel Neural Compute Sticks

MyriadForge can expose its evaluated NCS1/NCS2 workloads to Unsloth Studio and
other MCP hosts. It runs on the Windows host and launches each stick's legacy
OpenVINO runtime in its own Python environment. The MCP service itself uses
Python 3.11 or newer.

## What runs where

| MCP tool | Device work | Host work and limits |
| --- | --- | --- |
| **myriad_devices** | Probes the NCS1 and NCS2 OpenVINO runtimes for attached sticks | Reports missing runtimes and devices without failing MCP startup |
| **myriad_policy_decision** | NCS1 MagicEightBall support-policy decision model | Runs a fixed policy and returns Boolean answers, a category, and an optional action proposal. It is not a general-purpose LLM, and it executes no action. |
| **myriad_classify_intent** | NCS1 intent classifier | Returns a route proposal; it does not execute an action. The measured held-out score is 2,376/2,967 (80.1%). |
| **myriad_classify_voice_command** | NCS1 eight-class word classifier | Accepts a local mono 16-bit PCM WAV up to one second. It classifies isolated words such as stop and yes; it is not Whisper or general transcription. |
| **myriad_embed_texts** | NCS2 EmbeddingGemma 2 output projection | Tokenization, transformer text blocks, pooling, and normalization stay on the host. The full embedder does not fit on the NCS2. |

The NCS1 worker keeps its graph loaded between calls. Switching between NCS1
models closes that worker and loads the requested model. The embedding
encoder and NCS2 projection worker stay resident for the MCP process lifetime.

## Install the runtimes

Set up the legacy environments using the repository scripts. The NCS1 runtime
is OpenVINO 2020.3.2 with Python 3.7; the NCS2 runtime is OpenVINO 2022.3.1
with Python 3.10.

~~~powershell
powershell -ExecutionPolicy Bypass -File tools/ncs1/setup_env.ps1
powershell -ExecutionPolicy Bypass -File tools/ncs2/setup_env.ps1
~~~

Install and bind the WinUSB driver for each stick as described in the
[NCS1 roadmap](NCS1_ROADMAP.md) and [NCS2 roadmap](NCS2_ROADMAP.md). Keep the
runtime environments separate from the MCP host environment.

The MagicEightBall policy tool also uses SentencePiece in the NCS1 venv:

~~~powershell
tools/ncs1/.venv/Scripts/python.exe -m pip install sentencepiece==0.1.99
~~~

Install the bridge into the main project environment:

~~~powershell
uv sync --extra unsloth
~~~

For the embedding tool, install PyTorch and Transformers in the MCP host
environment and download the pinned EmbeddingGemma 2 checkpoint:

~~~powershell
uv pip install torch "transformers>=5.24,<6" "sentencepiece>=0.2.1"
uv run --no-sync hf download google/embeddinggemma-2 config.json tokenizer_config.json tokenizer.json tokenizer.model model.safetensors --revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir models/embeddinggemma2
$env:MYRIAD_EMBEDDINGGEMMA_CHECKPOINT = (Resolve-Path models/embeddinggemma2).Path
~~~

The default runtime executable paths are
**tools/ncs1/.venv/Scripts/python.exe** and
**tools/ncs2/.venv/Scripts/python.exe**. Override them with
**MYRIAD_NCS1_PYTHON** and **MYRIAD_NCS2_PYTHON** if your environments live
elsewhere. When the NCS1 runtime files are outside the checkout, also set
**MYRIAD_NCS1_TOOLCHAIN** to that tools/ncs1 directory. If multiple sticks
are attached and automatic identity is unavailable, set **MYRIAD_NCS1_DEVICE**
to the visible MA2450 target ID.
Use **MYRIADFORGE_ROOT** to point to the checkout when running from an installed
wheel. The bridge uses the runtime scripts and model bundles in that checkout.

## Connect Unsloth Studio

Start the bridge in a terminal on the same Windows machine as Unsloth:

~~~powershell
uv run --no-sync myriadforge-unsloth-mcp --transport streamable-http --host 127.0.0.1 --port 8765
~~~

In Unsloth Studio, choose **MCP → Add custom MCP** and use:

~~~text
http://127.0.0.1:8765/mcp
~~~

The HTTP listener is restricted to loopback because it has no authentication.
Keep the process running while Unsloth uses its tools. The same server can use
stdio for other local MCP hosts:

~~~powershell
uv run --no-sync myriadforge-unsloth-mcp
~~~

## Energy and model scope

The existing physical evaluations establish device correctness and latency,
not energy savings: the project has no watt-meter comparison. The NCS2
EmbeddingGemma output-head offload was measured at about 957 ms for a 15-text
fixture versus 992 ms for its CPU reference, with identical top-ranked results.
Treat that as a validated offload path, not a demonstrated power reduction.

The voice model is a keyword classifier, not speech-to-text. Whisper can remain
the host transcription model while an application routes known, isolated
commands to the NCS1 classifier. Full Whisper, general-purpose VLM inference,
and the EmbeddingGemma transformer backbone are not currently executed on
either stick.
