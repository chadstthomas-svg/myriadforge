# Unsloth + Myriad task shim

## Goal

Let Unsloth users hand small, repeatable inference jobs to Intel Neural Compute
Stick 1 (Myriad 2) and Stick 2 (Myriad X), while the host continues to handle
the parts that do not fit or do not run well on those devices. Target jobs are
speech transcription or detection, typed decisions, embeddings and retrieval,
and vision preprocessing. Measure energy per correct result alongside quality
and latency.

The first implementation target is the existing MyriadForge runtime at
`D:/MyriadForge`. Its modern controller already isolates the NCS1's OpenVINO
2020.3.2 / Python 3.7 runtime and the NCS2's OpenVINO 2022.3.1 / Python 3.10
runtime. Unsloth's environment must not import either legacy runtime directly.

## Prototype status

The initial Unsloth-facing bridge now lives in
`D:/MyriadForge/tools/unsloth/`. It uses the current MCP Python SDK and exposes
`myriad_devices`, `myriad_decide`, and `myriad_decide_ncs2`. NCS1 reuses the
existing persistent RailShot process. NCS2 uses the common ONNX/IR path through
OpenVINO 2022.3 and is marked experimental because physical correctness and
latency are still pending. The MCP dependency is an optional `unsloth` extra.
Whisper transcription and embeddings are not registered yet.

## What Unsloth's AMD NPU path provides

Unsloth Desktop currently delegates NPU inference to Lemonade and FastFlowLM.
Its NPU model path recognizes Q4NX model packages and lets FastFlowLM execute
them. The app also connects compatible clients through its OpenAI-compatible
API. This is a good integration pattern, but FastFlowLM's AMD XDNA runtime and
Q4NX format are not a portable interface that can be pointed at a Myriad stick.
The Myriad path needs its own backend and artifact manifest.

## Integration shape

Keep the legacy OpenVINO processes as workers and add a small, modern Myriad
service around them:

```text
Unsloth chat / agents
        │
        ├── MCP tools: transcribe, embed, decide, inspect image
        │                 (first integration; exposed inside Unsloth)
        │
        └── task API: /v1/audio/transcriptions, /v1/embeddings,
                      /v1/systemone, /v1/models
                          │
                  MyriadForge controller
              routing, queues, manifest, fallback
                 ┌────────┴─────────┐
        NCS1 worker                 NCS2 worker
    OpenVINO 2020.3.2             OpenVINO 2022.3.1
       Python 3.7                    Python 3.10
```

The first release should be an MCP server configured in Unsloth. The prototype
exposes `myriad_decide`; later adapters can add `myriad_transcribe`,
`myriad_embed`, and `myriad_inspect_image` once those runners exist and pass
their task gates. MCP makes these jobs callable from an Unsloth workflow
without making the large model, its tokenizer, or the Unsloth Python process
depend on legacy OpenVINO.

The task API can follow as a second surface for clients that call speech,
embedding, or structured-decision endpoints directly. A local API-compatible
sidecar by itself is **not** the same as an NCS model appearing in Unsloth's
model picker. For that, the eventual upstream change is a dedicated Myriad
backend/provider in Unsloth Studio: discover the Myriad service, show task
models by capability, and route each request to the right endpoint. Keep that
integration behind a feature flag until Unsloth maintainers agree on the
provider interface.

## Workload and artifact rules

Each downloadable artifact needs a manifest with its task, input/output schema,
model and tokenizer hashes, supported stick generations, fixed shapes,
required preprocessing, supported operations, quality report, and fallback
policy. Export learned graphs to the OpenVINO-compatible ONNX/FP16 IR path; do
not label GGUF or Q4NX as directly runnable on Myriad.

Initial workload order:

1. **Decisions and tool routing:** use the existing typed-decision/VoiceTools
   work. Return a schema-checked result and an explicit `unknown`/abstain
   result. Keep tool execution on the host under Unsloth's normal approval
   flow.
2. **Embeddings and retrieval:** run a small, fixed-shape encoder on the stick
   and return vectors with an embedding-model ID. The host owns tokenization,
   index storage, filtering, and top-k merging. Never mix vectors from
   different model revisions.
3. **Audio:** start with VAD, wake/keyword, and speech-to-intent. Treat a
   Whisper-derived encoder or compact CTC student as an experiment. General
   Whisper dictation is not a promised first-release capability; benchmark
   exported encoder/decoder pieces and real-time factor before advertising it.
4. **Vision:** use an NCS graph for image gates, detector features, OCR crops,
   or embeddings, then let an Unsloth-hosted vision-language model reason over
   selected regions. The NCS is a VPU; this is a hybrid VLM workflow, not a
   claim that an unrestricted VLM runs on a stick.

For every endpoint, report learned-stage placement. `device=myriad` must fail
if the stick is missing or the graph cannot compile. Any CPU or host-model
fallback must be requested or clearly reported as `hybrid`; never silently
credit it as NCS inference.

## Runtime contract

- The modern controller owns discovery, task routing, queues, request IDs,
  manifests, logs, and API/MCP protocol handling.
- One persistent worker process owns a stick/runtime lane and its compiled
  graphs. Do not launch a new Python 3.7/3.10 process for each request.
- Keep model conversion and training outside the inference worker. Convert
  once, pin the resulting hashes, then load/compile on the worker.
- Bound concurrency per physical stick. Preserve the existing measured
  async-pipelining path where it improves throughput; optimize user-visible
  single-request latency separately.
- Let the host perform deterministic decoding, vector indexing, JSON
  validation, and tool execution. Identify any learned CPU stage in the
  response and energy report.
- Return task status, model ID, stick ID, placement, confidence/abstention,
  timing breakdown, and output. Keep audio timestamps and embedding dimensions
  explicit.

## Energy and quality acceptance

Measure CPU-only, NCS1, NCS2, and hybrid runs on identical frozen inputs. Record
startup and idle costs separately from per-request costs, plus preprocessing,
USB transfer, device inference, host postprocessing, and total joules. Use a
USB power meter or calibrated whole-system measurement; utilization and
published TOPS are not energy evidence. Report energy per correct transcript,
decision, or retrieval result, with false actions and abstentions counted.

The first demo should compare one existing Myriad decision workload through
Unsloth's MCP tool against its CPU reference. It should prove that Unsloth can
call the tool, that the service identifies the physical stick, that the result
is schema-correct, and that the CPU reference remains a separate measurement.
Then add embeddings and audio one task at a time.

## Decisions still open

- Whether the first public artifact is an Unsloth MCP integration, a fork with
  a model-picker provider, or both in that order. This plan chooses MCP first
  because it is the shortest path to an Unsloth-usable prototype.
- Which task model becomes the first supported artifact. Existing typed
  decisions appear to be the lowest-risk vertical slice; Whisper dictation is
  a research track until it passes device fit, quality, and real-time gates.
- Whether to publish one service with both legacy runtimes or separate
  installers for NCS1 and NCS2. The service protocol should be the same either
  way.

## References

- [Unsloth AMD NPU guide](https://unsloth.ai/docs/get-started/install/amd/amd-npu)
- [Unsloth MCP guide](https://unsloth.ai/docs/basics/mcp)
- [Unsloth inference engine integration notes](https://github.com/unslothai/unsloth/blob/main/studio/INFERENCE_ENGINES.md)
- [Unsloth API endpoints, including audio, embeddings, and structured decisions](https://unsloth.ai/docs/basics/api)
- [OpenVINO MYRIAD support policy](https://docs.openvino.ai/2023.3/openvino_docs_OV_UG_supported_plugins_Supported_Devices.html)
- [MyriadForge unified NCS1/NCS2 plan](MYRIADFORGE-UNIFIED-PLAN.md)
- [NCS2 runtime triage](MOON-BEAM-2-NCS2-TRIAGE.md)
