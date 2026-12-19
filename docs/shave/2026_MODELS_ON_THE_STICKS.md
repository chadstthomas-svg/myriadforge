# 2026 models on the sticks — feasibility review

Registered 2026-12-18. What the December 2026 model landscape can and cannot
do on the NCS1 (Myriad 2) and NCS2 (Myriad X), screened strictly against the
measured envelopes in [DEVICE_QUIRKS.md](DEVICE_QUIRKS.md),
[NCS1_OPS.md](../NCS1_OPS.md), [NCS2_OPS.md](../NCS2_OPS.md) and the thermal
study ([thermal-drift.html](../thermal-drift.html)) — not against vendor claims.

## The measured envelopes (the screen)

| Constraint | NCS1 · Myriad 2 | NCS2 · Myriad X |
|---|---|---|
| Math precision | FP16 only, static shapes | FP16 only, static shapes |
| Weight budget per graph | **(5.1, 25.6) MB** — ≤ ~12M params | **~224 MiB comfortable** (256 MiB dense probe times out); ≤ ~110M params |
| Fast math | dense 3×3 conv 31–50.6 GFLOPS; depthwise/1×1 **2.5–3.2** | **NCE ≈ 1.7 TFLOPS effective on dense convs** (graphs become transport-bound); SHAVEs for everything else |
| Compiler | MO 2020.3, opset ≤7; recurrent layers rejected; grouped-conv shifts >2 miscompile; Gather ≤16,384 (silent zeros); wide-GEMM hangs | 2022.3.1, opset 11, **60/68 ops OK, no wedges/hangs**; cached-recurrent-scan IR fails → direct ONNX; scalar-scaling corruption → per-channel weights |
| Thermal | duty cycle at ~10 min sustained all-SHAVE (−24%) | not observed (NCE-bound graphs stay cool) |
| USB transport | 40 MB/s in / 93 MB/s out | same class |

The 2026 landscape in one line: **nothing 2026-vintage above ~5M params runs
directly on either stick** — every interesting 2026 release is 39M–8B params.
That is not a dead end; it is exactly the program's thesis. The 2026 models
function here through three lanes: proven students (Tier B), direct attempts
newly unlocked by this research (Tier C), and the micro-model sweep (Tier A2).

## Tier A1 — already functioning (2025-class, proven in this repo)

TinyStories-260K decode loop (32.9 tok/s, parity-passing) · native Silero VAD
port (v7, 2,111/2,112 frame parity) · static+keyword embedder (0.864/0.944
nDCG@10 at 10.3 ms) · dual-encoder both towers · MagicEightBall 480-byte
decision graphs · voicetools v2 student (74.9% exact, 27.8 ms p95) ·
vision-gate v1 (dense-conv, sealed-pass). These are the templates.

## Tier A2 — 2026 micro-models, direct-function sweep (NCS1 + NCS2)

The one class that runs directly: **2026 releases ≤ 12M params (NCS1) /
≤ 110M params (NCS2)** with CNN/static-shape graphs — keyword spotters,
audio-event CNNs, micro-VAD variants, tiny TTS decoders in the CueBall
class. Method is cheap: sweep HF for 2026 releases in the size band, convert
at the pinned opset, screen against the op matrices (68 ops, verdicts known),
measure. Any failure lands in FAILURES.md like everything else.

## Tier B — 2026 models functioning as trained students (the proven recipe)

Every 2026 capability model works as a **teacher** for an on-stick student —
the recipe that already beat its host reference once (voicetools v2 beat
Whistle→Needle 3 on exactness AND latency):

| 2026 teacher | Student lane | Target suite | Envelope check |
|---|---|---|---|
| **functiongemma-270m** (Google, tool calls) | typed tool-call student, dense-conv encoder | voicetools v3 (v2: 74.9% exact / 6.8% false / 27.8 ms) | student ≤ 12M params (NCS1) — proven shape |
| **Whistle** (2026 multilingual ASR) | windowed CTC dictation student | **asr suite** — spec'd, frozen gates, never trained (RTF ≤ 1) | encoder student ≤ 25 MB on NCS1 / direct-ish on NCS2 |
| **Needle 3** (121M; tokenizer already Apache-2.0 packaged) | schema-conditioned decision students | MagicEightBall banks refresh | proven at 480 B–52 KB |
| **Mirage / 2026 vision teachers** | task-specific gates, forms/grounding heads | vision-gate/forms refresh | vision-gate v1 at 8.1 ms is the bar |
| **2026 embedding teachers** (Nomic v2, Qwen3-Embedding, EmbeddingGemma-2) | static+keyword encoder refresh | BankShot / NCS2 embedder | proven recipe, 0.864/0.944 nDCG@10 |
| **2026 tiny-TTS teachers** (Kokoro-class successors) | CueBall v0.4 (3 learned stages on stick) | voice suite | v0.3: 28.6% device WER is the frontier |

## Tier C — direct-function attempts unlocked by this research

Newly falsifiable because the failures now have published root causes and
fixes. Each needs a preregistration before device time.

| # | Attempt | Why it can work now | Gate |
|---|---|---|---|
| C1 | **Whisper-tiny encoder on NCS2** (encoder-only ≈ 57 MB FP16 — inside the 224 MiB envelope) | convs → NCE (transport-bound = compute nearly free); attention blocks are the risk (1×1/FC class on SHAVEs) | RTF ≤ 1 on 30-s static windows, else kill and distill |
| C2 | **Decoder retry: TinyStories-110M / SmolLM2-135M / SLM4ALL-v1 (134.5M, Dec 2026)** on NCS2 | the two known failures now have published candidate fixes: per-channel scaling weights (the scalar-corruption fix) and token-histogram inputs (the high-token-ID fix); direct-ONNX path | parity ≥ 190/192 token choices, then measure tok/s (TinyStories-110M ran 5.82 tok/s before failing parity) |
| C3 | **Mirage vision tower on NCS2** (51.3M params ≈ 103 MB FP16 — fits) | dense convs → NCE; the thermal study proved NCE-bound graphs are transport-bound and cool | image-feature parity vs host CPU ≥ 0.999 cosine; p95 inside the USB envelope |
| C4 | **MobileNet-V5-300M (Gemma 3n vision encoder) sliced variant on NCS2** | conv-family = NCE-aligned architecture; needs the small tier or a sliced encoder (600 MB raw is over) | top-1 agreement vs host ≥ 99% on frozen fixtures |
| C5 | **2026 micro-model sweep** (A2 formalized): every 2026 release ≤ 12M params (NCS1) / ≤ 110M (NCS2) through the pinned op matrix | op matrices known (60/68 OK on NCS2, 42/68 on NCS1); conversion + probe is minutes per model | per-model: compile+infer OK + numeric parity; negatives recorded |

## What stays dead (documented, do not revisit without new hardware)

GGUF/MoE archives (Moon-Beam-2 8B: no GGUF frontend, 4.4× device memory) ·
full EmbeddingGemma-2 (517 MiB) · anything ≥ 450M params dense (LFM2.5-VL,
parakeet-0.6B, Qwen3-0.6B) · any model needing dynamic shapes, recurrence in
original form (NCS1), or sub-FP16 precision. Re-check only if a quantized
front end or a bigger-partition runtime ever appears.

## Recommended order

1. **C5 micro-sweep** — cheapest, widest yield, no training; turns the op
   matrices into a working 2026-model funnel.
2. **C1 whisper-tiny encoder on NCS2** — one compile+measure session; the
   NCE-transport finding predicts it is compute-cheap; feeds the asr suite
   either way.
3. **C2 decoder retry** — the two fixes are already in DEVICE_QUIRKS; one
   preregistered session answers whether 2025/2026 110–135M decoders
   function at 5–6 tok/s.
4. **B-lane refreshes** — asr-suite CTC student (Whistle teacher) is the
   highest-value untrained suite; voicetools v3 next.

Each Tier C item gets its own preregistration (hypothesis, gates, kill
criteria) before touching a stick — same discipline as the December lanes.
