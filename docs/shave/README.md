# The SHAVE-side research program

Everything we learned training and running small task-specific models on the
Movidius **SHAVE** vector DSPs — the 12 fixed cores of Myriad 2 (NCS1) and the
16 cores + Neural Compute Engine of Myriad X (NCS2) — between the first stick's
bring-up (2026-11-19) and this consolidation (2026-12-18).

The premise: the silicon is discontinued, FP16-only, static-shape, and cannot
run LLMs or ASR. But it is a genuinely capable ~1 W **decision engine** for
fixed-shape workloads. The program tests that premise honestly: every model is
trained in a modern environment, compiled through the pinned legacy toolchains
(OpenVINO 2020.3.2 for NCS1, 2022.3.1 LTS for NCS2), and gated on a physical
device before any claim.

Companion pages:

- [What failed — the failure catalog](FAILURES.md)
- [Device & compiler quirks — the workarounds catalog](DEVICE_QUIRKS.md)
- Suite status and evidence: [../../labs/SUITES.md](../../labs/SUITES.md)
- Model code and bundles: [../../labs/shave_models/](../../labs/shave_models/)

Open preregistrations (registered 2026-12-18, before any experiment ran):

- [2026 models on the sticks](2026_MODELS_ON_THE_STICKS.md) — the December
  2026 landscape screened against the measured envelopes: three functioning
  lanes (micro-sweep, 2026 teachers → students, five direct-function
  attempts the new fixes unlock) and what stays dead.
- [Dense-conv gate redesign](DENSE_CONV_GATE_PREREG.md) — the measured
  ~2–3.5× headroom claim, with pre-training compute gates and kill criteria.
- [Routing head for industry workflows](ROUTING_HEAD_PREREG.md) — closing the
  diagnosed routing gap on the frozen 88/22/66 split.
- [BreakShot specificity](BREAKSHOT_SPECIFICITY_PREREG.md) — closing the
  false-wake gap to CPU Silero by calibration + negatives only (architecture
  frozen: the grouped-scan device class is off-limits).

## The method

1. **Preregister the task** — freeze fixtures, splits, scorer and gates before
   exposing test labels. Negative counts matter: a false-action gate at 1% needs
   ≥300 independent held-out negatives even for zero observed errors.
2. **Train a student that fits the compiler**, not the other way around. Every
   architecture decision starts from what the legacy toolchain can actually
   compile and run (see the quirks page — the compiler rejects more than it
   accepts).
3. **Every learned stage on the stick** for a strict-device claim. The host may
   do deterministic framing, tokenization, packing and tool execution; any
   learned host stage is reported as a separate `hybrid`/CPU measurement.
4. **Report negative results.** Falsified candidates keep their numbers and get
   a row in the failure catalog. Nothing is quietly dropped.

## The model family

All trained models follow the pool-ball naming: the host brain (MagicEightBall
decisions, CueBall speech, Mirage-style vision) and the on-stick students
(BankShot retrieval, BreakShot listening, RailShot ordering, Voicetools
commands, Forms, Grounding).

| Suite | Device outcome | Where |
|---|---|---|
| MagicEightBall (Boolean decisions) | **480-byte** compiled graph — the smallest known compiled decision model on any accelerator — passes 128/128 + mixed inputs to 131,072 tokens on physical NCS1; batched 128 decisions in one USB request: 6.43 ms median (~35× vs per-request) | [boolean/RELEASE-NCS1.md](../../labs/shave_models/boolean/RELEASE-NCS1.md) |
| Voicetools (spoken → typed tool call) | trained student v2 on device: **74.9% exact, 6.8% false-action, 27.8 ms p95, 297/297 device/CPU agreement** — beats its own host reference (Whistle→Needle 3: 44.4% exact, 13.5% false-action, 430 ms p95) on every axis | [SUITES.md](../../labs/SUITES.md) · v6 ships; v7 and v8 falsified (see FAILURES) |
| Forms (UI control localization) | **89.2% @ p95 45.49 ms** on device | [SUITES.md](../../labs/SUITES.md) |
| Retrieval / BankShot (text search) | native additive pooling + lexical fusion: 45/56 authored targets, 10,000-row catalog scored at **3.52 ms p95** on device; NHTSA owner-report replay **675/746 top-10, 746/746 with exact vehicle fields** | [SUITES.md](../../labs/SUITES.md) |
| VAD / BreakShot (speech gating) | continuous annotated speech on NCS1: windowed v7 detects 1,138/1,236 events; corrected 512 ms stream detects 1,130 with 63 false wakes at **6.79 ms p95 per block**; full Silero port ran natively after two compiler surgeries | [SUITES.md](../../labs/SUITES.md) |
| RailShot (ordered durable sessions) | physical two-process NCS1 replay: retries, sequence gaps, late veto, rejected 131,073-token append — 48/48 industry checks | [apps/railshot](../../apps/railshot/README.md) |
| CueBall (TTS) | v0.3 runs three learned graphs on stick: **28.6% WER at 10.5 s per utterance** (student: 29.9% at 3.3 s) against 22.1% for the CPU build; v0.2 (unit selection, 3.4 MB, **63 ms**, 48.9% WER) is the earlier release | [FAILURES](FAILURES.md#cueball-tts) |
| Vision-gate (task-specific image gate) | after correcting the task definition: 100% diagnostic / 99.9% sealed (unseen ToS chunk + untouched COCO + unseen-seed UI renders) at **8.1 ms** | [SUITES.md](../../labs/SUITES.md) |
| Dual encoder (image+caption, both towers) | 458K-param portable model runs **both towers on NCS1 and NCS2** (NCS1 image p95 6.54 ms); 11.3M-param Myriad X variant at 28.7 img/s | [MYRIAD_DUAL_ENCODER](../MYRIAD_DUAL_ENCODER.md) |
| kNN-as-MatMul (vector search) | 10k×256 FP16 table, batch 32: **~285 queries/s** on NCS1; fit boundary bracketed (5.1, 25.6) MB — above it the device drops off USB | [NCS1_ROADMAP](../NCS1_ROADMAP.md) |
| NCS2 embedder (static + keyword channel) | entire learned encoder in one FP16 MYRIAD graph: SciFact 0.864 / HotpotQA 0.944 nDCG@10 vs teacher 0.919/0.967, at **10.3–11.7 ms p95** vs 103–206 ms CPU | [NCS2_STATIC_EMBEDDER](../NCS2_STATIC_EMBEDDER.md) |
| NCS2 LLM qualifiers | TinyStories-260K: largest full decode loop that passes parity (191/192 token choices, 32.9 tok/s best profile 1 SHAVE/1 CMX/1 stream). TinyStories-110M fails parity; SmolLM2-135M loads but emits only token 0 | [NCS2_FULL_DECODER](../NCS2_FULL_DECODER.md) |

## The arc, briefly

- **2026-11-19** — first stick identified as NCS1/Myriad 2 (MA2450), not NCS2.
  OpenVINO 2020.3.2 pinned as the last supporting runtime; MobileNetV2 gate
  measured end-to-end; NCS2 lane kept ready on the 2022.3.1 pin.
- **2026-11-20** — per-inference decomposition (14.4 GFLOPS = 10–18% of peak),
  68-op support matrix, paired-gap probes showing the deficit is
  model-structure, not device-wide (dense conv sustains 31–50.6 GFLOPS).
  Blob-format reverse engineering finds the 512-byte serializer floor → the
  480-byte MagicEightBall build.
- **2026-11-21/22** — CueBall intelligibility ladders, Voicetools verdicts,
  BreakShot bundle audits, BankShot eval invalidation (then the corrected
  rerun), batched decisions (~35×), 30-minute soaks with zero mismatches.
- **2026-11-24** — NCS2 physical bring-up (second unit): both sticks coexist;
  MagicEightBall 128/128 @ 5.51 ms on Myriad X; SHAVE/CMX tuning +47% on
  MobileNetV2; TinyStories qualifiers.
- **2026-11-25/29** — full voice program on device (VAD → voicetools →
  voice-to-voice → CueBall), BankShot reranker, Moon-Beam-2 triage (GGUF can't
  load: no frontend, 4.4× device memory).
- **2026-11-30/12-02** — Unsloth MCP bridge (5 tools, verified end-to-end in
  Unsloth Studio) and the dual-encoder prototypes.
- **2026-12-18** — this consolidation: racklab launch workbench, RailShot
  runtime, SUITES evidence refresh, failure and quirk catalogs published. Same
  day, with both sticks attached: the NCS2 op matrix completed empirically
  (60/68 OK, zero wedges — [NCS2_OPS](../NCS2_OPS.md)), the mixed-generation
  MULTI rules measured (fast-first +12 %; [quirks](DEVICE_QUIRKS.md)), and the
  preregistered dense-conv gate hypothesis **passed its pre-training gate**
  (d2-dense-small: 3.48× the MobileNetV2-7 control at half the FLOPs —
  [prereg result](DENSE_CONV_GATE_PREREG.md)).

## What the program concluded

1. **The stick's real value is host-load arbitrage, not raw speed.** On matched
   short batches, OpenVINO CPU on the same host beats the NCS1 (3.91 ms vs
   5.4 ms for 128 decisions). Host preparation is >98% of median latency on
   full 131,072-token inputs in every portable format. The stick wins when the
   host is busy, when power matters (~1 W vs a 30 W CPU), and when it holds a
   resident graph so the host never reloads context.
2. **Small specialized students beat large host pipelines on their own task.**
   Voicetools v2 beats Whistle→Needle 3 on exactness, false actions AND latency.
   The gate redesign lesson generalizes: train the decision, not a general
   perception front-end.
3. **The compilers, not the silicon, are the constraint.** See
   [DEVICE_QUIRKS.md](DEVICE_QUIRKS.md): serializer floors, gather-width
   cliffs, wedge-prone ops, recurrent-layer rejections. Every deployed model
   contains at least one workaround for one of these.
4. **Evaluation validity is the recurring failure mode.** Two full invalidation
   events (BankShot's original retrieval eval; BreakShot's fixture writer) were
   caught by preregistered gates and sealed splits — and both produced better
   corrected methods. See [FAILURES.md](FAILURES.md).
5. **Routing, not retrieval, is the deployment gap** for the industry
   workflow pilots: 22/26 pipeline misses already had the retrieval right.
