# MyriadForge model suites

A **suite** is one first-party model family covering one capability row, built
from scratch on our own data, with Cactus models as references to beat - not
dependencies. Every suite ships the same artifact contract, so "the model
exists" always means the same thing regardless of which suite you are looking
at. The machine-readable registry is [`suites.json`](suites.json) (schema
`myriadforge.suites/1`); this document is the contract and the build order.

## The suite contract

Every suite ships, in this order:

1. **`<id>_spec.py`** - the frozen task spec: versioned (`<id>/1`), enums,
   templates, windowing contract, and acceptance gates declared **before** any
   sealed set is opened. Changing anything bumps the version and re-records
   every downstream artifact.
2. **Fixtures + manifest** - live outside the repo (`D:/models/ncs-shave-research`),
   built by a deterministic seeded script, SHA-256 verified, with a
   label-vs-input consistency audit at zero.
3. **Trainer** (`train_<id>.py`) - honest metrics in `model.json` (arch,
   recipe, history); the exported digest is what the device run replays.
4. **Bundle** (`bundles/<id>/`) - ONNX + manifest + FP16 IR (or blob) with
   SHA-256 digests; registered in `models/registry.json` once it compiles.
5. **Device evaluation** (`eval_<id>.py`) - isolated run dirs (prior reports
   survive), digests, timing boundary, finiteness check, and the
   negative-count gate reported explicitly. Raw calls per fixture ID so
   device/CPU agreement is computable from the reports alone.
6. **Release path** - GitHub evidence first (digest-matched results on the
   lab README + Pages), Hugging Face only where licensing is clear (see the
   boolean suite for the working example: MIT code + Apache-2.0 attribution
   for derived tokenizers).

**Strict-stick claim rule:** every learned stage on the identified physical
stick (cold USB identity recorded); CPU, simulator, HETERO and network runs
are recorded as *distinct* measurements, never blended.

## The suites

Coverage maps to the Cactus capability roadmap plus suites that have **no
Cactus analog** (novel). Statuses: `spec` → `fixtures` → `trained` →
`device-evaluated` → `release-lane`.

### Decisions and tools (Cactus row 1: Needle)

| Suite | Capability | Status | Evidence |
|---|---|---|---|
| **boolean (MagicEightBall)** | Staged Boolean policy → yes/no + category + action, up to 131,072 tokens | **release-lane evidence complete** | 128/128 physical, 30-min soak (107,104 requests), 7-backend matched comparison, cold identity recorded |
| **voicetools** | Voice → ordered typed tool calls (acoustic Needle) | **sealed-evaluated v6** (LibriSpeech real-speaker negatives) | iterations: 19.0 → 16.9 → 11.88 (slot abstention) → **11.40% sealed false**; diagnostic **exact 77.6% / false 2.7%** (both improved by real-speaker data); 90/1 gates = data-scale lane; p95 20.2 ms PASS |
| voice | Isolated command classification (wake/kws primitive) | evidence complete | 90.7% @ p95 3.89 ms |
| intent | Text intent routing (91 SLURP labels) | evidence complete | 80.1% @ p95 3.08 ms |
| grounding | Browser control ranking | experimental | 7.4% — first bottleneck named (32-candidate retrieval limit) |

### Perception (Cactus rows 2-3: retrieval, vision)

| Suite | Capability | Status | Evidence |
|---|---|---|---|
| forms | UI control localization from pixels | evidence complete | 89.2% @ p95 45.49 ms |
| retrieval (BankShot Search) | Text retrieval with physical index scoring | **source-ranked and public support replays** | Native additive pooling with lexical fusion finds 45/56 authored targets and scores the 10,000-row catalog at 3.52 ms p95 before lexical search and fusion. The additive and earlier compact hybrids each find 10/15 accepted community guides versus 9/15 for CPU lexical. |
| vision-gate | Task-specific image gate — fixes the measured cascade failure | **v1 — ALL GATES PASS incl. SEALED** | corrected task (trigger = ALL footage, non-trigger = desktop-UI renders): diagnostic 100%/0.0%/8.2 ms AND sealed (unseen ToS chunk + untouched COCO + unseen-seed UI) 99.9% / 0.0% / 8.1 ms — the corrected semantics generalize |
| docqa | Span reader over retrieval spans + unanswerable rejection | spec (after retrieval) | gates: EM/F1 on held-out docs |

### Speech (Cactus row 4)

| Suite | Capability | Status | Evidence |
|---|---|---|---|
| vad (BreakShot Listen) | Speech activity and audio-event gating | **continuous annotated speech on NCS1** | Windowed v7 detects 1,138/1,236 speech events with 71 false-wake candidates. A corrected 512 ms stream detects 1,130 events with 63 false wakes at 6.79 ms p95 per block. |
| asr | Windowed conv CTC dictation | spec (after vad) | gates: real-time factor ≤1 at acceptable WER |

### Novel (no Cactus analog)

| Suite | Capability | Status | Evidence |
|---|---|---|---|
| cascade-gate | Always-on gate orchestrating host brains — the composition itself is the suite | measured (mismatched gate) | cascade bench on real content; fix arrives via vision-gate + voicetools |
| RailShot Stream | Ordered, durable sessions over MagicEightBall | **CPU and NCS1 restart replay** | Persists accepted fragments and stable decisions. Physical two-process replay covered retries, sequence gaps, late veto and a rejected 131,073-token append. [Runtime](../apps/railshot/README.md) |
| confidence | Calibrated abstention + handoff, cross-cutting | spec | risk-coverage curves per suite; every abstention counted |

### Generative breadth (Cactus row 5)

Deliberately **last**: tiny static decoders (1-4M params, causal conv) are the
hardest fit for the 2020.3 compiler and the least differentiated vs host
brains. Entered as a suite only after vad/retrieval/docqa have device
evidence.


### BreakShot holdout and BankShot parity

BreakShot’s frozen diagnostic result used generated noise. The external screen uses
320 CC0 [FSD50K](https://zenodo.org/records/4060432) evaluation clips from
distinct uploaders whose labels and tags contain no speech markers, and
200 centered [LibriSpeech](https://www.openslr.org/12) dev-clean windows from
40 speakers. The same speech set is mixed with ambient audio at +10 dB and 0 dB.
The fixed 0.9 threshold is applied unchanged. Weak FSD50K labels and short,
discontinuous clips limit the conclusions about sustained false alerts.
[CPU/NCS1 holdout replay](shave_models/eval_vad_holdout.py)

Temporal v4 adds frame-level supervision from [Silero VAD](https://github.com/snakers4/silero-vad)
on independent clean training utterances before mixing in development audio.
At 0 dB on the external diagnostic it detected 195/199 speech windows, up from
149/199 with duration v3. The matched Silero CPU comparator detected 198/199 and
fired on 6/320 ambient windows. V4 warmed NCS1 graph p95 was 3.53 ms. Hard-negative v5 reduced external ambient fires to
11/320 and missed five more 0 dB speech windows. The validation-selected
40% weight blend detected 193/199 at 0 dB and fired on 15/320 ambient windows.
The fixed-window Silero port lowers recurrence to primitives to run the complete
learned graph on NCS1. It detects 198/199 at 0 dB and fires on 6/320 ambient
windows. The split and fully native variants matched all CPU reference
decisions, with different latency and compute boundaries. A causal temporal
student brings PCM-to-posterior p95 to 9.18 ms with all learned operations
on NCS1. With a threshold calibrated on development audio, it detects
198/199 at 0 dB and fires on 18/320 external ambient clips.

On the first official test shard of [VoxConverse](https://github.com/joonson/voxconverse),
22 intact recordings provided 4.60 hours and 30.94 minutes of annotated
non-speech. The native v7 detected 1,138/1,236 speech events and produced 71
false-wake candidates, versus 1,144 and 44 for the CPU comparator. The 512 ms
stream reduced false wakes to 63 and detected 1,130 events. Its PCM-to-posterior
p95 was 6.79 ms per block. Further development on 130 disjoint recordings
reduced false wakes from 21 to 7 at an eight-event recall cost, and the new
residual failed the speech-event gate. On 464 source recordings from
[DESED](https://zenodo.org/records/14808180), the native stream detects
411/561 events and produces 93 false wakes. Continuous CPU Silero detects
474/561 with 51 false wakes on the same blocks. A separate 145-weight
Mini-4 graph carried four recurrent values between NCS1 requests. It detected
528/561 events on those clips and produced 384 false wakes. The standalone
prototype is an architecture and hardware result with specificity open.
An adaptive 165-weight recurrence passed device parity but yielded 512
false wakes versus v7's 98 on source-disjoint indoor development clips.

A 113,729-weight acoustic-state prototype retains Silero's acoustic encoder
and carries 16 values. A fixed-slice scan matched all 2,112 one-block
NCS1 decisions with FP32. The maximum carried-state error reached 0.174
in a rolling development audit. Indoor development recall fell from
389/570 to 378/570 while false wakes fell from 98 to 95.

BankShot removes the common positive query normalization factor inside the
ranking graph. The unscaled query projection is multiplied by pre-normalized
document embeddings. The FP32 fused graph reproduced the ordered top ten on
40/40 diagnostic queries. Native FP16 reproduced 37/40 orders and 40/40 sets.
The diagnostic excludes exact normalized training and index text overlaps.
A separate public 10,000-document industry diagnostic uses NHTSA vehicle
recalls, OSHA standards and Frigate recorder docs. The NCS1 scorer ran in
3.62 ms p95 including host features and top-100, with lexical lookup and
fusion outside that timing. The published source documents are real and
most questions are generated navigation prompts. The authored set has
25 questions across manufacturing and store security. A separate 56-question
paraphrase replay measured the token-vector encoder on the same 10,000 rows.
With host lexical fusion it found 44/56 targets at rank ten, versus 38/56 for
the hash encoder. Literal source fields plus the native token fallback found
352/360 in the older navigation diagnostic. The 10,280-parameter additive
pooling encoder matched the larger native hybrid at 45/56. Text to top 100
on all 10,000 rows reached 3.52 ms p95 with packed FP16 I/O and token
width selection before lexical search and fusion. An 833-parameter native
reranker reached 46/56 authored targets and 9/15 real support guides. The
base model's 45/56 and 10/15 remain the selected result. Measured live
text-to-ranking p95 was 12.56 ms for the base hybrid and 18.56 ms with the
second device stage. On 17 official OSHA interpretation topics, the base
hybrid found 11 linked standards and the second stage found 13. A follow-up
abbreviation expansion reached 14 and 16 respectively. The expanded result
uses the same topics as an engineering regression test. On 746 separate public
NHTSA reports, unrestricted native reranking found 664 cited campaigns in
the top ten versus 643 for lexical search. A scoped exact-vehicle lookup
found all 746 for both workflows. Unrestricted sparse retrieval and
reranking took 50.34 ms p95 and preserved the original rankings.
A campaign-disjoint dealership adapter raised unrestricted native top-ten
recall to 675/746 and first results to 405/746. The literal vehicle-prefix
router reproduced all 1,194 paired target ranks and ordered top-ten lists
using one reranker call per request. Its owner-report p95 was 21.37 ms.
Hashed cosine scored 68.5% Recall@10 and BM25 scored 79.8% on the same 40
queries. The native run used seven timed requests per query after a warm-up
pass, with model loading excluded. The CPU FP16 graph took 0.30 ms p95 on
the same workload.
[Query evaluation](shave_models/eval_retrieval.py) · [Fused export](shave_models/bankshot_fused.py) · [Physical IR benchmark](shave_models/benchmark_bankshot_ir.py)

On the full CQADupStack Android catalog, a single wide graph returned constant
scores, including after TopK was added. TopK worked in separately loaded shards,
with 9.26 ms async p95 versus 7.46 ms for transferring both full score vectors
and sorting on the host. The two paths returned identical top-ten rankings.
Stable partial selection reproduced all 699 top-100 orders and reached
5.85 ms p95 in a separate paired run. Timing starts at pre-encoded features
and excludes lexical fusion.

## Rack Lab joint release workbench

The BankShot and BreakShot runners, versioned launch gates and matched-data
scorers live in the [Rack Lab workbench](racklab/README.md). The current
device comparisons are development evidence. Public release still requires
fresh three-vertical results for both models.

## Build order

1. **boolean** → GitHub release prep (model card, LICENSE, Boolean suite in CI) — the release template for every other suite
2. **voicetools** → device eval of `ebc7ba2ce98e…` (needs a replug), then utterance-level aggregation + abstention calibration against the 65% call-count error class; sealed ≥300-negative set
3. **vad** → first fully from-scratch suite through the whole contract (reuses the voicetools pipeline end to end: features, windows, trainer, evaluator)
4. **retrieval** → encoder student makes the measured kNN engine a real model suite
5. **vision-gate** → replaces the ImageNet gate; cascade v2 numbers become honest
6. **docqa → asr → generative** in that order

## What "from scratch" means here

Own data (synthesized or public-domain with SHA-256 provenance), own training
recipes, own FP16 graphs through the 2020.3 compiler — Cactus checkpoints are
probed for reference scores and teacher selection only, and any derived
artifact (like the Needle 3 tokenizer in the boolean suite) carries explicit
upstream license attribution.
