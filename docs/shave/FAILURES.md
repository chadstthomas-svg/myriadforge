# What failed on the SHAVE side

The complete catalog of failed, falsified or invalidated results from the
on-device model program, with root causes where we found them. Numbers are
from the recorded sessions and the evidence files linked from
[SUITES.md](../../labs/SUITES.md). Failed candidates are not hidden: each row
either changed the shipped design or closed a research question.

See also [DEVICE_QUIRKS.md](DEVICE_QUIRKS.md) for compiler/runtime failures
(the "why won't it compile" class) — this page covers *models and
evaluations*.

## Voicetools — spoken request → typed tool call

| Failure | What happened | Root cause / resolution |
|---|---|---|
| Host reference fails its own gates | Whistle→Needle 3 host reference: **44.4% exact, 13.5% false-action, 430 ms p95** — fails all three acceptance gates. | The "brain" baseline was never actually good at the task; the trained student (74.9% / 6.8% / 27.8 ms on device) beat it on every axis. Lesson: benchmark the host reference before treating it as the target. |
| v1 vs v2 attribution error | The widely-cited **27.4 ms p95** belongs to v1, not v2; v1 and v2 digests had silently diverged from the stored report. | Fixed by recording model/IR digests in every report (now part of the run manifest). |
| v5 capacity falsification | Larger student did not convert capacity into gate passes. | Killed per preregistered kill criteria; v6 shipped instead. |
| **v7 negative dilution — falsified** | v7's apparent gains came from a diluted negative set, not better behavior. | Restored v6 as the shipped artifact (commit `1346b31`); v7 documented as negative. |
| v8 command gate — never released | v8: **47 false actions / 421** (v6: 53) — still misses the ≤1% gate; all configs 173/223 exact on a CPU diagnostic that overlaps training. | Never released. The diagnostic-overlaps-training confound is the reason the sealed eval exists. |
| Browser target selection | Spoken-request pipeline reached **7.4% (68/310)** on browser target selection. | Shortlist recall bottleneck — the task was killed, not shipped; spoken commands in scope reached 90.7% (817/901, 3.89 ms p95). |
| Voice-to-voice decoder | 52,224-byte decoder ran 13–31 ms median on device but recognized only **2/9 fresh commands**. | Root-caused: the legacy runtime **exposes FP16 as integer storage** — waveform contract mismatch. Task parked. |

## CueBall — on-stick TTS

| Failure | What happened | Resolution |
|---|---|---|
| v0.1 intelligibility | 960-byte decoder at 63 ms vs Kokoro 2,026 ms — but **48.9% WER** (Kokoro 4.3%). | Whole-word bank + five post-selection prompts brought it to 38.5%; both acoustic compression and unit selection contribute loss. |
| v0.2 tiles | Wider USB tiles (8192/16384/32768 samples per call) gave byte-identical audio but only a **10.3–17.9% speed-up** (paired rerun 65.0 → 55.0 ms), below the 20% gate. | Not adopted: the 4096-sample tile and the v0.1 acoustic model stayed, so v0.2's measured synthesis is 63 ms. |
| v0.3 vocoder | `ConvTranspose1d` **crashes the MA2450 runtime** regardless of size — the pretrained HiFi-GAN V1 vocoder would not load as exported. | Rewriting the vocoder as mathematically identical 2D convolutions (max-error 0.0) lets the full 13.9M-parameter V1 load and infer on the NCS1. v0.3 then runs three learned graphs on stick at **28.6% WER / 10.5 s per utterance** (student: 29.9% / 3.3 s) against 22.1% for the CPU build — short of the <14.8% stretch gate. |
| Kokoro quality gap | Teacher-control WER ladders show the loss is architectural at this parameter budget, not a bug. | Recorded as the parameter/quality frontier for 12-SHAVE FP16 TTS. |

## BreakShot / VAD — speech gating

| Failure | What happened | Root cause / resolution |
|---|---|---|
| Fixture-writer bug | Peak normalization silently cancelled intended silence attenuation — all 60 fixtures plus digital zero classified as noise. | Writer fixed; fixture generation is now hash-pinned in the manifest. |
| Latency attribution | The historical **3.89 ms p95** was measured on precomputed features, not PCM input. | Re-measured end-to-end (windowed v7 path: 6.79 ms p95 per block on the 512 ms stream). |
| Speaker-disjoint drop | Overall 97.78% speech recall falls to **90.41% on speaker-disjoint evaluation**. | Recorded as the real number; gates now require speaker-disjoint splits. |
| Silero recurrent layer | First-gen (2020.3.2) compiler **rejects Silero's recurrent layer** outright. | Arithmetic rewrite ran the full model; replacing grouped-convolution shifts with fixed slices restored **2,111/2,112** frame parity. Resetting state every 512 ms changes 155/1,125 decisions — state handling is load-bearing. |
| **BreakShot adaptive head — device-blocker** | The adaptive recurrence variant passed CPU parity but produced **512 false wakes vs v7's 98** on source-disjoint indoor clips. Root cause: Myriad **grouped-scan miscompiles** (probes fail in silero-mini and acoustic-state graphs). | v7 stays the device lane; adaptive head remains a CPU/host experiment. |
| Mini-4 standalone prototype | 145-weight graph carrying four recurrent values between requests detected 528/561 events but produced **384 false wakes**. | An architecture + hardware result; **specificity remains open** — not shipped. |
| CPU Silero wins indoors | Continuous CPU Silero: 474/561 events / 51 false wakes vs native stream 411/561 / 93 on DESED clips. | Recorded honestly; the native graph's win is placement (always-on at ~1 W), not raw quality. |
| Annotated-v8 negative training | RTTM-annotated file-disjoint VoxConverse dev training (same compact architecture as v7) **failed the speech-event gate** on dev validation; the frozen test shard was never touched. | Preregistered kill fired on dev evidence — recorded in the [specificity prereg](BREAKSHOT_SPECIFICITY_PREREG.md): the false-wake gap to CPU Silero is a model-capacity limit at this weight budget, not a calibration problem. |

## BankShot — retrieval

| Failure | What happened | Root cause / resolution |
|---|---|---|
| **Original eval invalid** | First Recall@10 result included self-matches and 349/446 rows repeating training text → below the 300-query gate; the celebrated 100%-vs-68.5% diagnostic was meaningless. | Corrected method: frozen independent queries, 10,000-doc index, corrected scoring, physical replay. The corrected numbers are the ones in SUITES.md. |
| **Silent zero failure at 22,998 docs** | NCS1 returned all-zero scores with no error above **16,384 gather width**. | Valid gather width is ≤16,384; fixed with two shard requests. The failure mode is silent — any index over the width must shard (now enforced by the loader). |
| Reranker regression | Trained reranker beat authored benchmarks but regressed real Frigate questions **10/15 → 9/15**. | Kept as a documented tradeoff; rank agreement gates added before promotion. |
| kNN wide-GEMM hangs | `[8,100000]` MatMul hangs forever; `[8,10000]` works; wide-output Gemm hangs at 40k (20k works at 2.38 ms). | Output-width budgets enforced; see [DEVICE_QUIRKS](DEVICE_QUIRKS.md). |

## Vision-gate — the sealed-eval catch

| Failure | What happened | Resolution |
|---|---|---|
| Sealed generalization FAIL | v0 passed all gates on the diagnostic split but **failed the sealed generalization set** (unseen ToS chunk + untouched COCO + unseen-seed UI renders). | The task itself was mis-specified. Corrected task (trigger = ALL footage, non-trigger = desktop-UI renders) retrained as v1: diagnostic 100%/0.0%/8.2 ms AND sealed 99.9%/0.0%/8.1 ms — generalization now demonstrated. The sealed split is the reason this was caught. |
| Cascade saved nothing (original gate) | On 60 cartoon frames the MobileNetV2 gate fired on 59–60/60 — the cascade invoked the brain for every frame. | Confidently-wrong generalist gate; replaced by the corrected task-specific vision-gate. |

## NCS2 (Myriad X) — what didn't make it

| Failure | What happened | Root cause / resolution |
|---|---|---|
| Contextual retrieval adapters | All 4 adapter variants (32-dim residual, 20% score weight) passed physical checks + the 25 ms gate (p95 12.9–17.3 ms) but **none met promotion gates** (best 0.311 vs 0.317 baseline NFCorpus nDCG@10). | Static + keyword encoder retained. |
| Shared-depth study — falsified | Four-pass looping beat two-pass on all five public sets in both seeds, but **both 95% CIs cross zero**; industry accuracy diverged wildly by seed (32.2%→17.2% vs 50.6%→53.3%). | Missed preregistered gates → falsified, static baseline kept. |
| TinyStories-110M | Ran at 5.82 tok/s but failed parity: **186/192** CPU token choices. | Not shipped; 260K remains the parity-passing qualifier. |
| SmolLM2-135M | Loads and starts, but **repeatedly emits token 0**. | Parked — likely embedding/scaling op issue on the legacy compiler path. |
| Dual-encoder hardware conv on image tower | NCE conv on both towers hit 11.81 ms image p95 / **112 img/s** but **failed the vector gate** (min cosine 0.898 vs required ≥0.99999). | Caption-tower HW conv (2.33 ms) is safe; image tower keeps HW conv disabled. |
| Dual-encoder real-image quality | Both models scored 34/36 on the held-out synthetic fixture; **no evidence of retrieval improvement for real images**. | Framed as prototype; productionization requires distillation on real image-caption pairs. |
| Moon-Beam-2 load | Smallest quant is 2.37 GB ≈ **4.4× the NCS2's 512 MiB**; installed OpenVINO has **no GGUF frontend**. | Cannot load — triage documented in [MOON-BEAM-2-NCS2-TRIAGE](../research/MOON-BEAM-2-NCS2-TRIAGE.md). |
| EmbeddingGemma-2 full model | Full text model needs ~517 MiB FP16 — **does not fit** on NCS2. | Output projection only (393K weights) runs on-stick, cosine ≥0.9999965, without speedup — recorded as an offload path, not a win. |

## Workflow & system-level findings

| Failure | What happened | Lesson |
|---|---|---|
| Routing is the gap | Combined pipeline proposed in only **7/33** eligible industry cases while **22/26** misses already had retrieval right. | Invest in routing, not more retrieval capacity. |
| Voice isolation (compact filter) | 0.002 s/s processing is effectively free, but **+60 false wakes**; raw-score gate kept as authority. Realtime isolation on RTX 4050 costs 1.70 s per s of audio (offline CPU ~5.4 s/s). | Compact filters trade specificity for latency; gates must own the decision. |
| Post-wake transcription pairing | Only **10/29** fields recovered even with clean control audio. | ASR-after-wake pairing is too weak to trust for structured capture. |
| CPU beats the stick on short batches | 128 decisions: OpenVINO CPU 3.91 ms vs NCS1 batched 5.4 ms median; host prep >98% of latency on 131,072-token inputs in all portable formats. | The stick's claim is power/placement, never raw speed. Honest framing in all releases. |
| MagicEightBall distractor survival | Learned-policy distractor survival **1/12** before the fix. | Declaring a JSON evidence field fixed it → **12/12**. Schema visibility is load-bearing. |
| MagicEightBall decision diagram | BDD-style exact diagram compiles to 9,600 bytes / 44 stages (18.75× the 512-byte Gather) and matches 128/128 on 2020.3.2 CPU but only **115/128 on 2022.3.1 CPU** (legacy optimizer rejects the `Where` lowering). | Gather layout is the size-optimal native encoding; diagrams stay CPU-side (46 B of decision data). |

## Sanity-preserving practices this bought us

- **Sealed splits** caught the vision-gate generalization failure before release.
- **Frozen negative counts** caught v7's dilution and invalidated BankShot's
  first eval.
- **Digest-pinned manifests** caught the v1/v2 attribution error and the
  BreakShot fixture-writer bug.
- **Paired-gap probes** turned "the device is slow" into "the model structure
  is memory-bound" — a falsifiable, actionable statement.
- **Honest framing rules**: no silent hybrid fallbacks, every abstention
  counted, CPU references always measured alongside device results.
