# Device & compiler quirks — the workarounds catalog

Every non-obvious behavior of the pinned Myriad toolchains we hit, with the
workaround that shipped. This is the practical companion to the operator
matrix ([NCS1_OPS](../NCS1_OPS.md)) and the deep-dive research doc
([RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE](../RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md)).
Model-side failures live in [FAILURES.md](FAILURES.md).

Rule of thumb that fell out of all of this: **unknown ops or shapes in a graph
should be assumed broken until probed on the actual stick** — "supported"
according to documentation has repeatedly not meant "works".

## NCS1 — Myriad 2 (MA2450), OpenVINO 2020.3.2, Python 3.7

### Blob format & serializer

| Quirk | Detail | Workaround |
|---|---|---|
| **512-byte compiled-graph floor** | The 2020.3.2 VPU serializer emits a fixed layout: 192 B headers + two 64 B I/O sections + 128 B stage + 64 B constants. A rank-one Gather cannot go below it. Split+Gather also projects to 512 B (a third I/O descriptor expands the stage to 136 B). | **480 bytes achieved** by trimming 32 B of zero padding in the radix artifact (the shipped MagicEightBall compact build). |
| Decision-diagram encoding | An exact BDD-style diagram compiles to 9,600 B / 44 stages (18.75× the Gather form) and the legacy optimizer rejects its `Where` lowering (115/128 on a 2022.3.1 CPU). | Gather layout **is** the size-optimal native encoding; keep the diagram CPU-side (46 B of decision data). |
| Gather width cliff — **silent zeros** | Gather over **>16,384** elements compiles, runs, and returns **all zeros with no error** (caught at 22,998 docs). | Shard any index over the width into multiple requests (enforced by the loader). See [FAILURES](FAILURES.md#bankshot--retrieval). |
| Wide-GEMM hang | `[8,100000]` MatMul hangs forever; `[8,10000]` works. Wide-output Gemm hangs at 40k; 20k works at 2.38 ms. | Output-width budgets; kNN tables stay ≤20k per request. |
| Weight-fit boundary | Bracketed to **(5.1, 25.6) MB** total weights: 25.6 MB tiled graph hangs at load **and drops the stick off USB** (physical replug needed). | Keep resident graphs under the boundary; treat load-hang + USB-drop as one failure mode. |

### Operators & compilation

| Quirk | Detail | Workaround |
|---|---|---|
| Op matrix | 68 ops probed: **42 OK / 7 REJECT / 15 MO_FAIL / 3 DEVICE_WEDGE / 1 CHECK_FAIL**. Full table in [NCS1_OPS](../NCS1_OPS.md). | Assume HETERO-fallback until probed. |
| Device wedges | `LRN`, `BatchNormalization`, `Shape`-after-Conv wedged deterministically (2/2). **Conv1d / 3D-input Conv wedges Myriad 2 at load** (even L=2000). | Audio gates reshape to **2D Conv (kernel [1,9])** — the standard workaround. |
| Plugin rejects | `HardSigmoid`, `Abs` genuinely rejected; `Clip`/`Clamp` broken in plugin ("incorrect number of inputs"). | Avoid or HETERO-partition. |
| MO shape inference | Model Optimizer 2020.3 **fails opset-12 shape inference**. | Export at opset 7 (the pinned MobileNetV2-7 control). |
| Grouped-convolution shifts | Grouped-conv shift patterns miscompile on device (root cause of the BreakShot adaptive-head blocker). | Replace with **fixed slices** — restored 2,111/2,112 frame parity in the Silero port. |
| Recurrent layers | Silero-style recurrent layer rejected outright by the 2020.3.2 compiler. | Arithmetic rewrite of the recurrence into primitive ops (ran the *complete* Silero model natively). |
| FP16 is integer storage | The legacy runtime **exposes FP16 tensors as integer storage** — broke the voice-to-voice waveform contract. | Convert explicitly at the boundary; document the contract in bundles. |
| Legacy compiler corrupts scalar scaling | (Seen on the shared legacy path) a scalar scaling op produced wrong values. | **Explicit per-channel weights** restore >0.999999 cosine agreement. |
| Native high token IDs | High token IDs in a Gather graph produced **incorrect vectors on hardware** (NCS2 static embedder investigation). | **Token-histogram formulation** — shipped in the static embedder. |
| MO 2020.3 ignores opset-7 Gemm `transB=1` | Gemm with the default transposed-B weight `[out,in]` fails MO shape inference (MatMul COL_INDEX_DIM mismatch). | Store classifier weights **pre-transposed `[in,out]`** on the transB=0 path (how the zoo MobileNetV2-7 control stores it). |
| HETERO partitioning | Pure MYRIAD rejects Conv→HardSigmoid; `HETERO:MYRIAD,CPU` runs it. HETERO ≈ MYRIAD speed on fully-supported models. | Use HETERO as the predictive fallback (hetero_plan.py). |
| MULTI across mixed generations | `MULTI:MYRIAD.1.1-ma2450,MYRIAD.1.2-ma2480` works mechanically, but naive round-robin (slow device first, depth 4) = 46.2 inf/s — **worse than the fast stick alone** (66.5). | **Fast-device-first** at depth 4 = 74.2 inf/s (+12 %); or depth ≥ 8 regardless of order (67.8). [Measurements](../../tools/ncs1/measurements/multi-stick-probe.json). |

### Runtime & transport

| Quirk | Detail | Workaround |
|---|---|---|
| Async pipelining API | `NUMBER_OF_INFER_REQUESTS` config key is rejected; the `num_requests` constructor kwarg works. **2 in-flight requests = 23.2 vs 15.7 inf/s (+48%)**; 4/6 requests are worse. | Pipeline depth 2; don't exceed it. |
| Model batching | Does **not** help — the device serializes per image. | Batch at the request level instead: 128 decisions in one USB request = 6.43 ms median (~35× vs per-request 223.7 ms). |
| Transfer asymmetry | Input ~40.7 MB/s, output **~93 MB/s** (2.3×). FP16 input tensors cut `gap_224` p50 **16.32 → 4.07 ms (4×)**. | Feed FP16 preprocessed input; never FP32. |
| No internal profiling | `get_perf_counts()` **access-violates** — black-box only. | Paired-gap probing (zero-compute gap model with identical input shape cancels transfer+dispatch exactly). |
| Compute reality | MobileNetV2-class mix runs at **14.4 GFLOPS** (10–18% of the 80–150 GFLOPS marketing figure) — but dense 3×3 conv sustains **31–50.6 GFLOPS**; depthwise/1×1 paths run at 2.5–3.2 GFLOPS. | The ceiling is model-structure, not device-wide: favor dense convs; expect ~2–3.5× from restructuring. |
| FP16 accumulator saturation | Raw N(0,1) initializations saturate FP16 accumulators. | Scale/normalize init ranges for on-device graphs. |
| IECore config values | Must be **strings**, not Python ints/bools. | Stringify everything in the shim. |
| IECore stdout noise | The 2020.3.2 runtime prints banners on stdout — breaks naive JSON parsing. | Marker-framing around worker JSON. |
| Provisioning | No PyPI wheel for OV 2020.3 (dev-archive zip only); Intel C++ redist DLLs (`libmmd.dll`, `svml_dispmd.dll`) missing from the archive (source from the `intel-cmplr-lib-rt` pip wheel); numpy must be 1.19.5 (ABI); WinUSB via WCID; scripts in [tools/ncs1/setup_env.ps1](../../tools/ncs1/setup_env.ps1). | Fully scripted; never hand-provision. |
| Device identity | The `MYRIAD.N` **index order flips across rescans** (observed live twice on 2026-12-18: ma2480 held `1.2` in one session, `1.1` in the next — the first boot after a rescan reassigns indices). A hardcoded `MYRIAD.1.1-ma2450` pin crashes with "device not found" after a flip. | Resolve by **chip suffix** (`-ma2450` / `-ma2480`) from `available_devices` at session start; record cold USB identity (`03E7:2150` / `03E7:2485`) for provenance. |

## NCS2 — Myriad X (MA2485), OpenVINO 2022.3.1 LTS, Python 3.10

| Quirk | Detail | Workaround |
|---|---|---|
| Runtime pin | The MYRIAD plugin is **removed in OpenVINO 2023.0**; PyPI wheels ship no MYRIAD plugin DLL. | Pin the 2022.3.1 LTS archive ([tools/ncs2/setup_env.ps1](../../tools/ncs2/setup_env.ps1)); Python ≤3.10. |
| Op matrix contrast | Myriad X + 2022.3 is **dramatically cleaner than Myriad 2 + 2020.3**: 60 OK / 4 REJECT / 3 MO_FAIL / 1 CHECK_FAIL of 68 ops, **zero hangs, zero device wedges** (Myriad 2: 42 OK, 7 REJECT, 15 MO_FAIL, 3 wedges). `Where`, `Clip`, `ReduceMean` compile+infer here. | Full table: [NCS2_OPS](../NCS2_OPS.md). |
| No FORCE_RESET | `VPU_MYRIAD_FORCE_RESET` **does not exist in 2022.3.1** — the plugin rejects it (lists valid keys). The 2020.3 per-op reset trick is unavailable. | Isolation = subprocess-per-op + settle pauses + transient requeue (the op-matrix method). |
| SHAVE/CMX config | Plugin **rejects CMX slices < SHAVE count**; the shared bridge supplied only the SHAVE count → config rejected. | Always set both, explicitly. |
| Tuning knob | MobileNetV2: **4 SHAVE / 8 CMX / 2 streams = 70.35 inf/s vs 47.71 stock (+47%)**. Tiny decision kernels saw no gain. | Tune per graph; small graphs don't benefit. |
| Best decode profile | TinyStories-260K best: **1 SHAVE / 1 CMX / 1 stream** — 41.31 → 31.11 ms p95 (+25%), 32.9 tok/s, 10-min soak passed. | Counter-intuitive but measured: fewer SHAVEs won for the tiny decode loop. |
| Grouped attention probe | Grouping 128 tokens into 8 ordered groups: 29 ms → **4.7–5.1 ms p95**. | Probe-level result; the looped contextual model failed quality gates (see FAILURES). |
| IR vs ONNX paths | Cached-recurrent-scan IR compile fails where **direct ONNX load** works (BreakShot on Myriad X). | Prefer direct ONNX when the IR path fails; keep both compile records in the manifest. |
| Memory envelope | 224 MiB FP16 dense probe works; **256 MiB times out**. EmbeddingGemma-2 full model ~517 MiB doesn't fit. | Design to ~224 MiB weights; output-projection-only offload for big embedders. |
| Device identity | Reports as `1.1-ma2480` / Movidius Myriad X. | Pin explicitly when both sticks coexist. |
| Benign shutdown noise | XLink semaphore cleanup errors print at process shutdown **after** successful inference. | Ignore in logs; don't fail the run on them. |

## External corroboration (ZeroMips/aiy-myriad, 2026-12-18)

Dirk Eibach's bare-metal AIY Vision Bonnet work (same MA2450 silicon, own
LEON monitor + hand-written SHAVE kernels) independently hit facts that match
and extend this catalog — quoted with permission from correspondence:

- **The vector MAC accumulator is three interleaved FP16 chains**, not one
  running sum (term *t* → chain *t* mod 3, combined on write-out; fully
  deterministic and bit-exactly host-modelable). This is the metal-side
  explanation behind our "FP16 accumulator saturation on raw N(0,1)
  inits" row — and it comes with a bonus: three short chains pick up
  **less rounding error than one long one**. Their MAC-chain kernel is
  **closer to the FP32 reference than their previous kernel** (mean
  relative error per layer 1.3% vs 3.2%) — closer, not better than FP32.
- **The compiler never emits the vector multiply-accumulate instructions at
  all**; after a MAC write-out the next MAC needs 7 cycles while the
  assembler only enforces 5 (5–6 cycles → wrong sums on the chip). One more
  "the software stack is the constraint" datapoint, from underneath the
  firmware where OpenVINO-side probing cannot see. Details in their lab
  notes ("Speed") at ZeroMips/aiy-myriad.
- **No single-unit 128-bit loads on MA2450** (Myriad X only) — every vector
  load ties up both load units.
- Their YOLOX-Tiny big 3×3 layers sustain **~34 GFLOPS on 11 SHAVEs on their
  own stack** — own LEON monitor + hand-written kernels, *not* OpenVINO. Our
  31–50.6 dense-conv band is the OpenVINO-measured counterpart, so the two
  numbers are related but not the same kind of measurement; the agreement is
  directional corroboration, not a like-for-like match.

Open joint item: whether sustained all-SHAVE load triggers thermal clock
throttling on Myriad 2 — **answered 2026-12-18** by the drift probe
([tools/ncs1/thermal_drift_probe.py](../../tools/ncs1/thermal_drift_probe.py),
[measurement](../ncs1/measurements/thermal-drift.json),
[visualization](../thermal-drift.html)). Three conditions, sequential:

- **NCS1 + max-dense graph (36.7 GFLOPS): throttles.** A **thermal duty
  cycle engages at ~minute 10** of sustained soak — p50 stays flat at
  ~9.98 ms while p95 doubles to ~21.4 ms (bimodal: roughly half of requests
  slowed to ~2.1×, interleaved), and per-minute throughput drops 24%
  (5,942 → 4,503 inf/min). The gap floor stays flat through the transition
  (transport unaffected → the slowdown is SHAVE/memory-clock-side), and
  5 minutes of idle restores cold latency exactly (13.59 vs 13.4 ms).
  Consistent with a bang-bang thermal controller with a ~10-minute charge
  time at full SHAVE utilization in the stick enclosure.
- **NCS1 + MobileNetV2 (14.4 GFLOPS mixed): no throttling in 15 min**
  (p95 drift +1.3%, throughput −4%) — the lighter workload never crosses
  the threshold, which retroactively explains the stable historical
  30-minute soaks.
- **NCS2 + the same dense graph: no throttling in 20 min** — and a bonus
  finding: steady p50 is 3.58 ms against a ~3.5 ms gap floor, i.e. the
  compute share is ~0.1–0.2 ms for 0.342 GFLOP (≈ 1.7 TFLOPS effective).
  On Myriad X the **NCE absorbs essentially the entire dense-conv workload**
  and the graph is transport-bound — the SHAVEs barely participate, so
  nothing heats up. The thermal-management regime that limits Myriad 2
  under all-SHAVE load does not engage when the NCE owns the math.

Practical guidance for bare-bones Myriad 2 enclosures (no heatsink): budget
~10 minutes of full-utilization duty before the −24% steady-state kicks in;
recovery is fast (minutes); detect it from per-frame timing as a p95/p50
split rather than a median shift.

**Cross-checked on the bonnet (2026-12-19, Dirk Eibach):** YOLOX-Tiny on
camera frames for 20 minutes — 3,500 frames on 11 SHAVEs at 2.8 fps, SHAVEs
busy ~65% of each frame, no heatsink, no on-die sensor — **no throttling
signature**: median network time 231 ms (minute 1) → 233 ms (minute 20),
p95 234 → 238 ms, no frame more than 1.3× slower than the median. His
framing is the correct one: "not reached at this load", not "never".
Combined with the stick result, the thermal-management threshold sits
**between ~65%-duty sustained (clean at 20 min, bare enclosure) and
full-dense sustained (onset ~10 min, stick enclosure)** — two enclosures,
two duty cycles, one consistent picture of a bang-bang controller with a
utilization-and-time-dependent charge.

## Cross-cutting practices

- **One process at a time per stick.** Persistent worker per runtime lane
  (Python 3.7 / 2020.3.2 for NCS1, Python 3.10 / 2022.3.1 for NCS2), never
  per-request processes; the MCP layer talks to workers over framed stdio.
- **Paired-gap method** for any latency claim: bench against a zero-compute
  gap model with the identical input shape so transfer/dispatch cancel. This
  is how "session/USB variance" was instrumented away (the earlier 9.8 ms VAD
  figure vs the 2.45 ms gap floor).
- **Soaks before claims**: 30-minute soaks with zero mismatches
  (38,100 inferences @ 21.14 inf/s gate soak; 107,104-request decision soak).
- **Digest-pinned manifests**: model, IR/blob, tokenizer, fixture hashes
  recorded per run — caught the v1/v2 attribution error and the fixture-writer
  bug.
- **Watchdog + replug recovery**: wide/memory-heavy graphs get their own
  physical slot with a parent watchdog; load-hangs can wedge the USB path
  (`reset_device.ps1` / `recover_f63b.ps1` patterns).
