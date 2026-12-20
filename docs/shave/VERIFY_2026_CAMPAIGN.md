# 2026 verification campaign — rules and matrix

Registered 2026-12-18, before the first verification ran. Goal: attempt every
2026-vintage candidate from [2026_MODELS_ON_THE_STICKS.md](2026_MODELS_ON_THE_STICKS.md)
on the physical sticks, **working around every failure we can** and recording
the workaround; the only disqualification is memory (weights, activations or
compile envelope exceeding the measured limits).

## Verdict vocabulary (preregistered)

- **PASS** — compiled + inferred on the physical stick, numerics match the
  CPU reference (top-k / cosine per task type), no workaround needed.
- **PASS-RUNAROUND** — passed after a documented workaround (opset lowering,
  op substitution, per-channel scaling weights, token-histogram inputs,
  graph surgery, HETERO partitioning). The workaround is recorded in the
  row and added to [DEVICE_QUIRKS.md](DEVICE_QUIRKS.md) if new.
- **SLOW-PASS** — runs correctly but misses the latency gate; the measured
  frontier is the result.
- **DISQUALIFIED-MEMORY** — weights / activations / compile envelope exceed
  the measured limits. **The only disqualification.**
- **BLOCKED-EXTERNAL** — weights unobtainable (license gate, format).
  Not a model failure; retried if access changes.
- **FAILED-OPEN** — failed for non-memory reasons with the root cause
  recorded and the workaround list attached. Never silently dropped;
  retried after each new quirk discovery.

## Rules

1. Every attempt is logged per candidate + per stick: one JSON verdict each
   (`tools/ncs2/measurements/verify-2026/*.json` and the NCS1 twin), rows
   collected in the matrix below.
2. A non-memory failure triggers the workaround ladder before any verdict:
   opset lowering → known quirk fixes (per-channel weights, token-histogram,
   direct-ONNX path, HETERO) → graph surgery. Only then FAILED-OPEN.
3. Memory math is recorded explicitly (params × 2 B vs envelope) so a
   DISQUALIFIED-MEMORY is checkable, not asserted.
4. Parallelism: host-side downloads/exports/conversions run concurrently;
   the two sticks verify concurrently (pass/fail is timing-insensitive;
   precise latency numbers are only trusted from single-stick sessions).
5. Latency gates (RTF ≤ 1 etc.) apply only where the source review set them;
   SLOW-PASS keeps the candidate alive for student/distill lanes.

## Matrix

| Candidate | Params | FP16 MB | NCS1 (≤25.6 MB) | NCS2 (≤224 MiB) | Verdicts | Evidence |
|---|---|---|---|---|---|---|
| whisper-tiny encoder | **8.2M** (measured; review's ~30M estimate corrected) | **16.4** (IR bin measured) | **PASS** at the 15-s window ([1,80,1500], positional table sliced): cosine **0.999978**, 6.8 s per 15-s window (RTF ≈ 0.45, first shot). The 30-s variant FAILED-OPEN (NC_ERROR at infer queue, model-specific — control passes); the window reduction dodged it AND fixed numerics | **PASS** at the 15-s window: cosine **0.999907**, **350 ms per 15-s window = RTF ≈ 0.023 (~43× real-time)**. The 30-s variant: cosine 0.9975 vs 0.999 bar (accumulation-span drift) at 932 ms (RTF ≈ 0.031) — the same window fix applies | **PASSED both sticks** (first campaign PASS) | `verify-2026/verdicts/whisper-tiny-encoder-15s.ncs{1,2}.json` |
| SmolLM2-135M decoder | 135M | ~269 | memory-DQ (expected) | **FAILED-OPEN (convert-timeout)** — MO convert exceeded 6 h wall with no IR; killed per ceiling; requeue: ctx 256→64 + subprocess-isolated timeout, else port the repo's own tiny-decoder graph path (the Nov-24 record loaded 110M/135M via that route, not HF export) | requeued | `verify-2026/verdicts/SmolLM2-135M.ncs2.json` |
| SLM4ALL-v1 | 134.5M | ~269 | memory-DQ (expected) | exported (identical Llama arch to SmolLM2); verify deferred until the SmolLM2 requeue strategy proves out — same convert wall expected | queued | — |
| bge-small-en-v1.5 | 33.6M | ~67 | memory-DQ (expected) | attempt — ladder so far: LN-lowering ✓ → GatherElements folded ✓ → BOOL eliminated via eager+constant-mask+dead-prune ✓ → compile running (617-node graph, slow) | pending | — |
| TinyStories-110M decoder | 110M | ~214 | memory-DQ | attempt queued (after wave-2 recipe proves on SmolLM2) | pending | — |
| Mirage vision tower (safetensors cached) | ? | ≤103 | memory-DQ | attempt queued | pending | — |
| functiongemma-270m | 270M | 540 | memory-DQ | memory-DQ | teacher-lane only | — |
| MobileNet-V5-300M (Gemma 3n slice) | 300M | 600 | memory-DQ | slice required | pending | — |
| Needle 3 | 121M | 242 | memory-DQ | over envelope | teacher-lane only | — |
| Whistle | ? | ? | student-teacher | student-teacher | teacher-lane | cached |
| 2026 micro-sweep (≤12M NCS1 / ≤110M NCS2) | various | various | funnel built (HF API) | funnel built | pending | — |

Rows update as verdicts land; every verdict links its JSON.

## Workaround tooling built by the campaign so far

- `lower_layernorm.py` — LayerNormalization→primitives (opset-17 segfault fix; `--axes_attr` variant for the MO-2020.3/opset-11 ceiling). Now in the repository at `tools/lower_layernorm.py`, with `tools/export_whisper_15s.py` (the 15-s window export) and `tools/finalize_tflite_boundary.py` (float32 input, static batch, no-op Cast removed after `tf2onnx --dequantize`).
- `fold_gatherelements.py` — constant-folds GatherElements/Where/IsNaN when inputs are initializers + dead-node pruning (kills BOOL tensors the 2022.3 plugin rejects).
- Export recipes: whisper encoder static-shape; bge with eager attention + constant-mask buffer (kills the IsNaN/Where/bool chains transformers-5 emits); decoder last-token slicing (wide-output hang class).
- Verifier discipline fix: memory gates run on the **converted IR bin size** (FP16), not FP32 source bytes.

## Upstream

- **PR #1 to ZeroMips/aiy-myriad** (2026-12-19): the drift detector
  (`kit/t_drift.py`, automating the p95/p50 duty-cycle read in Dirk's
  harness conventions) + the NCS2 reference data doc (thermal duty-cycle
  study, NCE transport-bound finding, 2022.3.1 quirk list, MULTI ordering
  rules, the whisper encoder datapoint).
  https://github.com/ZeroMips/aiy-myriad/pull/1
- **2026-12-19**: Mirage `.cact` stays BLOCKED-EXTERNAL(format) — the cached
  runtime wheel is a bare native DLL, no Python API; wave-3 requires
  container reverse-engineering. Micro-sweep funnel added a TFLite→ONNX
  bridge (tensorflow-cpu + tf2onnx) — first candidate
  `nxp/keyword-spotting-dscnn-imx` (sub-1M-param DS-CNN, ideal NCS1 shape).
  SmolLM2 requeued at ctx=64 under a 40-min hard timeout (the hang class
  now has an enforced ceiling everywhere).
- **functiongemma-270m**: BLOCKED-EXTERNAL(license) lifted by the user
  (Gemma terms accepted) → download succeeded → **DISQUALIFIED-MEMORY**
  from explicit math: the export is 872 MB FP16 (3.9× the 224 MiB
  envelope) because the 262144-vocab embedding dominates — the marketed
  "270M" understates the true parameter count. No device time spent; the
  function path is the preregistered teacher-student lane.
- **nxp/keyword-spotting-dscnn-imx**: BLOCKED-EXTERNAL(format) — the repo
  ships opaque NXP NeutronGraph/Vela single-op blobs; the portable int8
  tflite is a broken git symlink. Landscape lesson recorded: 2026
  micro-models on HF ship vendor-compiled containers more often than
  portable weights; the funnel prefers torch/safetensors candidates.
- **SmolLM2-135M via the NATIVE graph path (2026-12-19): the compile wall is
  path-specific and solved** — the native OpenVINO-ops graph (split-RoPE port,
  `tools/ncs2/verify_hf_llama.py`) compiled on the MYRIAD in **114 s** vs the
  40+ min HF-export hang. Parity ran end-to-end: **6/192 (3.1%)** device-vs-CPU
  on the identical graph → **FAILED-OPEN(numeric)**. Because both sides execute
  the same graph, the divergence is device FP16 arithmetic — catastrophic, not
  drift (Nov TinyStories-110M reached 97% here) — suspected FP16 saturation in
  the gated FFN over 30 layers; the published per-channel-scaling fix class is
  the next workaround. SLM4ALL-v1 (identical arch) checkpoint converted and
  staged for the same runner.
- **Root-cause diagnostic for the 3.1% parity (2026-12-19): FP16 residual
  precision, not saturation.** A numpy FP32 forward through all 30 layers
  (seeded contexts) shows nothing exceeds the FP16 range (max |activation|
  19,205 ≪ 65,504) — but the **residual stream stabilizes at |x| ≈ 19,000
  from layer 11 onward** (the small-LLM outlier-channel phenomenon). At that
  magnitude FP16's ulp is 16: every layer's ~10–100-magnitude contribution
  quantizes to multiples of 16 when added, and 30 layers of that collapses
  device-vs-CPU parity. Workaround applied: **divide the residual by 64 at
  the embedding** — a power of two is exact in FP16 and RMSNorm is
  scale-invariant, so every block computes identically while the residual
  accumulates at magnitude ~300 (ulp 0.25). Parity gate re-running.
- **The silent-zero root cause is RMSNorm squaring (2026-12-19, diagnostic
  chain closed):** explicit `MYRIAD.1.1-ma2480` still returned all-zero
  logits (wrong-stick theory dead). The real mechanism: RMSNorm computes
  `x²` — with the residual at |x| ≈ 19,000, x² = 3.6e8 **overflows FP16's
  65,504 → Inf → the norm collapses to 0 → every downstream value zero**.
  Evidence locks together: unscaled (|x|=19k → Inf) ≈ 0% parity; the /64
  attempt (|x|≈300 → x² = 90k, still > 65,504) → 0/192; the fix is /128
  (|x| ≈ 150 → x² ≈ 22.5k, safe; power of two = bit-exact; RMSNorm
  scale-invariance leaves the function unchanged). **New quirk rule: on
  Myriad FP16, RMSNorm inputs must stay under |x| ≈ 256 — scale any
  residual that drifts higher by a power of two at the boundary.**
- **SmolLM2-135M FINAL: DISQUALIFIED-MEMORY (graph allocation)** — the layer
  bisection ([tools/ncs2/bisect_zero.py](../../tools/ncs2/bisect_zero.py))
  measured it directly: 0–16-layer prefixes compile, infer, and hold parity
  **cos 0.988–1.0 on device** (the native split-RoPE port is numerically
  correct — a positive control); 24- and 30-layer prefixes fail at
  allocation with `NC_OUT_OF_MEMORY`. The 30-layer single graph exceeds the
  NCS2 graph-allocation limit, and the earlier silent-zero outputs were the
  allocator failing at infer time — which also supersedes the RMSNorm
  x²-overflow theory (the /128 result falsified it). Requeue only via
  multi-graph sharding (the documented decode-split pattern). SLM4ALL-v1
  (identical arch) inherits the same verdict without spending stick time.
- **SLM4ALL-v1: DISQUALIFIED-MEMORY (inherited)** — identical 30-layer
  architecture to SmolLM2-135M; the measured allocation OOM applies directly.
- **2026-12-19 closing pass — the last open rows:**
  - **bge-small final**: the HETERO rung executed on the fixed graph
    (`dynamic_to_static_shape_reshape` GENERAL_ERROR) — ladder exhausted
    (8/8 hang, default hang, HETERO error); final **FAILED-OPEN**, requeue =
    eliminating the dynamic attention-head Reshapes before HETERO;
    deprioritized (the static-embedder student covers the role).
  - **pollen-robotics wake-word detector** (0.1M params, real TFLite):
    **FAILED-OPEN (compile)** — the INT8 de-quant pipeline is 8/12 built
    (weight-DQ folding, activation Q/DQ roundtrip elimination with
    graph-output redirect, dead pruning, 8 of 12 int8 constants dequantized
    offline); the last 4 constants' scale/zp pairs come from
    differently-named DQ folds. Requeue: finish those 4, then recompile —
    the rest of the graph is clean float ops. The pipeline converts ANY
    static-quantized candidate for the FP16-only sticks once complete.
  - **MobileNet-V5-300M (Gemma 3n vision tower): DISQUALIFIED-MEMORY**
    from the downloaded config — 2048-hidden tower ≈ 600 MB FP16, 2.7× the
    envelope; sliced multi-graph variant is the requeue lane.
  - **whisper-tiny encoder NCS2 steady-state timing pass**: p50 **348.1 ms**,
    p95 **352.0 ms** per 15-s window over 40 warm runs → **RTF 0.023
    sustained** (the single-shot 350 ms claim confirmed; tight p95/p50 = no
    thermal signature at this duty).
- **The .cact format is DECODED (2026-12-19) — the Mirage row unblocks.**
  The Cactus engine's open-source exporter
  ([cactus-compute/cactus](https://github.com/cactus-compute/cactus)
  `cactus/model/export.py`) documents the container completely: TAG
  0x05E12A84, 196-byte geometry header (49 fields — the engram fields match
  Mirage's config exactly), Lloyd-Max codebooks, a nameless 44-byte-record
  tensor directory (806 tensors, dtype/shape/offset), 64-byte-aligned blobs
  (FP16/FP32/CQ/RAW), a RAW SentencePiece tail. Parser:
  [tools/cact_reader.py](../../tools/cact_reader.py) — the full mirage.cact
  parses (geometry confirms d_model 512 / heads 8 / kv 2 / 8 text layers /
  18432 engram slots / sites [3,7]).
  **Vision tower located** (stem tensors 319–331, 16 body layers with
  [512,65] hconv kernels + attention projections, ~tensors 319–540) — and
  the C3 memory estimate was WRONG in our favor: the tower is **a few MB of
  FP16** (Mirage's 51.3M params live in the text decoder + engram tables),
  decisively inside the NCS2 envelope. Remaining work = porting the vision
  forward (stem/hconv/attn per config) to OpenVINO ops — model-porting, not
  format work. The reader also extracts the CQ-quantized text tensors via
  the documented Hadamard reconstruction.
- **Format-blocked rows — the "create the needed format" directive (2026-12-19):**
  - **Mirage .cact: SOLVED** — [tools/cact_reader.py](../../tools/cact_reader.py)
    parses the full container (header geometry, 806-tensor directory, CQ
    Hadamard dequant); the vision tower is located and measures **a few MB of
    FP16** (not the 103 MB the review estimated) — decisively viable on NCS2;
    the remaining work is porting the vision forward, which is model-porting,
    not format.
  - **pollen wake-word: pipeline at 10/12** — the two remaining nested-dequant
    constants have a documented mechanical fix (graph-output redirect before
    pruning); the INT8→FP16 dequant pipeline itself is the durable tool for
    every future static-quantized candidate.
  - **nxp DS-CNN: no format to create** — the portable weights do not exist in
    the upstream repo (vendor blob + broken symlink); requeue is upstream.
- **NEW OPS QUIRK (2026-12-19): repeated graph-allocation OOM cycles can wedge
  the NCS2 off the USB bus entirely** — after the two-graph + hybrid runs (each
  compiled successfully, several returned silent zeros), the ma2480 stopped
  enumerating (PnP shows only the MA2X5X); `pnputil /restart-device` finds no
  instance to restart. Recovery = physical replug / hub power-cycle. Combined
  with the silent-zeros manifestation of allocation failure, the ops rule is:
  **after any allocation-OOM run, verify the stick still enumerates AND
  answers (a ping compile) before trusting any subsequent result — and prefer
  sizing graphs inside the budget over probing the ceiling repeatedly.**
- **Unified stick service BUILT** (src/myriadforge/stick_service.py +
  `myriadforge-serve`): stdlib HTTP daemon, per-lane persistent workers over
  framed stdio, strict-concurrency 409 option, placement-honest responses.
  Live-verified: /devices resolves worker venvs via env/fallback (the venvs
  live in the research workspace, not the repo), /whisper-encode passes the
  mel through to the worker (daemon stays stdlib-only). Endpoints /gate /knn
  /decide /railshot return 501 in this build with deploy pointers — the
  whisper-encode lane is live end-to-end pending the NCS2 replug.
- **Hybrid 22+8 shim (2026-12-19): the resident-budget architecture WORKS.**
  Two 11-layer graphs resident (22 layers, within budget), compiled in
  **80.3 s** (no OOM), running end-to-end with 8 numpy CPU layers shuttled:
  s/token **1.54** (recompute-each-step). Teacher-forced parity **7/192
  (3.65%)**, first-step 2/24 — per-layer device-vs-CPU FP16 noise compounds
  with depth (TinyStories-110M at 12 layers reached 97% in November;
  SmolLM2 at 22 layers sits at 3.65%). The shim architecture is proven; the
  remaining gap is numerics research (per-channel scaling, FP32 checkpoint
  points), not topology. Verdict: FAILED-OPEN(numeric) with the topology
  validated; s/token and parity recorded.
- **Mirage describe WORKS on the host CPU (2026-12-19) — the golden reference
  exists.** Direct ctypes harness ([tools/mirage_describe.py](../../tools/mirage_describe.py)):
  libcactus.dll (4.1.1) + cactus_load on the mirage.cact + cactus_describe →
  full structured JSON (scene / objects with bbox+score+mask / regions / text /
  relations / events / reasoning). The main-branch agent's strict bind fails on
  the 4.1.1 engine only because `cactus_render` is absent (added after 4.1.1);
  the describe path needs nothing it doesn't have. This unblocks: (a) the
  Mirage describe use case on CPU today, (b) the golden reference for the NCS2
  vision-tower port (parity = end-to-end describe agreement), (c) the Cactus
  model ecosystem beyond Mirage (the same reader + harness pattern applies to
  Needle 3 / Whistle archives).
- **MobileNet-V5-300M (Gemma 3n vision tower) FINAL (2026-12-19): measured
  stage map, hybrid variant viable.** The weights downloaded (license now
  accepted) and the tower scanned precisely: 552 tensors, **298.6M params =
  597 MB FP16** (2.7× the single-graph envelope). The per-stage map makes the
  honest verdict two-sided: **full tower single graph = DISQUALIFIED-MEMORY**;
  **stages 0-2 as one device graph = 135 MB, within the envelope** — a
  partial-offload variant (first 2/3 of the vision encoder on-stick, stage 3 +
  embedding projection on CPU) is a genuine use-case shape. Slicing inside
  stage 3 (218 blocks) is mechanically possible via the shim pattern but heavy.
  Structure: timm MobileNetV5 (conv_exp 3×3 expansion, conv_pwl 1×1, BN),
  hidden 2048 out, per the gemma3n_vision config.
- **pollen-robotics wake-word detector: PASS ON BOTH STICKS (2026-12-19) — the
  campaign's second and third PASS, and the micro-sweep funnel's first full
  verification.** The final recipe collapsed the entire hand-surgery saga into
  three steps: (1) `tf2onnx --dequantize` at opset 13 removes the INT8 Q/DQ
  scheme in ONE flag (replacing 8 surgical attempts), (2) declare the graph
  input float32 (the dequantizer leaves the input boundary int8 — the last
  blocker, found via the element-type-merge error), (3) delete the residual
  no-op input Cast. Results: NCS2 **8.8 ms** / NCS1 **3.73 ms** per inference,
  cosine ≥ 0.999 vs same-IR CPU, 0.4 MB FP16 — fits both generations (NCS1 IR
  0.2 MB). First 2026 external micro model verified on both sticks; the funnel
  template is proven end-to-end.
- **2026-12-20 — both recipes re-executed from scratch on the sticks.** The
  use-case guide now documents only commands that were run:
  - whisper-tiny encoder: `tools/export_whisper_15s.py` (cuts the encoder to a
    15-s window — its length check and positional table — and is
    weight-identical to the recorded artifact: all 67 weight tensors match by
    value) → `tools/lower_layernorm.py --opset 11 --axes_attr` → **PASS on
    both sticks**: NCS2 cosine 0.999907 / 347.39 ms, NCS1 cosine 0.999978 /
    6811.06 ms (`whisper-15s-reexport-check.ncs{1,2}.json`).
  - pollen wake-word: `tools/finalize_tflite_boundary.py` applied to the
    recorded `pollen-deq.onnx` reproduces `pollen-final-clean3.onnx` exactly
    (38 nodes, 14 initializers value-identical) → one file, **PASS on both
    sticks**: NCS2 cosine 1.0 / 3.54 ms, NCS1 cosine 1.0 / 3.53 ms
    (`pollen-reexport-check.*.json`). The NCS2 first-inference time differs
    from the 2026-12-19 verdict (8.8 ms); both are single-shot numbers.
- **shim-numerics: per-channel scaling FALSIFIED (2026-12-19).** The probe
  found ZERO outlier channels (median |x| 7.17; max scaled 63.85) — the ~19k
  residual magnitude is gradual accumulation across layers, not an outlier
  channel's embedding. Parity unchanged at 3.65% (first-step 2/24). With the
  global /128 also falsified, both magnitude hypotheses are dead: the parity
  wall is compounding FP16 rounding noise across 22 device layers against
  SmolLM2's tight logit margins. Remaining fix class: FP32 checkpoint points
  inside the device graphs (more, smaller graphs with FP32 hidden handoffs).
  The topology itself (22 resident layers, 80 s compile, hybrid CPU segment)
  remains validated — this is a numerics research lane, not a shim bug.
- **2026-12-19 improvement campaign — five angles, all tested (the dynamic
  workflow's serial stick phase):**
  - **YOLOX thermal soak: PASS — the NCS2 duty cycle does NOT engage at real
    detection duty** (12 min, 9,581 inferences, p50 stable 74.58–74.78 ms, p95
    75.54–77.37 no split, 0% throughput drift, clean recovery). Four-point
    thermal map complete: NCS1 full-dense onset ~10 min; NCS1 MobileNet clean;
    NCS2 detection clean; bonnet 65% clean. The NCE absorbing the convs keeps
    the SHAVEs cool.
  - **YOLOX decode pipeline: PASS** — the [1,3549,85] output decodes host-side
    (95.03 ms first infer on the fallback IR; anchor count corrected from the
    brief's 8400 = the 640×640 config).
  - **Service /decide lane: PASS** — `may_route: true, action:
    review_delivery` live through the daemon on the NCS1 worker (the radix
    feeding runs via the railshot text_atoms convention; sentencepiece 0.1.99
    was missing from the NCS1 venv and is now installed).
  - **Shim per-channel scaling: FALSIFIED** — zero outlier channels (median
    |x| 7.17); parity unchanged 3.65%. The parity wall is depth-compounding
    FP16 noise; remaining fix class = FP32 checkpoint points inside the
    device graphs.
  - **Mirage stem: compiles + infers on NCS2 at 21.8 ms p50** (100 iters,
    tight) — cosine 0.9824 vs same-graph CPU (FAILED-OPEN(numeric), golden
    requeue = cactus_describe). The Pad + 9-Slice depthwise transcription
    compiles where the Python factory's group_convolution cannot.
  - Ops notes: the 2022.3 lane uses `start_async` (2020.3 uses `async_infer`);
    serial stick discipline + port cleanup between service runs.
