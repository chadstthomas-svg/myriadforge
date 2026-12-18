# Preregistration — dense-conv gate redesign (NCS1)

Registered 2026-12-18, before any variant was probed or trained. Companion to
the measured ceiling analysis in
[RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md](../RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md)
(dense 3×3 conv sustains 31–50.6 GFLOPS on ma2450; MobileNetV2's depthwise/1×1
structure drags the mix to 14.4 GFLOPS = 10–18 % of peak).

## Hypothesis (falsifiable)

**H1:** a gate with the same decision boundary as the shipped MobileNetV2-7
gate, restructured to favor dense 3×3 convolutions (no depthwise, minimal 1×1
path), sustains **≥ 1.5× the MobileNetV2-7 sync throughput** on ma2450, with
matched decision behavior.

Secondary: async-2 throughput ≥ 1.2× MobileNetV2-7 async-2 measured in the
same session (the pipelining shim's +48 % is already banked and must compose).

## Frozen evaluation protocol

- **Control:** MobileNetV2-7 (opset 7, FP16 IR) measured same-session, same
  USB port, same host state — never the historical 15.7/23.2 inf/s figures.
- **Fixtures:** the frozen gate calibration fixture IDs
  (`tools/ncs1/calibration.json` + the frozen gate fixture set in the research
  workspace); no new fixtures are added after training starts.
- **Scorer:** top-3 index agreement vs CPU (OpenVINO CPU plugin on the same
  IR), 300 seeded inputs, paired-report format identical to prior gate evals.
- **Throughput metric:** sync p50-based inf/s over 100 warmed batch-one
  requests; async via the shim's 2-request pipeline; report both with the
  paired-gap floor of the session.

## Gates (all must pass)

1. **Compute headroom (pre-training, seeded weights):** candidate graph's
   paired-gap compute ≥ 20 GFLOPS (≥ 1.4× MobileNetV2's 14.4). No training
   compute is spent below this line.
2. **Decision parity:** top-3 agreement ≥ 99 % vs CPU on the frozen fixture
   set (same threshold as the shipped gate).
3. **Throughput:** sync ≥ 1.5× same-session MobileNetV2-7 control; async-2 ≥
   1.2× same-session control.
4. **Honesty rows:** CPU comparator (same graph on OpenVINO CPU) reported
   alongside; any hybrid placement counted separately per repo rules.

## Kill criteria

- Candidate compute < 20 GFLOPS in paired-gap probes → **kill before training.**
- Trained accuracy drop > 2 points vs shipped gate on the frozen set → **kill.**
- Device decision agreement < 99 % → **kill** (FP16-saturation check first —
  init ranges must be scaled for on-device accumulators, a documented quirk).
- Sync gain < 1.5× after two architecture iterations → **kill the lane** and
  record the frontier: the 1×1/depthwise tax may be irreducible at equal
  accuracy.

## Planned budget

Two architecture iterations maximum. Iteration 1: dense 3×3 stem + two dense
blocks + GAP head, width-scaled to ≈ MobileNetV2-7's weight budget (≤ 6.7 MB
FP16). Iteration 2 (only if 1 passes compute but misses accuracy): width +
stem-stride rebalance.

## Outcome publication

Regardless of direction, results (paired-gap JSONs, throughput table, decision
parity) land in `results/` + a SUITES.md row update; a fail updates
[FAILURES.md](FAILURES.md) with the same rigor as a pass.

## Result — gate 1 (2026-12-18, same-day as registration)

Paired-gap probe on ma2450 (gap floor 4.04 ms, [measurements](../../tools/ncs1/measurements/dense-gate/paired_gap_probe.json)):

| Graph | Net p50 | Compute p50 | Effective rate |
|---|---|---|---|
| MobileNetV2-7 control | 46.54 ms | 42.5 ms | ~14.1 GFLOPS |
| **d2-dense-small** (0.342 GFLOP) | **13.37 ms** | **9.33 ms** | **~36.7 GFLOPS** |
| d1-dense-mid (1.756 GFLOP) | 46.35 ms | 42.31 ms | 41.5 GFLOPS |
| d3-dense-shallow (1.565 GFLOP) | 37.97 ms | 33.93 ms | 46.1 GFLOPS |

**Gate 1 PASSED**: d2-dense-small sustains ~36.7 GFLOPS (≥ 20 required), and its
net p50 is **3.48× the same-session control** — above the 1.5× throughput gate
at the probe stage, with half the control's FLOP budget. The dense-band
prediction (31–50.6 GFLOPS) is reproduced by purpose-built graphs. Training
(gates 2–3: top-3 agreement ≥ 99 % + throughput on trained weights) is next.

Two toolchain quirks were discovered building these variants: MO 2020.3
ignores opset-7 Gemm `transB=1` (pre-transpose the head), and it cannot
propagate `ReduceMean(keepdims=0)` into Gemm (use Reshape). Both are recorded
in [DEVICE_QUIRKS.md](DEVICE_QUIRKS.md).
