# Preregistration — BreakShot specificity (closing the Silero gap on device)

Registered 2026-12-18, before any candidate is trained. Companion to the
measured state in [SUITES.md](../../labs/SUITES.md) and the failure record in
[FAILURES.md](FAILURES.md): native v7 stream detects 1,130/1,236 events with
63 false wakes on the VoxConverse shard (CPU Silero comparator: 44–51) and
411/561 with 93 false wakes on DESED (CPU Silero: 474/561 with 51).

## Hypothesis (falsifiable)

**H1:** staying strictly inside the v7 architecture (threshold calibration +
negative-focused training on source-disjoint indoor audio — **no new
recurrent/scan graph forms**), the native stream reaches **≤ 45 false wakes**
on the frozen VoxConverse shard (from 63, ≥ 29 % cut) while detecting
**≥ 1,122 speech events** (from 1,130; ≤ 8 lost), and **≤ 75 false wakes at
≥ 400 events** on the frozen DESED set (from 93).

Rationale for the architecture freeze: every scan-form departure measured so
far has failed on device (adaptive recurrence: 512 false wakes, root-caused
grouped-scan miscompiles; Mini-4: 384 false wakes, specificity open). This
lane tests whether *calibration and negatives* — not architecture — close the
gap.

## Frozen evaluation protocol

- **Eval sets:** the existing frozen VoxConverse shard (22 intact recordings,
  4.60 h speech / 30.94 min annotated non-speech) and DESED 464-clip set —
  unchanged from the v7 evidence; the 130 disjoint development recordings and
  the indoor development clips are the only training/calibration data.
- **Calibration:** threshold selected on development audio only; the fixed
  0.9 default remains a reported operating point.
- **Scorer:** the existing event/false-wake counters (identical definition
  to the v7 and 512 ms stream reports); PCM-to-posterior p95 re-measured per
  candidate; CPU Silero comparator re-run in the same session.
- **Device:** every claim on the physical ma2450 via the NCS1 lane; CPU-only
  results labeled as such, per repo rules.

## Gates (all must pass)

1. VoxConverse: ≤ 45 false wakes and ≥ 1,122 events (frozen shard).
2. DESED: ≤ 75 false wakes and ≥ 400 events (frozen set).
3. Latency: PCM-to-posterior p95 ≤ 8 ms per block (v7 stream's 6.79 ms is the
   bar to stay under, +1 ms tolerance).
4. No grouped-convolution shift forms wider than 2 in any candidate graph
   (the falsified device class — rejected at design review, not at eval).

## Kill criteria

- Calibration sweep alone cannot beat 55 false wakes on VoxConverse without
  losing > 12 events → negative-focused training proceeds; if that also
  misses gate 1 → **kill the lane** and record the specificity frontier:
  the native gap to CPU Silero is a model-capacity limit at this weight
  budget, not a calibration problem.
- Any candidate needing wider-than-2 grouped scans → **rejected at design
  review** (do not spend device time).

## Outcome publication

Results land as a SUITES.md row update (v8-class stream or a documented
frontier); a fail is recorded in [FAILURES.md](FAILURES.md) with the same
numbers as a pass.
