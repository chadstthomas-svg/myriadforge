# Preregistration — routing head for industry workflows

Registered 2026-12-18, before any router retraining. Companion to the
Rack Lab industry replay (`labs/racklab/industry_replay.py`, frozen 88 fit /
22 selection / 66 evaluation split) and the measured deployment finding:
the combined pipeline proposed in only 7/33 eligible cases while **22/26
misses already had retrieval right** — routing, not retrieval, is the gap.

## Hypothesis (falsifiable)

**H1:** a routing head conditioned on retrieval evidence (query embedding +
top-k catalog hits + workflow descriptors) raises the frozen-split
end-to-end proposal rate (eligible cases where the pipeline proposes the
operator-selected policy with required identifiers) by **≥ 50 % relative
over a same-split keyword-routing baseline**, with:

- zero regression on the community-guide acceptance (≥ 10/15 accepted as
  today, since retrieval itself must not change);
- zero false proposals on the hold-override cases (holds always win).

## Frozen evaluation protocol

- **Split:** the existing frozen 88/22/66 split — the 66 evaluation cases are
  touched exactly once, after the router is selected on the 22 selection
  cases. No evaluation-set access during development.
- **Baseline:** the current keyword router, re-measured fresh in the same
  session by `industry_replay.py replay` (never the historical numbers).
- **Scorer:** the replay's existing proposed/held/approved states per case;
  the pinning rule is unchanged (agreement with operator-selected policy +
  required identifier + matching evidence + approval).
- **Device evidence:** the router is a CPU/host component in the current
  deployment shape; any claim of moving it on-stick is a separate lane with
  its own preregistration. This lane's claim is routing quality only.

## Gates (all must pass)

1. Baseline re-measured on the frozen split and recorded before training.
2. Selection-split improvement replicates the direction (≥ +40 % relative on
   the 22 selection cases) before the evaluation split is opened.
3. Evaluation-split proposal rate ≥ +50 % relative vs the fresh baseline.
4. Retrieval regression guard: community-guide acceptance ≥ 10/15;
   owner-report benchmark IDs unchanged.

## Kill criteria

- Fresh decomposition of the frozen split shows routing is NOT the dominant
  miss class (i.e. the 22/26 pattern does not reproduce) → **kill the lane**
  and record what the actual dominant miss class is.
- Selection-split lift < +40 % after two training iterations → **kill.**
- Any regression in retrieval acceptance → **revert router, keep retrieval
  frozen; kill the joint claim.**

## Outcome publication

Pass or fail, the replay report and the miss-class decomposition land in the
Rack Lab results and [SUITES.md](../../labs/SUITES.md) rows are updated; a
fail is recorded in [FAILURES.md](FAILURES.md).
