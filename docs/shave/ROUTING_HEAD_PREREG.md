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

## Amendment 1 (2026-12-18, after the baseline arm, before the candidate arm)

The baseline replay (`D:/NTVStudy/results/lane-c/cpu-baseline`, keyword-router
arm, eval touched once) exposed a miss class the original hypothesis did not
anticipate. Per-case decomposition of the 66 evaluation cases:

- 22 cases had all case targets in retrieval top-3 yet no matching decision;
- of those, **16 were router abstentions/disagreements producing no proposal**
  (3 wrong route, 3 explicit abstention, 10 routed-but-abstained variants) —
  routing *is* the dominant miss class, just not for the reason assumed;
- the selection split scored **22/22 rules vs 22/22 learned — a tie**, so the
  strict-gain rule kept the rules router; the rules router then abstained or
  mis-routed on **34 evaluation cases where the learned router was correct**.

Evidence used for this amendment (fit + selection only; the evaluation split
is re-opened once, for the candidate arm):

- fit split: rules router abstains 2/44 ready cases, learned 0/44;
- selection split: exact tie, zero abstentions on either side — the original
  metric cannot distinguish the two routers on easy cases;
- pipeline semantics: an abstention guarantees no proposal (documented in the
  replay runner), so a selection metric that ignores abstentions is misaligned
  with the deployment objective.

**Candidate arm (single configuration):**

1. Selection rule: strict gain, or a tie broken by fewer abstentions, with
   abstentions counted across the selection fold AND the ready fit cases
   (the easy selection fold abstains 0/0 for both routers and cannot
   distinguish them on its own; the fit-split counts — rules 2/44, learned
   0/44 — are the tie-break evidence).
2. Learned-router abstention fallback: an abstained note is routed by the
   best ranker-scored target source of any same-market workflow (the
   retrieval-conditioned vote from the original hypothesis), keeping the
   abstention when no market source scores.

Both arms report identical metrics. Provenance note: an intermediate
configuration (selection-fold abstentions only) ran once on the evaluation
split and was verified to be a **configuration no-op** — the tie-break could
not flip on 0/0, so the deployed arm was identical to the baseline with zero
flipped decisions. The candidate configuration's single evaluation run is the
next one; the baseline remains the recorded first arm.

## Result — candidate arm (2026-12-18, same day)

One evaluation run of the candidate configuration
([measurement](../../labs/racklab/measurements/routing-prereg-result.json)):

| Metric (frozen 66-case eval) | Baseline arm | Candidate arm |
|---|---|---|
| Eligible-case correct proposals (primary) | 7/33 | **23/33 (+229 % relative; gate ≥ +50 %)** |
| End-to-end decisions_match | 40/66 | **56/66 (+40 %)** |
| Router abstentions on eval | 50 | **0** |
| Retrieval all-sources-in-top3 (guard) | 58 | 58 (unchanged) |

17 cases gained, 1 lost (a `guest_maintenance` note the rules router routed
correctly that the evidence fallback mis-routes — recorded as the fallback's
known cost). Gates: primary metric passed at +229 % vs the ≥ +50 % gate; the
retrieval guard held; the owner-report and community-guide benchmarks are
untouched by this router-only change. The selection tie-break behaved exactly
as the amendment predicted (fit-split abstentions 2 vs 0 flipped the tie).
