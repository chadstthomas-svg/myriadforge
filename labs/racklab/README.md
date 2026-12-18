# Rack Lab launch workbench

This workbench supports Rack Lab's primary model development and the separate, versioned joint NCS1 acceptance check for BankShot Search and BreakShot Listen. The local runners use research artifacts and are development interfaces.

## Primary models and compatibility builds

Choose the primary build on task quality, runtime needs, and the target business workflow. Compare viable modern backends on the same independently labeled cases. For an older-hardware build, start from the selected primary model and test quantization, distillation, or a smaller architecture. Record the accuracy delta, artifact size, latency, and host/device placement separately. An end-to-end NCS1 claim requires physical device evidence for every learned stage. The existing NCS1 acceptance spec applies to that claim.

### Business workflow pilots

`workflow-cases.json` defines three authored scenarios that reuse the existing review policies and search catalogs. `workflow_replay.py RESEARCH_ROOT OUTPUT` runs them on CPU through all five model families. It preserves the expected reference, proposed action, approved and held states, restart and retry results, generated readout, and observed wake events. Audio checks cover synthesized speech, licensed ambient sound, and a 0 dB mix.

| Model | Primary quality evidence to collect next | Compatibility comparison |
| --- | --- | --- |
| MagicEightBall | Independently reviewed business policies and cases with missing information, conflicting approvals, and overrides | Exact output and action parity, including vetoes and long inputs |
| BankShot | Real de-identified queries paired with authoritative documents, including ambiguous and catalog-absent cases | Rank agreement, relevance, full-query latency, and index footprint |
| CueBall | Business vocabulary, product names, abbreviations, dates, and natural recordings for pronunciation and intelligibility review | Pronunciation errors, time to first audio, real-time factor, and memory |
| BreakShot | Labeled speech and quiet intervals from new sites, microphones, and noise conditions | Event recall, false wakes per hour, onset delay, and state parity |
| RailShot | Event traces with duplicates, gaps, late holds, long records, and restart recovery | Intent parity across journal recovery and measured throughput |

Group future evaluation data by site, recording session, policy revision, or source family before splitting. Freeze inputs and expected outputs before benchmarking. The pilot replays exercise known capabilities in new settings and provide development examples.

### Automotive, facilities, and retail packs

`industry-packs.json` lists eleven workflows with pinned reference URLs, authored operators' notes, required identifiers, and prompts for handoff audio. Use the industry runner to create a frozen development pilot, train the compact comparison heads, and replay the selected CPU profiles.

```powershell
python labs/racklab/industry_replay.py prepare labs/racklab/industry-packs.json output/frozen
python labs/racklab/industry_replay.py replay output/frozen output/cpu
python labs/racklab/industry_replay.py audio D:/models/ncs-shave-research output/cpu
```

The initial split contains 88 fit cases, 22 selection cases, and 66 evaluation cases. Both variants of each authored scenario stay in the same split. Reference documents are available to the retrieval index in every split. The replay compiles separate MagicEightBall policy banks and exercises them through RailShot restarts. The router can suggest a workflow, and the pilot requires agreement with the operator-selected policy plus the required identifier, matching evidence, and approval before emitting a review proposal. Holds override approval.

The report includes keyword and fitted route predictions, an INT8 weight comparison, lexical and fitted reference rankings, and the proposed handoff. The adapter-selection rule uses only the selection split. The audio command adds CueBall recordings and BreakShot checks for synthetic speech, ambient only, and 0 dB mixes. Open `output/cpu/index.html` for the gallery. These authored cases support development diagnosis. Independent site and equipment validation for the new packs remains future work.

## Run the local models

From the MyriadForge checkout, use modern Python with NumPy, SciPy and ONNX Runtime for CPU. For NCS1 use the installed legacy Python and OpenVINO 2020.3.2. Set the BankShot legacy SciPy path as in the existing owner-report replay. Use one process at a time on the stick.

```powershell
$research = 'D:/models/ncs-shave-research'
$bank = "$research/racklab-industry/BankShot-Search/public-corpus-v1"
$vad = "$research/breakshot-holdout"
python labs/racklab/bankshot.py $bank dealership "" --vehicle 2006 HONDA RIDGELINE --backend cpu
python labs/racklab/breakshot.py $vad recording.wav --backend cpu
python labs/racklab/acceptance.py "$research/racklab-launch"
```

BankShot returns source-linked hits, a catalog digest, and the selected path. Explicit vehicle fields use the verified catalog scope. Prose uses the existing on-device semantic scorer and one reranker. The current confidence policy covers structured identifiers, missing inputs and catalog scope. Calibrating abstention for ambiguous prose is remaining release work.

BreakShot uses verified 16- and 32-frame graphs with one block of waveform lookback and deterministic host framing. The streaming API accepts arbitrary mono PCM16 chunks at 16 kHz. A wake includes both an estimated start sample and the number of samples available when it was emitted. A completed interval has exclusive end coordinates. Flush returns pending events and closes the stream. Reset clears input context and starts a new sample timeline.

## Run the development comparisons

- `bankshot_audit.py` counts top-ten hits, missing candidates, and rank misses on the existing owner, interpretation-letter, and recorder support cohorts. Use `--cohort`, `--glossary`, and `--guide-spread` to repeat the controlled ablations. These cohorts were used during development.
- `bankshot_field_replay.py` takes the catalog, the scoped ranker directory, the Field Notes case manifest, and a new output JSON path. Select `--backend cpu` or `--backend ncs1`. Use `break-room-space/bankshot/cases.json` and `racklab-launch/vehicle-residual` under the research root to repeat the staged examples. The reports preserve the returned hits and seven warm text-to-result timings per case. The clips illustrate the workplaces. Only the typed notes and vehicle fields enter the model. These five examples sit outside launch acceptance.
- `breakshot_controls.py collect` makes matched-prior probe packets and computes FP32 and rounded-operand controls. `device` replays them through the original stick. It compares the fused graph, the separate device encoder and head, and the same native head with clean reference acoustic features.
- `breakshot_replay.py --backend ncs1` records intervals, emitted wakes and block processing time. Use modern Python with `--score-input` to join that trace to a pinned annotation manifest. CPU replay uses `--backend cpu`. Calculate onset latency on detections and report the number of misses separately.

The initial device reports live at `D:/models/ncs-shave-research/racklab-launch`. The 2015-2019 NHTSA source screen is under `source-screen/dealer`. Screened source material is input to cohort assembly. Keep it isolated from model selection.

### BankShot scoped search and section rerankers

Scoped retrieval applies the domain or vehicle scope before the lexical shortlist cutoff. Known OSHA abbreviations expand at word boundaries. The verified vehicle graph keeps its trained feature order. The section rerankers add evidence from short spans of matching terms and run with the same source-linked result format.

The development runners share `bankshot_trials.py prepare`, which canonicalizes Frigate sections to guide IDs and keeps connected source groups in the same fold. Use `replay` with `--ranking incumbent|scoped|fusion|lexical|semantic`. Use `expand` to build document-only expansion postings from fit cases and `--guide-cap 2` to measure guide diversity. Compare reports with `compare CONTROL TRIAL`. The CPU references in `bankshot_references.py` run SQLite FTS5, BGE-small and FTS5 with MiniLM reranking. The two transformer references load their pinned revisions from the local Hugging Face cache.

`bankshot_distill.py` fits manufacturing and store-security section heads using fit-fold MiniLM scores and selects them on separate source groups. Compile each selected `model.onnx` with the legacy Model Optimizer in FP16 and save `ir/build.json` with the ONNX, XML and BIN digests. Use `--residuals DIRECTORY` and the existing `--dealership-ranker DIRECTORY` for the measured combined candidate. The **481-parameter** heads each have a 3,098-byte ONNX and 1,004-byte IR weights file. Those figures cover each new head. The scorer, lexical index and catalog are counted separately.

On the matched development selection fold, the combined native candidate found 147/151 dealership, 25/25 manufacturing and 23/24 store-security targets in the top ten. The incumbent found 147/151, 24/25 and 21/24. Candidate full-query p95 was 26.86 ms, 15.30 ms and 13.45 ms respectively. The grouped intervals against the incumbent still include zero in every vertical. Guide caps traded early ranks for top-ten coverage. The expanded profile exceeded the dealership latency limit.

`bankshot_cohort.py intake` counts reviewed sources before seal. `calibrate` selects overlap and gap thresholds on the calibration fold and writes their operating points and the ranking profile digest. The current thresholds failed development selection and the runner refuses to enable them. Development reports, the section graphs and additional independently reviewed Frigate source links are under `racklab-launch/bankshot-vnext`.

## Freeze and evaluate release evidence

Create separate `bankshot` and `breakshot` evidence folders. Each design JSON gives the model name and a `roles` map of arrays of relative file paths. Freeze the ONNX and IR artifacts, deployment frontend and judge, controls, selection settings, fixed contract cases, holdout manifests, and independence audit. BankShot also pins the catalog and tokenizer. BreakShot also pins the audio and records `state_design` and a `primary_improvement` of `event_recall` or `mixed_wakes` for each vertical. Use `freeze.py DIRECTORY DESIGN` before inference. It refuses to overwrite a freeze.

For BankShot, `bankshot_release.py audit CATALOG DEVELOPMENT HOLDOUT` checks cohort counts, catalog membership, and exact query and source-group separation before sealing. The frozen selection JSON names the relative `catalog_root`, the prior `development` manifest and three `lanes` named `candidate`, `incumbent`, and `cpu`. Lane settings use the corresponding `open_search` options and evidence-relative paths. Contract JSONL rows carry `expected_status` and ordered `expected_ids`. After sealing, use `replay DIRECTORY OUTPUT --lane LANE` and `score DIRECTORY OUTPUT CANDIDATE INCUMBENT CPU`. The candidate replay can record an error-free soak with `--soak-seconds 7200`. USB recovery and the clean-download replay are recorded with their actual device and distribution evidence.

`metrics.py bankshot|breakshot MATCHED_INPUT.json` consumes an object with case labels and per-case comparison lanes. BankShot uses candidate, incumbent and CPU rankings with exact case IDs. BreakShot uses candidate, v7 and Silero totals from the same recording IDs, including the candidate's block and emitted-onset timings. Paired intervals resample source groups with a fixed seed. The quiet-hour upper bound is the exact one-sided Poisson bound.

Record the resulting vertical metrics in `results.json`, plus the freeze digest, identified device and learned-stage placement, fixed-contract results per backend and vertical, timing pass count, soak results, USB recovery, rolling BreakShot parity and distribution checks. Preserve the raw measurements. `acceptance.py` exits with status 1 when any product, vertical, or distribution gate is missing or fails. Development smoke tests and source screens must stay outside the sealed evidence folders.

Stage private artifacts after candidate acceptance. Perform clean-download checks before switching either model to public. The check script never changes Hub visibility.

## Verified development results

| Replay | Evidence |
| --- | --- |
| BankShot, 746 owner reports | Scoped prose ranking found 676 top-ten targets and 402 first results. The correct result was already in the candidate union for 69 of the 70 top-ten misses. Text-to-result p95 was 22.64 ms. |
| BankShot, 15 recorder-support questions | Giving each guide one semantic candidate moved Hit@10 from 9 to 10. MRR@10 fell from 0.3595 to 0.3528, so the spread option stays experimental. |
| BankShot, 17 OSHA topics | Source-backed abbreviation expansion preserved 13 top-ten hits, 12 first results and 0.7255 MRR@10 in the new domain-scoped runner. |
| BreakShot, 448 matched-prior NCS1 blocks | On the worst block, fused state error was 0.164. Rounded FP32 control error was 0.0082. The native recurrent head with reference acoustic features had 0.0011 state error. Composing the same head with the native acoustic encoder reproduced the deviation. |
| BreakShot, 464 annotated DESED clips | The 256 ms schedule used the same learned weights and detected the same 411/561 events with 93 false wakes. Emitted-onset p95 improved from 1,021 ms to 816 ms in separate runs on the same recordings. |
| BreakShot, short schedule parity | NCS1 matched 7,303/7,304 threshold decisions with FP32 over 24 recordings. Absolute posterior error was 0.00180 p95. |

The short schedule compiles 8- and 24-frame graphs from the verified v7 source and reuses the existing 16-frame graph. It keeps 512 ms of waveform history after warm-up. Use `breakshot_shape.py` to export the two variants and pass `--frames 8 --variants DIR` to the runner and replay. Use `breakshot_parity.py` to repeat the rolling score comparison.

The NHTSA screening pass retained 308 historical reports after campaign, ID and near-duplicate exclusions. The manufacturing source screen lists 53 OSHA index entries for letter and label verification. Independent recorder-support judgments and verified audio by vertical are still open. Both release folders are pending a sealed cohort and a passing model.

## Vehicle-conditioned reranker and robust audio projection

The optional dealership ranker adds eight inputs to the existing pair scorer, including exact vehicle evidence and symptom-specific ranking. It learned from the 517 training reports and was selected on the separate 102-report vehicle-family fold. In the previously inspected 746-report regression, the 1,089-weight native model found 745 correct campaigns in the top ten with a literal vehicle header and full candidate ranking, up from 676. Under exact vehicle conditioning it found 746/746 in the top ten and 614 at rank one, versus 746 and 588 for conditioned CPU lexical search. Conditioned MRR@10 increased from 0.8790 to 0.9007. The vehicle-family grouped 95% interval has a lower endpoint of +0.0116.

Restricting pair feature preparation to the catalog's confirmed vehicle scope preserved all 746 conditioned target ranks and took 23.76 ms p95 for the full request. Full-candidate ranking took 31.70 ms p95. Worker overlap took 31.67 ms and the sparse-postings variation took 48.37 ms. The same weights on CPU reproduced 745/746 native conditioned target ranks. Run the local CLI with explicit year, make and model plus `--dealership-ranker PATH` to use the experimental scoped graph. Reports and digests are in `racklab-launch/vehicle-residual`. The newly screened 308-report set remains outside model selection.

The BreakShot refit changes only the acoustic projection into the 16-state head. It uses 1,760 native/FP32 training packets from 110 sources. On 19 separate development recordings, the fused graph carried state on the NCS1 across 448 requests and reduced peak state error from 0.174 to 0.019 against same-weight FP32. Threshold decisions matched on 7,070/7,072 frames. On all 464 indoor regression recordings, the device detected 425/561 events with 90 false wakes, versus 411/561 and 93 for v7. Peak state error reached 0.036 in that full replay, with 9 of 143,911 frames above the 0.025 bound. A separate 33-weight readout refit improved indoor development from 375 to 385 detections and from 96 to 80 false wakes, but failed the joint natural and indoor screen. Reports are in `racklab-launch/robust-head`.

## Bounded-cache voice activity and industry source intake

BreakShot's new 256 ms build caches the projected signal and retention values for 128 frames. The stick runs the acoustic encoder and the finite recurrent scan in separate requests. The scan starts from zero for each overlapping window and returns only posterior values. Cache reset clears prior frame features between recordings.

The 16-, 32- and 48-frame waveform-lookback builds failed the numerical approximation screen against the carried CPU model. The 48-frame candidate matched its own native and CPU implementations, so insufficient context explains the model difference. A longer CPU screen found that 128 frames was the shortest tested history to reach the approximation threshold.

The cached device build matched 143,877/143,911 frozen indoor frame decisions with the same cached FP32 graph. Absolute posterior error was 0.00268 p95. Across 464 clips it detected 425/561 speech events and produced 91 false wakes. NCS1 processing took 8.59 ms p95 per 256 ms block and emitted wakes at 751 ms p95 among detected events. The same cached weights on CPU detected 425 events with 92 false wakes. The two ONNX graphs total 494,280 bytes. The two compiled weights files total 241,872 bytes. This regression verifies the numerical and processing targets. Its speech recall and false-wake counts leave the broader quality gate open.

Use `--cached-artifact PATH` in the local runner and replay to load the experimental encoder and scan bundle. Evidence lives in `racklab-launch/cached-head`.

BankShot now resolves known canonical Frigate guide paths and verified explicit OSHA abbreviations. The held-out guide groups rejected the 577-weight guide scorer. It had MRR@10 of 0.868 on 201 source-derived questions versus 0.979 for the incumbent. The positive data intake added 50 unique OSHA letters with a single catalog parent verified on the official letter page and no exact or near duplicates against the prior questions used in the screen. The Frigate issue intake added 39 candidate links for independent relevance review. These new sources stay outside model selection.

The cached BreakShot matched CPU on every wake decision in the 96-case
industry simulation. On NCS1 it scored 32/32 for dealerships, 32/32 for
manufacturing and 31/32 for store security. The store-security exception
was an ambient-only fixture. Both backends also woke on the same two
of 1,080 pinned MIMII fan recordings, totaling three hours. This fan
corpus has machine-condition labels and no verified speech annotation.
Five of the Frigate issue candidates now have independently checked
maintainer responses that directly support the catalog guide target.
