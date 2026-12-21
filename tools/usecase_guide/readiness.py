"""Enterprise readiness assessment of the published use cases (2026-12-20).

Produced by the enterprise low-memory assessment run (workflow dwfrun-01647391,
2026-12-20): 18 use-case evaluators plus one roadmap evaluator read the
committed sources, and every number in `evidence` traces to the file named
there. The readiness and potential scores are that assessment's judgements
from the evidence — not new measurements. Consumed by tools/usecase_pages.py.
"""

ASSESSMENT = "2026-12-20 enterprise low-memory assessment (run dwfrun-01647391)"

# Gaps every stick deployment shares; case pages cite the case-specific ones.
CROSS_CUTTING = [
    ("End-of-life runtime stack",
     "The NCS1 lane needs Python 3.7 with the OpenVINO 2020.3.2 IECore bindings — deprecated "
     "upstream, no PyPI wheel (docs/NCS1_ROADMAP.md:31-41); the NCS2 lane pins 2022.3.1 LTS. "
     "Both are Windows-first with a self-elevating WinUSB driver install."),
    ("One inference per stick",
     "A device session is single-tenant: concurrent requests need the per-lane worker queue in "
     "myriadforge-serve (or a 409 under --strict-concurrency), and a wedging run can take the "
     "stick off the USB bus until a physical replug."),
    ("Thin service packaging",
     "The bundles expose a JSONL loop (device.py --serve) and the stick service ships /devices, "
     "/whisper-encode and /decide — /gate, /knn and /railshot return 501 in this build. There is "
     "no auth, no TLS, no metrics; loopback-only by design."),
    ("Fixtures and training data live outside the repo",
     "Labelled replays and training need D:/models/ncs-shave-research (fetch_data.py digest-checks "
     "it); the research workspace paths are hard-coded in the campaign tools."),
]

# slug -> the assessment's verdict. `option` is the cheapest-footprint way to run
# the case as the evidence supports; `evidence` names the committed files.
READINESS = {
    "audio-encoder": {
        "score": 4,
        "option": "Stick-only; the 15-second window cut is the memory lever — one 15.8 MB FP16 graph "
                  "is 62% of the NCS1's 25.6 MB gate and ~7% of the NCS2's 224 MiB budget. Nothing "
                  "smaller was measured (no quantized whisper variant, no student).",
        "evidence": "tools/ncs1/measurements/verify-2026/whisper-tiny-encoder-15s.ncs1.json (IR 15.8 MB, "
                    "cosine 0.999978); whisper-15s-steady-state.ncs2.json (p50 348.1 ms, RTF 0.023); "
                    "tools/ncs2/verify_2026.py:28-29 (the two budgets).",
    },
    "break-room": {
        "score": 2,
        "option": "Host-only: the documented Rack Lab flow runs on CPU (every recorded decision says "
                  "backend=cpu); if a stick is wanted, the NCS1 adds only the 142-byte policy head.",
        "evidence": "docs/workflows/automotive-preview.json; docs/workflows/automotive-ncs1-smoke.json "
                    "(32/32, warm p50 2.3986 ms); docs/bankshot/field-notes/ncs1-results.json (11.5-15.3 ms).",
    },
    "browser-grounding": {
        "score": 2,
        "option": "Stick-only as published: 7,265 params is ~0.06% of the NCS1 envelope at 2.04-2.46 ms "
                  "p50 — the demonstrated failure is the 21.9% shortlist ceiling, not memory.",
        "evidence": "labs/shave_models/bundles/grounding/device-evaluation.json + the 2026-12-20 re-run; "
                    "model.json:37-43.",
    },
    "decisions": {
        "score": 3,
        "option": "Host-only is smaller and faster (192-byte ONNX radix, 2.55 ms median for 128 "
                  "decisions); stick-only stays sub-kilobyte (480-byte graph, 5.31 ms per packed 128) "
                  "when the host must stay off.",
        "evidence": "labs/shave_models/boolean/RELEASE-NCS1.md:33-45; docs/shave/README.md:87 (NCS2 128/128).",
    },
    "form-localization": {
        "score": 3,
        "option": "Stick-only is already the cheapest configuration: the whole 19,252-param graph "
                  "(38.5 KB FP16 weights) is resident on the NCS1; no smaller or quantized variant measured.",
        "evidence": "labs/shave_models/bundles/forms/model.json:21; device-evaluation.json and the "
                    "2026-12-20 re-run (40.92-45.49 ms p95).",
    },
    "hybrid-decode": {
        "score": 1,
        "option": "Hybrid CPU offload is the only recorded working configuration: 22 stick layers in two "
                  "resident graphs + 8 numpy CPU layers at 1.54 s/token, parity 7/192. The ~224 MiB "
                  "all-resident budget is the wall and only FP16 was measured.",
        "evidence": "tools/ncs2/measurements/verify-2026/SmolLM2-135M-hybrid-shim.ncs2.json; "
                    "docs/shave/VERIFY_2026_CAMPAIGN.md:126-136, 209-218; docs/NCS2_SHAVE_TUNING.md:56.",
    },
    "intent-routing": {
        "score": 3,
        "option": "Stick-only as-is: an 804,187-param FP16 MLP (~1.6 MB) at p95 2.41-3.08 ms; the host "
                  "does only hashing and argmax. No smaller variant is needed at this footprint.",
        "evidence": "labs/shave_models/bundles/intent/model.json:96-110; device-evaluation.json and the "
                    "2026-12-20 re-run.",
    },
    "keyword-spotting": {
        "score": 3,
        "option": "Stick-only on either generation: 0.2 MB NCS1 IR / 0.4 MB NCS2 FP16 at 3.53-3.54 ms — "
                  "this case already IS the de-quantized static-quantized candidate.",
        "evidence": "tools/ncs1/measurements/verify-2026/pollen-reexport-check.ncs1.json (ir_fp16_mb 0.2); "
                    "pollen-reexport-check.ncs2.json (0.4 MB).",
    },
    "mcp-integration": {
        "score": 3,
        "option": "Host-only embeddings are the cheapest measured lane (the documented explicit CPU mode); "
                  "the shipped projection offload buys placement, not speed (957 ms hybrid vs 992 ms CPU).",
        "evidence": "docs/NCS2_EMBEDDINGGEMMA2.md:33-45; docs/shave/FAILURES.md:74 (\"not a win\").",
    },
    "object-detection": {
        "score": 3,
        "option": "NCS2-only as published: one 20.3 MB FP16 graph (~9% of the 224 MiB budget) at 96.24 ms; "
                  "the NCS1 lane FAILED-OPEN, so no smaller verified alternative exists.",
        "evidence": "tools/ncs2/measurements/verify-2026/yolox-tiny.ncs2.json; yolox-tiny.ncs1.json "
                    "(MO conversion failure).",
    },
    "podcast-vad": {
        "score": 3,
        "option": "Stick-only NCS1 is the cheapest evidenced form: a 2.6 KB FP16 IR at p95 9.95 ms/window "
                  "with 0.0 false wakes/hour at 0.9; CPU Silero (the quality winner) was only a comparator.",
        "evidence": "labs/shave_models/bundles/vad/device-evaluation-myriad.json; paired-gap.json; "
                    "labs/SUITES.md:116-117.",
    },
    "text-embeddings": {
        "score": 3,
        "option": "Host-only is measured: --backend cpu at 0.45/1.05 ms with identical nDCG (0.864/0.944) "
                  "and worst cosine 0.9999995 — frees the whole NCS2 envelope. The smallest stick variant "
                  "is the distilled 256-dim student (14.9 MiB) at a quality cost.",
        "evidence": "tools/ncs2/measurements/static-embedder/*-physical-16.json (student_cpu, student_myriad); "
                    "apps/static_embedder/__main__.py:15.",
    },
    "thermal-reliability": {
        "score": 3,
        "option": "Probe-only and sequential, one graph resident at a time; the smallest measured control "
                  "is MobileNetV2-7 at 6.65 MB FP16; the dense duty-cycle variant's byte size is unstated.",
        "evidence": "tools/ncs1/thermal_drift_probe.py:58-62; docs/NCS1_ROADMAP.md:80; "
                    "tools/ncs1/measurements/thermal-drift.json.",
    },
    "tts": {
        "score": 2,
        "option": "Smallest measured stick build is the CueBall v0.3 student: 17.1 MB (~8.6M params) at "
                  "3.343 s / 29.9% WER; v0.2 is a 960-byte graph at 63 ms / 48.9%. The CPU student "
                  "(0.790 s, 26.0%) beats the stick on every axis but power — the stick wins placement, "
                  "never latency.",
        "evidence": "tools/usecase_guide/cases.py (CueBall Measured table); docs/shave/FAILURES.md CueBall rows.",
    },
    "vector-search": {
        "score": 3,
        "option": "Stick-only NCS1: a 10k×256 FP16 table (5.1 MB) resident at ~285 qps and ~1 W; larger "
                  "indexes go to the NCS2 (100k×256 = 48.8 MB, 37 qps). Stay under the ~20k-score and "
                  "16,384-gather limits.",
        "evidence": "docs/NCS1_ROADMAP.md:85-86; docs/hardware/benchmarks/data.json (mvp_ncs2/knn); "
                    "docs/shave/DEVICE_QUIRKS.md:21-23; the ~1 W figure is the guide's standing "
                    "stick-power class (docs/NCS2_ROADMAP.md:61).",
    },
    "vision-gate": {
        "score": 3,
        "option": "The task-specific gate is already minimal: a 158 KB FP16 IR at 8.1 ms p50 with 99.9% "
                  "sealed accuracy and 0.0% fire-rate — it replaces the 6.65 MB MobileNetV2 ImageNet gate.",
        "evidence": "labs/shave_models/bundles/vision-gate/device-evaluation-myriad.json; labs/suites.json; "
                    "docs/NCS1_ROADMAP.md:80.",
    },
    "voice-commands": {
        "score": 3,
        "option": "Stick-only as published: a 296,120-param FP16 graph at p95 3.14-3.89 ms per clip; "
                  "host-only would be decision-identical (reference agreement 1.0) but its latency is "
                  "unmeasured.",
        "evidence": "labs/shave_models/bundles/voice/model.json:29; device-evaluation.json and the "
                    "2026-12-20 re-run.",
    },
    "voice-to-tool": {
        "score": 2,
        "option": "Stick-only ~134k params (258.6 KB IR) at p95 19.2 ms; the host-only CPU control ran "
                  "74.9% exact / 6.8% false / 13.7 ms p95 — faster without a stick. The LiteRT lane is "
                  "converted and runtime-verified.",
        "evidence": "labs/shave_models/bundles/voicetools ir model.bin (258,632 B); the voice-to-tool "
                    "research note §9.5; labs/suites.json.",
    },
}

# Landing-page bench rows, keyed by the ROADMAP name in tools/usecase_pages.py.
ROADMAP_POTENTIAL = {
    "Mirage vision features (describe / OCR-lite)": {
        "potential": 4,
        "angle": "The vision tower is a few MB of FP16, not 103 MB; the extracted stem already compiles "
                 "on the NCS2 in 1.6 s and infers at 21.8 ms p50.",
        "evidence": "tools/ncs2/measurements/verify-2026/mirage-stem.ncs2-native.json; "
                    "docs/shave/VERIFY_2026_CAMPAIGN.md:160-178.",
    },
    "BGE embeddings on NCS2": {
        "potential": 2,
        "angle": "The 33.6M-param weights (67 MB FP16) fit the envelope; the dynamic attention-head "
                 "Reshapes block the compiler (the HETERO rung failed).",
        "evidence": "docs/shave/VERIFY_2026_CAMPAIGN.md:139-145.",
    },
    "Dictation student (asr suite)": {
        "potential": 4,
        "angle": "Spec'd at an encoder student ≤ 25 MB on NCS1; the whisper-tiny front end already "
                 "passes both sticks.",
        "evidence": "docs/shave/2026_MODELS_ON_THE_STICKS.md:52; VERIFY_2026_CAMPAIGN.md:47, 252-259.",
    },
    "functiongemma teacher → tool-call student v3": {
        "potential": 4,
        "angle": "The 270M teacher is disqualified on memory (872 MB FP16 = 3.9× envelope); the ≤12M "
                 "student is a proven shape and must beat 74.9% exact / 27.8 ms p95.",
        "evidence": "tools/ncs2/measurements/verify-2026/functiongemma-270m.ncs2.json; "
                    "docs/shave/2026_MODELS_ON_THE_STICKS.md:29, 51.",
    },
    "Multi-stick pool (fast-first MULTI)": {
        "potential": 3,
        "angle": "Buys capacity, not memory: fast-device-first depth 4 = 74.2 inf/s vs 66.5 alone (+12%); "
                 "order fast-first or run depth ≥ 8.",
        "evidence": "tools/ncs1/measurements/multi-stick-probe.json; docs/NCS2_ROADMAP.md:193.",
    },
    "MobileNet-V5 hybrid offload": {
        "potential": 4,
        "angle": "Stages 0-2 = 135 MB on-stick (fits), stage 3 (423 MB) + projection on the host — 135 of "
                 "597 MB kept off the host.",
        "evidence": "tools/ncs2/measurements/verify-2026/mobilenet-v5-300m.ncs2.json; "
                    "docs/shave/VERIFY_2026_CAMPAIGN.md:230-240.",
    },
}

# ------------------------------------------------------------ the specs -----
# The assessment run's per-case record, transcribed beside the scores above:
# a one-paragraph summary (NOTES / ROADMAP_NOTES), the case-specific gaps it
# found (GAPS / ROADMAP_GAPS), and the build-out backlog it proposed
# (BUILD_ITEMS / ROADMAP_BUILD_ITEMS). Each build item is a
# (kind, item, closes) triple; kind is "code" (repo work), "docs" (a published
# note) or "device" — a device item needs a preregistered run on real silicon
# before any claim ships. `item` and `closes` are the run's wording, unedited.

NOTES = {
    "audio-encoder":
        "The whisper-tiny encoder cut to 15-second windows (7.9M params, 15.8 MB FP16 IR) runs verified "
        "on both sticks — NCS2 p50 348.1 ms per window (RTF 0.023, 43× real-time) and NCS1 6.8 s per "
        "window at cosine 0.999978 — one graph taking 62% of the NCS1's 25.6 MB gate and ~7% of the "
        "NCS2's 224 MiB budget, with decode and transcription still on the host.",
    "break-room":
        "Rack Lab's automotive service-intake runs host-only on CPU (every recorded decision says "
        "backend=cpu, docs/workflows/automotive-preview.json), with the NCS1 adding only a 142-byte "
        "Boolean policy head measured at 32/32 assignments and warm batch p50 2.3986 ms "
        "(docs/workflows/automotive-ncs1-smoke.json).",
    "browser-grounding":
        "Runs stick-only on the NCS1: the 7,265-parameter grounding ranker replays 310 held-out Mind2Web "
        "steps at 2.04–2.46 ms p50 per 32-candidate shortlist with FP32-reference agreement 1.0 (max "
        "logit error 0.0145), but is published as an experimental negative at 7.4% exact because the "
        "correct target reaches the shortlist on only 21.9% of steps.",
    "decisions":
        "MagicEightBall's 480-byte Boolean decision graph answers 128 packed decisions in one 5.31 "
        "ms-median USB request on the physical NCS1 (stock 512-byte release 6.43 ms; 131,072-token "
        "context with on-device veto; 30-minute 107,104-request soak with zero mismatches) under "
        "RailShot sessions that passed 48/48 restart/retry/late-veto checks — while the 192-byte host "
        "radix runs the same 128 in 2.55 ms under ONNX Runtime, so the stick is paid for placement, "
        "not speed.",
    "form-localization":
        "A 19,252-param four-role heatmap CNN (38.5 KB FP16) runs stick-only on the NCS1, returning one "
        "point per UI-control role from a 128×192 grayscale render at 41.37–45.49 ms p95 (re-run vs "
        "committed record) with 321/360 point-in-box checks (89.2%) on 90 unseen same-renderer forms — "
        "identical counts in both records.",
    "hybrid-decode":
        "Experimental (score 1): a 30-layer SmolLM2-135M decoder runs on one NCS2 only as a hybrid "
        "shim — 22 stick layers in two resident graphs within the ~224 MiB all-resident budget plus 8 "
        "numpy CPU layers — at 1.54 s/token with teacher-forced parity just 7/192 (3.65%), FAILED-OPEN "
        "on numerics.",
    "intent-routing":
        "A 91-label SLURP intent router (804,187-param FP16 MLP) runs stick-only on the NCS1 — "
        "2,376/2,967 held-out utterances (80.1%) at p95 3.08 ms committed and 2.41 ms in the "
        "2026-12-20 replay — with the host limited to text→4,096 hashing and argmax.",
    "keyword-spotting":
        "The pollen INT8 wake-word detector, de-quantized to FP16, runs stick-only on either "
        "generation — one 0.4 MB FP16 graph on the NCS2 at 3.54 ms and the same file as a 0.2 MB IR on "
        "the NCS1 at 3.53 ms, both at cosine-1.0 parity per the 2026-12-20 re-run verdicts.",
    "mcp-integration":
        "The MCP bridge's five tools — NCS1 MagicEightBall decisions, SLURP intent (held-out "
        "2,376/2,967 = 80.1%), 8-class voice commands, NCS2 EmbeddingGemma-2 projection (lowest cosine "
        "0.9999965) and device discovery — run end-to-end over loopback HTTP, with the measured "
        "embedding lane at 957 ms hybrid vs 992 ms host-CPU for a 15-text batch, making the shim's "
        "documented explicit-CPU mode the cheapest lane.",
    "object-detection":
        "The full YOLOX-Tiny detector (5M params, 20.3 MB FP16, ~9% of the NCS2's 224 MiB budget) runs "
        "NCS2-only at 96.24 ms single-shot / 74.58–74.78 ms p50 over a 12-minute soak (9,581 "
        "inferences, cosine 0.999827, host decode 1.06 ms), with the NCS1 lane FAILED-OPEN so no "
        "smaller verified alternative exists.",
    "podcast-vad":
        "A 2.6 KB FP16 speech gate runs fixed-window VAD on the NCS1 at p50 6.95 / p95 9.95 ms per "
        "window with 0.0 false wakes/hour at 98.23% speech recall at threshold 0.9 (13,640 windows) — "
        "with the manifest's stricter ≤6 ms latency gate and the CPU-Silero indoor comparison still "
        "open.",
    "text-embeddings":
        "Verified on a physical NCS2 — the 5,120-dim hybrid encoder (59.6 MiB FP16 weights) embeds one "
        "text per 10.61/11.66 ms p50/p95 on-stick with worst cosine 0.9999995 vs its CPU path — but "
        "the measured host-only lane (--backend cpu, the CLI default) matches its retrieval quality "
        "exactly (nDCG@10 0.864/0.944) at 0.45/1.05 ms, so the cheapest enterprise deployment frees "
        "the whole NCS2 envelope.",
    "thermal-reliability":
        "A sequential three-condition soak — NCS1 max-dense 20 min, NCS1 MobileNetV2-7 (6.65 MB FP16) "
        "15 min, NCS2 max-dense 20 min (107,383 / 20,594 / 325,779 inferences, no hang) — finds the "
        "firmware thermal duty cycle only on the NCS1 at minute 10 (p95 10.62→21.13 ms at flat p50 "
        "9.98, throughput −24%, full recovery after 5-min idle), with drift as the proxy for the "
        "missing sensor.",
    "tts":
        "CueBall v0.3's duration, acoustic and vocoder graphs run on the NCS1 at 28.6% WER / 10.517 s "
        "per utterance (student: 17.1 MB, 3.343 s, 29.9%) — slower than real time and beaten on speed "
        "and clarity by its own host CPU build (0.790 s, 26.0%) — so the stick's case is ~1 W "
        "placement, never latency.",
    "vector-search":
        "A 10k×256 FP16 kNN-as-MatMul table (5.1 MB resident) answers batch-32 queries at ~285 "
        "queries/s (112 ms/batch, TopK on the host) on the NCS1 via `python -m apps.knn_engine.engine "
        "--n 10000 --device myriad`, and a 100k×256 table (48.8 MB FP16) runs on the NCS2 at 37 "
        "queries/s.",
    "vision-gate":
        "vision-gate v1's 158,356-byte FP16 gate runs on the NCS1 (OpenVINO 2020.3.2) at 8.1 ms p50 / "
        "8.7 ms p95, with the sealed 99.9% accuracy / 99.8% recall / 0.0% fire-rate recorded only in "
        "the suite prose (labs/suites.json:116), replacing the 6.65 MB MobileNetV2-7 ImageNet gate "
        "that ran 63.5 ms steady (docs/NCS1_ROADMAP.md:80) and mis-fired 59-60/60 on cartoons "
        "(labs/suites.json:113) — but the bundle's committed verdict JSON scores an older ONNX digest "
        "than the model it ships.",
    "voice-commands":
        "The eight-word isolated-command voice bundle (296,120 params, FP16) runs NCS1-only at 90.7% "
        "on 901 held-out-speaker clips with device-infer p95 3.14-3.89 ms per clip (host mel framing "
        "excluded) and 1.0 agreement with its FP32 reference; the decision-identical host-only "
        "fallback has no measured latency.",
    "voice-to-tool":
        "A trained 134k-parameter voicetools v2 student turns 2-second log-mel windows into ordered, "
        "schema-checked tool calls on the NCS1 — a 258,632-byte FP16 IR measured at p95 19.2 ms per "
        "window with 77.6% exact and 5.4% false actions on 2026-12-20, beating its Whistle→Needle 3 "
        "host reference (44.4% / 13.5% / 430 ms) while still missing three of its four acceptance "
        "gates.",
}

GAPS = {
    "audio-encoder": [
        "The verified artifact is encoder-only — no decoder or CTC head ships in the repo, so dictation "
        "and audio-search still transcribe on the host and end-to-end WER is unmeasured for this case — "
        "tools/export_whisper_15s.py:35-38 (exports model.model.encoder only).",
        "Audio longer than one 15-second window has no chaining path anywhere in the repo — the "
        "/whisper-encode worker reshapes every request to exactly (1, 80, 1500) mel columns and returns "
        "a single hidden state, so chained-window overlap/boundary behavior is unmeasured — "
        "src/myriadforge/stick_service.py:152.",
        "Sustained load is characterized on the NCS2 only (40 warm runs, p50 348.1 ms), while the NCS1 "
        "lane holds just two single-shot verifier runs (6818.8 ms, re-run 6811.06 ms) with no "
        "steady-state or thermal soak for this 6.8 s-per-window dense workload (the verify-2026 "
        "directory listing I ran shows no whisper steady-state file on the NCS1 side) — "
        "tools/ncs1/measurements/verify-2026/whisper-tiny-encoder-15s.ncs1.json:17.",
    ],
    "break-room": [
        "The automotive pack's only committed evaluation is an authored 10-case scorecard that fails 5 "
        "of its 7 field-data gates — eligible exactness 3/4 against the runner's >=90% gate and top-3 "
        "reference coverage 5/6 against >=95%, with zero reviewed-operator cases — "
        "docs/workflows/automotive-preview-score.json.",
        "The only physical-stick record for this lane is a development smoke of the Boolean head alone, "
        "hard-coded to placement {policy: ncs1, routing_and_evidence: host}, so no end-to-end run of "
        "retrieval, routing or journaling has ever reached the NCS1 — tools/qualify_racklab_ncs1.py:40.",
        "The shipped catalog is three source records (two NHTSA recalls and one Ford TSB) pinned to "
        "automotive-service-preview.1, an authored demo the guide itself calls narrower than the "
        "earlier 66-case pilot — src/myriadforge/racklab/packs/automotive.json:23.",
        "Head qualification cannot run on a shared two-generation bench because the qualifier resolves "
        "exactly one cold NCS1 via windows_usb_identity and aborts otherwise, which is why the "
        "documented 2026-12-20 re-run of the qualify step was skipped — tools/qualify_racklab_ncs1.py:24.",
    ],
    "browser-grounding": [
        "The 32-candidate shortlist is cut by a fixed lexical priority before the learned ranker ever "
        "sees a screen, capping accuracy at the measured 21.9% shortlist recall no matter how good the "
        "ranker gets — labs/shave_models/grounding.py.",
        "The committed replay reports only aggregates (correct, shortlist_contains_target, "
        "lexical_top1_correct), never a per-step record of shortlist membership, target slot or chosen "
        "slot, so a shortlist-cut miss is indistinguishable from a ranking miss or a target absent from "
        "the page — labs/shave_models/device.py:173-174.",
        "The bundle returns one control ID and stops — no executor clicks, types or verifies task "
        "completion, so the published 7.4% is a one-step proposal rate and not a browser-automation "
        "success rate an enterprise could buy against — labs/shave_models/device.py:202-203.",
        "No host-side latency comparator is recorded for this bundle — device-evaluation.json carries "
        "MYRIAD-only timings (2.46/2.82 ms) even though the FP32 reference decisions already exist, "
        "leaving the stick-only placement unmeasured against CPU for a 7,265-param model — "
        "labs/shave_models/bundles/grounding/device-evaluation.json.",
    ],
    "decisions": [
        "A RailShot journal is bound to one artifact, policy manifest and tokenizer, and the documented "
        "rule is a separate journal per backend, so a live stream cannot fail over between the host "
        "radix and the stick or be replayed by the other side — apps/railshot/README.md:20-24.",
        "The NCS2 leg of this case exists only as one campaign-log line (\"MagicEightBall 128/128 @ "
        "5.51 ms on Myriad X\", 2026-11-24) with no committed verdict JSON, verifier recipe or graph "
        "artifact anywhere under tools/ncs2 — docs/shave/README.md:87.",
        "The decision policy's accuracy record is hand-authored simulations (27 frontline cases plus 18 "
        "logistics/on-call cases, where staged policies made zero proposals in no-action cases), with "
        "no labelled production decision transcripts behind the 128-decision bank — "
        "labs/shave_models/boolean/RELEASE-NCS1.md:57.",
        "Changing the policy requires an offline recompile through release.py, and only one- and "
        "two-bank graphs are measured (256 assignments in one 512-byte graph), leaving no runtime "
        "policy-update or N-policy scaling path — labs/shave_models/boolean/release.py.",
    ],
    "form-localization": [
        "All 39 test-set misses sit in the two small controls (checkbox 65/90 and radio 76/90 against "
        "90/90 for button and text box, matching the FP32 model's own 73.3%/84.4% test ceilings), and "
        "the decoder emits one argmax point per role with no confidence or absent-control signal — "
        "labs/shave_models/forms.py:15-18.",
        "Every training and test render comes from one generator with fixed 384×256 panels and light "
        "210-255 background tones, so general desktop screenshots, absent controls and repeated roles "
        "have never been scored — labs/shave_models/render_forms.ps1:12-14.",
        "The bundle has no resident-service path: the --serve worker's predict() accepts only text "
        "(intent) or a WAV path (voice) and raises on any other request, so localization is a cold "
        "one-shot CLI call per image — labs/shave_models/device.py:66.",
        "Device parity is the weakest of the four lab bundles (98.3% grid-point agreement with the FP32 "
        "reference, max logit error 0.1426) yet acceptance is point-in-box outcome only, with no "
        "committed numeric threshold guarding logit drift across re-runs — "
        "labs/shave_models/bundles/forms/device-evaluation.json:18-19.",
    ],
    "hybrid-decode": [
        "Device-vs-CPU numerics are FAILED-OPEN — teacher-forced per-step parity is 7/192 (3.65%, "
        "first step 2/24) — so no hybrid-decode generation can yet be trusted against its own CPU "
        "control (tools/ncs2/measurements/verify-2026/SmolLM2-135M-hybrid-shim.ncs2.json).",
        "Generation has no KV cache — the step loop re-embeds the full 32-token prefix every step — so "
        "the recorded 1.54 s/token is recompute cost that never amortizes across a continuation "
        "(tools/ncs2/shim_two_graph.py:276-298).",
        "Only FP16 was measured and the documented remaining fix class is unbuilt: the ~269 MB FP16 "
        "decoder (256.6 MiB by the tuning table) exceeds the ~224 MiB all-resident budget even split "
        "two ways, both rescale hypotheses are falsified (zero outlier channels, median |x| 7.17), and "
        "the shim still runs the bisection-proven unscaled regime at SCALE = 1.0 rather than the "
        "FP32-handoff multi-graph variant (tools/ncs2/shim_two_graph.py:40).",
        "The parity harness generates random synthetic token IDs with no tokenizer in the loop, so the "
        "repo holds no real-text trajectory or text-quality measurement for this case "
        "(tools/ncs2/shim_two_graph.py:305).",
    ],
    "intent-routing": [
        "The serving path returns only the top-1 label — no confidence, top-k or abstain flag — so an "
        "enterprise caller cannot gate uncertain routes for review or fallback; "
        "labs/shave_models/device.py:71.",
        "15 of the 91 labels have zero held-out examples and several tails score near zero (query 0/13, "
        "audio_volume_other 1/6, music_dislikeness 0/4), so the full taxonomy ships without per-class "
        "evidence — labs/shave_models/bundles/intent/device-evaluation.json.",
        "Only synchronous batch-one latency after five warm-ups is recorded — no steady-state soak or "
        "thermal record exists for routing duty, unlike the soaked vision-gate and YOLOX lanes — "
        "labs/shave_models/bundles/intent/device-evaluation.json.",
    ],
    "keyword-spotting": [
        "Quality evidence is parity-only — the verdict records a single cosine against the same IR on "
        "CPU for one staged output, with no measured keyword hit-rate or false-wakes-per-hour for the "
        "pollen detector, unlike the VAD bundle's published false-wake numbers — "
        "tools/ncs1/measurements/verify-2026/pollen-reexport-check.ncs1.json:19-27.",
        "The 3.53/3.54 ms verdicts are explicitly single-shot numbers "
        "(docs/shave/VERIFY_2026_CAMPAIGN.md:264-265) and the committed thermal soak covers only dense "
        "and MobileNet duty, so drift and failure behavior at always-on wake-word duty is unmeasured — "
        "tools/ncs1/measurements/thermal-drift.json (conditions: ncs1-dense, ncs1-mobilenet, "
        "ncs2-dense only).",
        "No continuous-audio path ships: the verified graph is one static [1,16,96] two-class window "
        "(tools/usecase_guide/cases.py:750) and a repo-wide grep for 'pollen' finds only verdict JSONs, "
        "docs and tools/finalize_tflite_boundary.py, so every deployment must build its own "
        "capture→slice→infer loop — tools/usecase_guide/cases.py:750.",
    ],
    "mcp-integration": [
        "The bridge keeps only one NCS1 model resident, so an agent session alternating decision, "
        "intent and voice tools pays a full worker teardown plus graph reload on every switch (the "
        "behavior is stated at docs/UNSLOTH_MYRIAD_MCP.md:18-19) — src/myriadforge/unsloth_mcp.py:305-312.",
        "The intent tool returns the worker's bare route proposal with no confidence or abstention "
        "field a calling agent could gate on, despite a measured held-out score of only 2,376/2,967 "
        "(80.1%) (docs/UNSLOTH_MYRIAD_MCP.md:14) — src/myriadforge/unsloth_mcp.py:350-357.",
        "myriad_embed_texts inlines full-precision vector lists as MCP text content, which the case "
        "page itself notes overflows a 4,096-token chat context at embedding sizes "
        "(tools/usecase_guide/cases.py:713) — src/myriadforge/unsloth_mcp.py:201-214.",
        "The 957 ms hybrid vs 992 ms CPU medians come from a single 15-text fixture (nine documents, "
        "six queries, five passes, batch 8, 128-token limit) while the tool serves 1-16-text calls, so "
        "agent-sized single-call latency is unmeasured (docs/NCS2_EMBEDDINGGEMMA2.md:33-37; "
        "src/myriadforge/unsloth_mcp.py:403) — docs/NCS2_EMBEDDINGGEMMA2.md:33-37.",
    ],
    "object-detection": [
        "The NCS1 port is FAILED-OPEN: the 2020.3.2 model optimizer cannot extract the `dilations` "
        "attribute on a dark5 node, and the documented requeue (an opset 9–10 export or a SiLU "
        "decomposition) has not been attempted anywhere in the repo — "
        "tools/ncs1/measurements/verify-2026/yolox-tiny.ncs1.json:13-15.",
        "No in-repo export path regenerates the detector: a fresh export carries opset-14 MaxPool "
        "declarations the pinned 2022.3.1 frontend cannot read, so both the decoder and the soak "
        "silently fall back to the campaign IR under D:/models/verify-2026 and record the fallback — "
        "tools/ncs2/yolox_soak.py:19-26.",
        "Every verified number comes from a seeded random input: the decode tool has no image path (no "
        "letterbox resize for the static 1×3×416×416 input) and detection accuracy on real footage is "
        "unmeasured in the repo — tools/vision/yolox_decode.py:13-14,235-237.",
    ],
    "podcast-vad": [
        "Latency acceptance is declared but never evaluated on the honest numbers — the committed "
        "manifest requires p95 ≤ 6.0 ms/window, which the committed sweep's 9.95 ms misses, while "
        "vad_spec.py:67 allows 12.0 ms and the documented sweep evaluator (eval_vad.py) contains no "
        "acceptance check at all — labs/shave_models/bundles/vad/model.json:108.",
        "The best-measured configuration, the windowed-v7 512 ms stream (6.79 ms p95 per block, 63 "
        "false wakes on the 22-recording VoxConverse shard), is recorded only in the suite notes and "
        "not committed as a runnable bundle — labs/SUITES.md:116-117.",
        "The only podcast-facing host app gates windows on RMS energy with the neural slot explicitly "
        "marked pending, so no committed path feeds a real stream through the verified device graph — "
        "apps/podcast/triage.py:99.",
        "The CPU comparator that wins indoor quality (continuous Silero: 474/561 events with 51 false "
        "wakes vs the native graph's 411/93 on DESED) exists only as prose in the suite record, with no "
        "rerunnable side-by-side harness for per-site placement decisions — labs/SUITES.md:120-122.",
    ],
    "text-embeddings": [
        "Indexing a corpus pays the measured 3,562.65 ms MYRIAD compile per document because the CLI "
        "and StaticEncoder accept exactly one string per process with no batch mode — "
        "apps/static_embedder/__main__.py:14.",
        "The documented contract that an index and its query encoder share the same table, tokenizer "
        "and frequency weights is never enforced at run time: the model fingerprint is only computed "
        "when a context adapter is loaded and is reported, not checked — apps/static_embedder/__init__.py:67-69.",
        "Every committed latency is warmed batch-one over 24 rows (12 documents + 12 queries), so there "
        "is no sustained-rate or thermal-soak measurement for this embedder's 10.6 ms NCS2 duty cycle — "
        "tools/ncs2/measure_static_embedder.py:48-56.",
        "Nothing in the repo packages or sizes the 5,120-dim output for host-side cosine search — 6.7× "
        "the teacher's stored values per document, with the only smaller measured variant the 14.9 MiB "
        "distilled student at a real nDCG cost (bootstrap vs teacher excludes zero on SciFact) — "
        "docs/NCS2_STATIC_EMBEDDER.md:27.",
    ],
    "thermal-reliability": [
        "The probe hard-codes its three research conditions and model paths (dense graph at "
        "D:/models/ncs-shave-research, control at models/ncs1/ir) with no CLI, so a deployment team "
        "cannot thermal-qualify their own workload without editing the script — "
        "tools/ncs1/thermal_drift_probe.py:58-62.",
        "The committed map is a single 2026-12-18 run on one host at room temperature with no repeats, "
        "ambient record, or unit-to-unit variance behind the duty-cycle onset — "
        "tools/ncs1/measurements/thermal-drift.json:3-4.",
        "Soak acceptance is eye-judged: the probe emits raw drift JSON with no verdict, and the onset "
        "rule (first p95 > 1.3× the first-9-minute p50 median) exists only inside the chart renderer, "
        "so no pass/fail gate exists for a release soak — tools/ncs1/thermal_charts.py:44-45.",
        "The duty-cycle graph's own footprint is absent from committed evidence — the probe never "
        "records d2-dense-small's size, though the repo's generator computes FP16 weight budgets "
        "offline and the research-workspace manifest states it (743,704 params / 1.487 MB FP16, "
        "unpublished in-repo) — tools/ncs1/dense_gate_variants.py:110-114.",
    ],
    "tts": [
        "The runnable CueBall runtime (cueball_voice.py and its --serve JSONL loop) ships only with the "
        "Hugging Face model package and no TTS runtime or serving code exists in this repo, so the "
        "deployment artifact cannot be audited, patched or rebuilt from the checkout "
        "(tools/usecase_guide/cases.py:396-400).",
        "The v0.3 stick pipeline is not self-contained: the host still performs phonemization, duration "
        "expansion and WAV output, so a placement claim cannot cover the whole synthesis path "
        "(tools/usecase_guide/cases.py:425-426).",
        "On-stick intelligibility is an architectural ceiling at this parameter budget — 28.6% device "
        "WER vs 22.1% for the same build on CPU and 4.3% for the Kokoro-82M host reference, recorded as "
        "the parameter/quality frontier for 12-SHAVE FP16 TTS (docs/shave/FAILURES.md:31-32).",
        "The vocoder loads only after a hand rewrite of the MA2450-crashing ConvTranspose1d into "
        "mathematically identical 2D convolutions (max-error 0.0), and no committed tool reproduces "
        "that rewrite — the repo's ConvTranspose work stops at op probes (docs/shave/FAILURES.md:31).",
    ],
    "vector-search": [
        "The capacity calculator still sizes against the roadmap's original ~1 GB envelope "
        "(USABLE_BUDGET_BYTES = 1024**3) instead of the measured ceilings, so it returns `fits: true` "
        "for the engine's default 100k×256 table (48.8 MB) even though that is ~2× the measured 25.6 "
        "MB/graph weight-fit boundary at which the NCS1 drops off USB — apps/knn_engine/capacity.py:14.",
        "The engine's only pre-flight guard is that same stale capacity check, leaving the measured "
        "limits (Gemm output ≤20k, gather ≤16,384, 25.6 MB weights per graph) as prose rules, so its "
        "documented `--n 100000` default — 'do not point it at an NCS1' — would build a 48.8 MB graph "
        "in the NCS1 venv unguarded — apps/knn_engine/engine.py:109-113.",
        "Retrieval quality is unmeasured: the bench feeds seeded standard-normal vectors and reports "
        "only queries/sec, with no recall@k of the device's FP16 scores against a host FP32 brute-force "
        "on real embeddings (the repo's only recall metrics belong to the static-embedder lane) — "
        "apps/knn_engine/engine.py:74-75.",
        "The table is baked into the graph at convert time with a static query batch and nothing in "
        "this engine shards or versions an index — the 16,384-element gather cliff (silent zeros, not "
        "an error) is enforced only in the Bankshot retrieval loader, not here — "
        "apps/knn_engine/engine.py:31-55.",
    ],
    "vision-gate": [
        "The shipped bundle artifact has no matching committed evaluation: the committed verdict scored "
        "ONNX c8e60406… while the shipped model.onnx hashes to the e0069220… that model.json:131 "
        "itself declares — labs/shave_models/bundles/vision-gate/device-evaluation-myriad.json:15.",
        "The frozen acceptance spec requires ≥300 non-trigger fixtures (vision_gate_spec.py:33) but the "
        "evaluator's acceptance block never checks that fifth gate, so the committed diagnostic passed "
        "with only 78 non-trigger frames — labs/shave_models/eval_vision_gate.py:122.",
        "Every committed gate surface defaults to the ImageNet MobileNetV2 gate the suite measured "
        "firing 59-60/60 on cartoons — apps/gate/runner.py:27's DEFAULT_MODEL, inherited by "
        "apps/footage/triage.py:26 and apps/cascade/run.py:26 — with no committed app path that loads "
        "the task-specific bundle outside the lab evaluator — apps/gate/runner.py:27.",
        "The v1 task definition contradicts itself across the repo: the frozen spec makes animation "
        "content non-trigger while the suite record says the sealed v1 triggers on all footage "
        "including BBB cartoons, and the evaluator hard-codes the superseded v0 caveat into every "
        "report it writes — labs/shave_models/vision_gate_spec.py:9.",
    ],
    "voice-commands": [
        "Out-of-vocabulary audio is always answered with one of the eight fixed words because neither "
        "the CLI nor the JSONL serve path ships a rejection class, abstention threshold or confidence "
        "gate - the labels are fixed in the manifest (labs/shave_models/device.py:201-203).",
        "The decision-identical host fallback has no measured latency and no tool to take one: "
        "select_ncs1_device only ever considers MYRIAD targets and raises when no MA2450 is visible, so "
        "both committed records are stick-only (labs/shave_models/device.py:43-50).",
        "The committed p95 3.14-3.89 ms times only the device infer call - WAV parsing and mel feature "
        "extraction run outside the timer (labs/shave_models/device.py:135-138).",
        "Quality is characterized only on the clean held-out Speech Commands excerpt - the bundle's "
        "sole committed evaluation is that replay, with no noise-, distance- or SNR-conditioned record "
        "anywhere (labs/shave_models/bundles/voice/device-evaluation.json:14-17).",
    ],
    "voice-to-tool": [
        "The bundle's committed acceptance report is the superseded v1 architecture (22.4% exact / 8.1% "
        "false actions / 27.4 ms p95 over 74 negatives) while the shipped graph is v2, so the v2 "
        "headline numbers exist only in the research note with no v2 device verdict JSON in the bundle "
        "— labs/shave_models/bundles/voicetools/device-evaluation.json.",
        "False actions sit at 5.4% on the diagnostic split (4 of 74 negatives) and 11.40% on v6's "
        "sealed negative set against the ≤1% gate, and the abstention/calibration lane that would "
        "close it is still only a spec entry — labs/suites.json.",
        "The schema is frozen to 12 tools with fixed enums and max 2 ordered calls, and any enterprise "
        "schema change forces a TASK_SPEC_VERSION bump plus a full retrain and re-recording of every "
        "downstream artifact — labs/shave_models/tools_spec.py.",
        "Every acceptance number is measured on SAPI-synthesized TTS fixtures with held-out condition "
        "cells as the unseen-speaker proxy, and real-speaker expansion is explicitly recorded as future "
        "work — docs/RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md.",
    ],
}

BUILD_ITEMS = {
    "audio-encoder": [
        ("code",
         "Add a host-side windowing helper that slices mel audio longer than 15 s into verified "
         "15-second windows with configurable overlap, encodes each through the existing lowered IR, "
         "concatenates hidden states and reports per-window cosine against the same-IR CPU reference.",
         "Enterprise audio longer than the single verified window runs without touching the verified "
         "artifact or re-entering the documented 30-second failure mode (cosine 0.9975 on the NCS2, "
         "NCS1 infer-queue wedge)."),
        ("docs",
         "Publish a deployment note for the audio-encoder case: footprint against both budgets (15.8 MB "
         "= 62% of the NCS1 25.6 MB gate, ~7% of the NCS2 224 MiB budget), the 15-second window rule "
         "with the 30-second failure mode, measured costs (NCS2 p50 348.1 ms / RTF 0.0232 over 40 warm "
         "runs; NCS1 6.8 s single-shot, re-verified 2026-12-20), and the host-side decode boundary.",
         "An enterprise evaluator can size and place a deployment from the readiness table without "
         "re-deriving the evidence."),
        ("device",
         "Preregister and run an NCS1 steady-state soak for the 15-second encoder — 30 minutes of "
         "continuous single-window inferences measuring per-window p50/p95, throughput drift and "
         "periodic cosine against the same-IR CPU reference (the NCS2 already holds this record, the "
         "NCS1 does not) — pass gate: cosine ≥ 0.999 at every checkpoint (the verifiers' committed "
         "match_mode), p95/p50 split below the ~2× signature the thermal probe uses to flag duty-cycle "
         "throttling, zero failed inferences.",
         "The NCS1 sustained-cost claim in the readiness table gets the same measured basis the NCS2 "
         "row already has."),
    ],
    "break-room": [
        ("code",
         "Author the frozen automotive case set in the documented holdout shape (>=60 eligible, >=60 "
         "blocked, both document types, >=2 held-out scenario groups) and commit the myriadforge racklab "
         "evaluate report it produces for automotive-service-preview.1.",
         "A committed per-gate evaluation record exists for the current pack — commands.py:177-186 "
         "already implement the seven field-data gates, so every gate except reviewed_operators becomes "
         "exercisable from authored cases alone."),
        ("code",
         "Add a --usb-id device-selection flag to tools/qualify_racklab_ncs1.py so the head qualifier "
         "targets a chosen cold NCS1 while the NCS2 stays attached to the same bus.",
         "tools/qualify_racklab_ncs1.py:24 aborts unless exactly one cold NCS1 is enumerated (the "
         "documented ['2485','2150'] stop in cases.py:839-841), so a selection flag makes the stick "
         "evidence re-runnable without physically unplugging a stick."),
        ("device",
         "Run a preregistered NCS1 stick run: compile the 142-byte gather head with "
         "labs/shave_models/boolean/build.py and re-run tools/qualify_racklab_ncs1.py, measuring "
         "truth-table agreement across all 32 flag combinations and warm batch p50 over six samples.",
         "Pass = the run completes with 32/32 assignments equal to the host reference truth table (any "
         "mismatch exits the run at tools/qualify_racklab_ncs1.py:36) and warm p50 <= 3.60 ms, derived "
         "from the committed smoke's slowest of six samples 3.5947 ms "
         "(docs/workflows/automotive-ncs1-smoke.json); any truth-table mismatch or p50 above the gate is "
         "a fail."),
    ],
    "browser-grounding": [
        ("code",
         "Add a block-scoring path to the grounding lane: chunk encode_screen/device.py inference so "
         "screens with more than 32 eligible controls are scored in fixed [1,96,1,32] blocks over the "
         "existing graph, with per-block scores merged into one proposal.",
         "The truncation ceiling — a >32-control screen is scored in full, with the committed 23/310 "
         "replay (device-evaluation.json) as the no-regression check and reference agreement 1.0 "
         "retained."),
        ("code",
         "Extend device.py's grounding replay branch to write a per-step record — target-in-shortlist, "
         "target slot, chosen slot, lexical rank of the target — alongside the aggregates it writes "
         "today.",
         "Miss decomposition: the 287 misses separate into shortlist-cut vs ranker-error vs "
         "absent-target, the failure accounting the lab itself names as the first removal "
         "(cases.py:1152-1156)."),
        ("device",
         "Preregistered NCS1 stick run: replay the same 310 held-out Mind2Web steps through the "
         "block-scoring path (fixtures re-prepared from the Mind2Web cache with per-step control counts "
         "recorded), measuring exact picks, reference agreement and per-shortlist p50/p95 latency.",
         "Pass = strictly more than the committed 23/310 correct (7.4%) with FP32-reference agreement "
         "1.0 kept and p50/p95 reported against the recorded 2.04/2.30 ms baseline; fail otherwise — "
         "the run that retires or confirms the shortlist ceiling as the bottleneck."),
    ],
    "decisions": [
        ("code",
         "Extend apps/railshot with a cross-backend verify mode that replays one journal's committed "
         "fragments through the other backend (host radix ↔ --backend ncs1) and diffs every per-seq "
         "decision, turning the 'separate journal per backend' caveat into a measured failover path.",
         "Host-direction replay of the committed journal fixtures returns 0 decision mismatches with no "
         "stick attached; the stick direction stays gated on the preregistered run below."),
        ("device",
         "Preregistered two-stick run: (a) on the NCS1, replay the 48-check restart/retry/late-veto "
         "suite through RailShot --backend ncs1 with a mid-stream backend switch and diff every "
         "committed decision against the host radix — measuring cross-backend decision identity and "
         "recovery; (b) on the NCS2, verify the decision graph and write the verdict JSON missing from "
         "tools/ncs2/measurements — reproducing or correcting the logged 128/128 @ 5.51 ms.",
         "Pass = 48/48 recovery checks with zero per-seq decision mismatches vs the host radix on (a), "
         "and 128/128 assignment match with a recorded p50 ≤ 2× the logged 5.51 ms on (b); any "
         "mismatch or slower p50 downgrades the log-line claim."),
        ("docs",
         "Publish an enterprise placement runbook for the decisions lane: the measured host-vs-stick "
         "ledger (192 B/2.55 ms radix, 480 B/5.31 ms compact, 512 B/6.43 ms stock per packed 128; "
         "41.82 ms-median host prep on fresh 131,072-token requests; 30-minute soak counts), the "
         "journal-binding rules, and the release.py policy-recompile flow.",
         "Publishable today — every number already traces to committed files "
         "(portable-cpu-comparison.json, compact-gather-physical-ncs1.json, "
         "labs/shave_models/boolean/measurements/soak-compact-30m-ncs1.json, RELEASE-NCS1.md), so the "
         "runbook needs no new measurements."),
    ],
    "form-localization": [
        ("code",
         "Extend predict() in labs/shave_models/device.py so the resident --serve JSONL worker accepts "
         "an {\"image\": path} request for the forms bundle — pixels() → infer → points() → scale by "
         "image.size, mirroring the existing --image path — turning localization into a resident lane "
         "instead of a cold CLI call per image.",
         "Closes the image-ingest gap (device.py:66 raises on image requests); done when an image "
         "request served by a loaded bundle returns the same four points as the --image path, verified "
         "host-side against the digest-checked bundles/forms/model.onnx."),
        ("docs",
         "Publish a forms generalization and acceptance note stating the deployment envelope: "
         "same-renderer scope (fixed 384×256 panels, light tones), per-role ceilings (checkbox 65/90 "
         "device = 73.3% FP32 test ceiling, radio 76/90 = 84.4%), one-point-per-role no-abstention "
         "semantics, and the integration contract for callers.",
         "Closes the buyer-facing \"what 89.2% covers\" gap; publishable now from committed model.json, "
         "device-evaluation.json and cases.py limits alone."),
        ("device",
         "Preregistered NCS1 soak of the forms bundle: ≥60 min continuous replay of the frozen "
         "90-render test set (fixtures_sha256 "
         "f32f3e8aca7d6e3c4e5bc6d183e17c0c428a6526d27c07b647bc68fbcfaa5478), measuring per-cycle "
         "correct count and p50/p95 drift against the two committed records.",
         "Pass gate: every cycle ≥319/360 correct and sustained p95 ≤ 45.49 ms (the committed record's "
         "p95) with zero wedged sessions requiring a replug; a miss or a USB drop falsifies the "
         "steady-state claim."),
    ],
    "hybrid-decode": [
        ("code",
         "Add an incremental KV-cache step path to the shim's step loop so each step appends one "
         "token's rows instead of re-embedding the full 32-token prefix.",
         "Closes when the cached-step CPU path produces logits identical to the recompute-each-step CPU "
         "path on a fixed-seed prompt — runnable today without a stick; the s/token win itself is then "
         "measured by the device item below."),
        ("code",
         "Wire the SmolLM2 tokenizer into the harness with a --prompts option so teacher-forced parity "
         "runs on real-text trajectories instead of random token IDs.",
         "Closes when a CPU-only run records per-step parity on a committed real-prompt file under the "
         "same 24-context/8-step protocol the stick run uses."),
        ("device",
         "Preregistered stick run: compile the FP32-handoff multi-graph variant (more, smaller graphs "
         "per the campaign's documented fix class, hidden states shuttled as FP32) and measure "
         "teacher-forced per-step parity and s/token on the same 24-context/8-step protocol.",
         "Preregistered gate — pass = parity >= 90% per-step (vs the recorded 7/192 = 3.65%, against "
         "the 97% the 12-layer TinyStories control reached, docs/shave/VERIFY_2026_CAMPAIGN.md:213-215) "
         "with first-step >= 20/24 (vs 2/24) and s/token not worse than 1.54 s; any allocation success "
         "below the parity gate keeps the case FAILED-OPEN(numeric)."),
    ],
    "intent-routing": [
        ("code",
         "Expose route confidence in the serving path: labs/shave_models/device.py predict() already "
         "computes the full score vector before the argmax (line 71), so return the normalized top-1 "
         "score (and optional top-k) next to proposal and pass it through myriad_classify_intent in "
         "src/myriadforge/unsloth_mcp.py.",
         "Closes when the replay output and the MCP tool both carry a score field with decision labels "
         "unchanged on the committed 2,376/2,967 replay, letting callers threshold low-certainty routes "
         "to fallback with no stick re-run."),
        ("device",
         "Preregistered NCS1 stick run: replay the intent bundle's 2,967-fixture test set in a "
         "20-minute steady-state soak at routing duty, measuring per-minute p50/p95, drift and decision "
         "correctness (the labs/shave_models device.py --test replay protocol under the thermal-probe "
         "conditions used for the vision and detection lanes).",
         "Pass iff soak p95 stays ≤ 3.08 ms (the committed cold p95) with no p95/p50 split ≥ 2× (the "
         "thermal probe's throttle signature) and decisions remain 2,376/2,967; any other result is a "
         "fail and blocks sustained-routing claims."),
        ("docs",
         "Publish a per-class reliability annex for the 91-label taxonomy in the intent case page, "
         "derived from the two committed evaluation JSONs: the 15 zero-coverage labels, the near-zero "
         "tails, and the one held-out label missing from training (model.json:109).",
         "Closes when integrators can see, before deployment, which of the 91 routes carry measured "
         "evidence and which should route to fallback — publishable now from device-evaluation.json and "
         "the 2026-12-20 re-run alone."),
    ],
    "keyword-spotting": [
        ("code",
         "Build a pollen streaming harness in apps/: window a WAV or mic stream into static [1,16,96] "
         "float32 frames, run them through the verified pollen graph on the stick, and emit timestamped "
         "wake events.",
         "Makes an end-to-end wakes-per-hour / false-wake measurement runnable in-repo, the same metric "
         "podcast-vad already publishes."),
        ("docs",
         "Publish a keyword-spotting accuracy protocol doc that preregisters the case-specific gate "
         "before any device accuracy run: keyword hit-rate and false-wakes-per-hour on a labelled test "
         "set at a fixed decision threshold, with parity (cosine >= 0.999) as a precondition.",
         "Names the accuracy gate in advance so the later device accuracy run is preregistered, not "
         "post-hoc."),
        ("device",
         "Run a preregistered always-on soak of the pollen graph on the NCS1 at wake-word duty: "
         "continuous windowed inference for a multi-hour run measuring p50/p95 latency drift, "
         "throughput drift and device failures/dropouts.",
         "Pass = no p95/p50 split and zero device failures or USB dropouts for the full run (the "
         "thermal-reliability methodology's throttle and zero-failure criteria); fail = any p95/p50 "
         "split or a stick dropout requiring replug."),
    ],
    "mcp-integration": [
        ("code",
         "Cache one resident worker process per NCS1 model (policy, intent, voice) behind the existing "
         "stick lock, so alternating tool calls reuse a warm graph instead of closing and reloading the "
         "worker.",
         "An alternating myriad_policy_decision / myriad_classify_intent / myriad_classify_voice_command "
         "sequence completes with zero worker restarts on the hot path (today every switch tears down "
         "and reloads — src/myriadforge/unsloth_mcp.py:305-312)."),
        ("code",
         "Return myriad_embed_texts vectors out-of-band — write the result JSON to a file and return "
         "the path with shape and placement, or a packed representation — instead of inlining "
         "vectors.tolist() in the MCP text content.",
         "A 16-text call at 768 dimensions no longer overflows the 4,096-token agent chat context the "
         "case page flags (tools/usecase_guide/cases.py:713)."),
        ("device",
         "Preregistered stick run: drive the running bridge (streamable-http) through a 500-call mixed "
         "sequence across all five tools on the deployed NCS1+NCS2 host, recording end-to-end per-call "
         "latency, worker restart counts, and placement labels on every response; pass = 100% "
         "placement-labeled responses, zero unplanned worker crashes, and intent/voice end-to-end p95 "
         "≤ 20 ms against the published device p95s of 2.41-3.08 ms (intent) and 3.14-3.89 ms (voice); "
         "fail on any unlabeled placement or a crash outside a designed model switch.",
         "The end-to-end verification stops being a single recorded Unsloth Studio session and becomes "
         "a preregistered stability+latency record at sequence scale."),
    ],
    "object-detection": [
        ("code",
         "Commit tools/export_yolox.py that regenerates yolox-tiny-op11.onnx from torch.hub weights at "
         "opset 11 (mirroring tools/export_whisper_15s.py) plus an --opset 9 variant that decomposes "
         "SiLU for the 2020.3.2 model optimizer, and point yolox_decode.py/yolox_soak.py at the in-repo "
         "artifact.",
         "The regenerated ONNX matches the campaign export tensor-by-value on a host check, so the "
         "silent D:/models/verify-2026 fallback at tools/vision/yolox_decode.py:36-39 and "
         "tools/ncs2/yolox_soak.py:47-48 disappears; the opset-9 variant itself stays gated by the "
         "device item."),
        ("code",
         "Add a --frames mode to tools/vision/yolox_decode.py that letterbox-resizes real images to the "
         "static 1×3×416×416 input, runs the stick, decodes to boxes JSON, and reports "
         "device-vs-same-IR-CPU detection agreement (IoU ≥ 0.5 match rate) per frame.",
         "Real frames flow stick → boxes end-to-end in-repo with a recorded agreement number — the "
         "prerequisite for any mAP claim; the accuracy gate itself remains a preregistered stick run, "
         "not this code item."),
        ("device",
         "Preregistered NCS1 requeue stick run: convert the opset-9/SiLU-decomposed export with the "
         "2020.3.2 MO and run tools/ncs1/verify_2026_ncs1.py on yolox-tiny.",
         "The run measures MO conversion success, cosine vs the same-IR CPU reference, and device infer "
         "latency at 416×416 on the ma2450; PASS = MO converts + cosine ≥ 0.999 (the verifier's "
         "match_mode as on NCS2) + final IR under the 25.6 MB NCS1 single-graph limit (est. 10.1 MB "
         "FP16 per yolox-tiny.ncs1.json:9) — any miss keeps the lane FAILED-OPEN and the NCS2-only "
         "option stands."),
    ],
    "podcast-vad": [
        ("code",
         "Wire the pending neural slot in apps.podcast.triage to the committed vad/1 bundle: a --device "
         "myriad path that frames each window to the [1,1,40,200] input shape and scores it through "
         "labs/shave_models/device.py, stamping device attribution and the chosen threshold into the "
         "event index.",
         "The always-on front-end then runs the graph that measured 0.0 false wakes/hour at 0.9 instead "
         "of the RMS heuristic — buildable now from the committed bundle manifest (input_shape), "
         "device.py and the existing triage skeleton."),
        ("device",
         "A preregistered NCS1 stick run re-scores the documented eval_vad.py --sweep on the frozen "
         "fixtures and evaluates the bundle's acceptance block on framed end-to-end numbers (host "
         "framing + device inference, not precomputed features).",
         "Pass/fail gate preregistered from vad_spec.py:63-70: p95 ≤ 12.0 ms per window absolute AND "
         "≤ 2.0× the same-session zero-compute-gap p95, speech recall ≥ 0.98, false wakes ≤ 1.0/hour — "
         "the run measures whether the committed 9.95 ms p95 clears that gate on honest timing and "
         "forces reconciliation with the manifest's stricter 6.0 ms."),
        ("docs",
         "Publish a VAD placement decision note that sets the committed threshold sweep (0.5 → 13.5 "
         "false wakes/hour at 99.38% recall vs 0.9 → 0.0 at 98.23%) and the paired-gap ratio (1.59 p95 "
         "vs the zero-compute gap) beside the DESED comparator record (native graph 411/561 events + 93 "
         "false wakes vs continuous CPU Silero 474/561 + 51), with a per-site rule for when ~1 W "
         "always-on placement beats indoor quality.",
         "Gives an enterprise buyer the honest quality-vs-placement trade in one document — publishable "
         "now from committed evidence (device-evaluation-myriad.json, paired-gap.json, "
         "labs/SUITES.md:112-122)."),
    ],
    "text-embeddings": [
        ("code",
         "Add a batch corpus mode to the static embedder — a many-text encode path on StaticEncoder "
         "plus a JSONL CLI mode that tokenizes and encodes a whole corpus in one process against the "
         "already-compiled MYRIAD graph.",
         "Corpus indexing amortizes the measured 3,562.65 ms compile_and_load "
         "(tools/ncs2/measurements/static-embedder/scifact-hybrid-physical-16.json:13) across documents "
         "instead of paying it per document, with per-vector cosine vs the CPU path still ≥ 0.9999995."),
        ("code",
         "Digest-pin the index↔encoder contract: compute the tokenizer/table/lexical-weights "
         "fingerprint on every StaticEncoder construction (not only when a context adapter is present) "
         "and fail closed on any mismatch with the index-side record.",
         "Turns the documented shared-table/tokenizer/frequency-weights contract "
         "(docs/NCS2_STATIC_EMBEDDER.md:31) into an enforced check — encoding against a mismatched "
         "index fails instead of returning silently wrong vectors."),
        ("device",
         "Preregistered NCS2 stick run: a ≥ 30-minute continuous soak of the hybrid 5,120-dim encoder "
         "at its 10.6 ms batch-one duty in one device session, measuring per-minute p50/p95 latency "
         "drift and worst cosine vs the CPU reference over time.",
         "Pass = no p95/p50 split (the repo's throttling signature — no thermal duty-cycle engagement "
         "at embedder duty) and worst_cosine ≥ 0.999999 sustained to the end of the run; fail = any p95 "
         "doubling or cosine dipping below 0.999999."),
    ],
    "thermal-reliability": [
        ("code",
         "Parameterize thermal_drift_probe.py with a CLI (--model, --minutes, --condition-name, --out) "
         "that defaults to the three recorded conditions, keeping the 10 s watchdog, 2-min gap "
         "checkpoints and chip-suffix device pinning.",
         "An enterprise workload can be thermally qualified without editing hard-coded research paths "
         "(tools/ncs1/thermal_drift_probe.py:40-41, 58-62)."),
        ("docs",
         "Publish a thermal-qualification runbook stating the acceptance rule numerically — onset = "
         "first minute with p95 > 1.3× the first-9-minute p50 median, recovery within 5% of cold p50, "
         "both already satisfied by the committed run (onset minute 10; recovery +1.42% / −0.11% / "
         "−3.32% across the three conditions) — and recording the dense duty-cycle graph's footprint "
         "(743,704 params, 1.487 MB FP16 per the manifest dense_gate_variants.py:110-114 computes).",
         "Soak acceptance no longer rests on reading charts, and the smallest-control claim "
         "(MobileNetV2-7, 6.65 MB) is contextualized against the duty-cycle graph's unstated size."),
        ("device",
         "Preregister a three-repeat characterization soak of the NCS1 max-dense condition — separate "
         "sessions on different days with recorded ambient temperature and USB port, measuring "
         "per-minute p50/p95, onset minute and post-idle recovery variance across repeats.",
         "Pass = duty-cycle onset lands at minute 10 ± 2 with p95 doubling (~10→~21 ms) and recovery "
         "p50 within 5% of cold in all three repeats; fail = any repeat with onset earlier than minute "
         "5 (deployment-blocking) or no reproducible onset — promoting the map from single-run baseline "
         "to characterization (thermal-drift.json:3-4)."),
    ],
    "tts": [
        ("code",
         "Commit an ONNX graph-rewrite tool that converts ConvTranspose1d into mathematically "
         "identical 2D convolutions with a max-error-0.0 self-test on synthetic graphs, making the only "
         "known HiFi-GAN-vocoder-on-MA2450 fix reproducible instead of a one-off hand edit.",
         "Tool lands when it rewrites a synthetic ConvTranspose1d graph to 2D with max-error 0.0 in its "
         "self-test — the FAILURES.md:31 rewrite becomes a committed, rerunnable artifact."),
        ("docs",
         "Publish a procurement-facing CueBall deployment note under docs/ consolidating the measured "
         "ledger (v0.2 960-byte graph 63 ms / 48.9% WER; v0.3 full 37.9 MB 10.517 s / 28.6%; student "
         "17.1 MB 3.343 s / 29.9%; CPU student 0.790 s / 26.0%; Kokoro-82M 4.3%), the host-dependency "
         "list and every missed gate (v0.2 tiles 10.3-17.9% vs 20%; v0.3 <14.8% stretch).",
         "Publishable now: every number in the note traces to the case Measured table "
         "(tools/usecase_guide/cases.py:406-415) and the CueBall rows of docs/shave/FAILURES.md:29-32."),
        ("device",
         "Preregistered NCS1 stick run: a >=15-minute continuous CueBall v0.3 student synthesis soak "
         "measuring per-utterance latency p50/p95 drift across the soak plus matched-ten-prompt WER at "
         "start vs end of soak.",
         "Pass = no p95/p50 split at any point in the soak (the repo's throttle signature) and "
         "end-of-soak matched-set WER no worse than the recorded 29.9% median; fail if either trips — "
         "this closes the TTS-duty condition the thermal map (tools/usecase_guide/cases.py:606-616) "
         "does not cover."),
    ],
    "vector-search": [
        ("code",
         "Rewrite apps/knn_engine/capacity.py to check the measured ceilings per lane — NCS1: resident "
         "weights under 25.6 MB/graph, Gemm output ≤20k wide, gather ≤16,384 elements; NCS2: ~224 MiB "
         "across all resident graphs — and have the engine pass the chosen lane into that check before "
         "building the graph.",
         "The engine refuses any (lane, n, dim) combination the measured tables say hangs at first "
         "inference, wedges, or silently returns zeros — including its own --n 100000 default when "
         "pointed at an NCS1."),
        ("code",
         "Add a shard builder and version stamp to apps/knn_engine that splits any table past the "
         "20k-score / 16,384-gather limits into multiple within-limit resident graphs, stamps each "
         "artifact with the index version and the embedding model that feeds it, and merges shard "
         "scores on the host.",
         "Growing or rotating an index stops being one oversized convert — every shard respects the "
         "measured ceilings and is pinned to the model version that embeds into it."),
        ("device",
         "Preregistered NCS1 stick run: build the 10k×256 batch-32 FP16 graph, stream a committed "
         "real-embedding fixture through it, and measure recall@10 of the device's FP16 scores plus "
         "host TopK against a host FP32 brute-force reference, alongside sustained queries/sec.",
         "Pass = recall@10 ≥ 0.95 and sustained qps ≥ 242 (85% of the recorded ~285 queries/s) with "
         "zero silent-zero batches; any silent-zero output, first-inference hang, or USB drop fails the "
         "run — closing the unmeasured retrieval-quality cost of FP16-on-stick scores."),
    ],
    "vision-gate": [
        ("docs",
         "Publish a provenance note for the vision-gate bundle (bundle README or the use-case page) "
         "stating which ONNX digest the committed evaluation scored (c8e60406…), which the bundle ships "
         "(e0069220…, the hash model.json:131 declares), that the sealed 99.9%/99.8%/0.0%/8.1 ms "
         "numbers live only in labs/suites.json:116, that the frozen spec's task text "
         "(vision_gate_spec.py:9) predates the suite's corrected v1 semantics, and that apps/gate, "
         "apps/footage and apps/cascade still default to the ImageNet gate.",
         "an enterprise reader can determine from the repo alone which model every committed number "
         "describes and which defaults are known-bad, without touching the frozen spec (the suite's "
         "rule: any change bumps the version and re-records — labs/SUITES.md:16)."),
        ("code",
         "Extend labs/shave_models/eval_vision_gate.py so its acceptance block enforces all five "
         "vision_gate_spec.ACCEPTANCE gates — adding the missing min_nontrigger_fixtures row — and "
         "derives the report's caveat and task semantics from the spec version instead of the "
         "hard-coded v0 text at eval_vision_gate.py:119-120.",
         "a rerun over the committed diagnostic split reports min_nontrigger_fixtures FAIL at 78/300 "
         "instead of an unqualified pass, and an all-pass report is only writable from a split with "
         "≥300 non-trigger fixtures."),
        ("device",
         "A preregistered NCS1 stick run re-evaluating the shipped model.onnx (sha256 e0069220…) with "
         "eval_vision_gate.py --device myriad over the diagnostic split and a sealed manifest "
         "(manifest-sealed.jsonl, --split sealed) carrying ≥300 non-trigger fixtures, measuring "
         "accuracy, trigger recall, non-trigger fire-rate and sync batch-1 p50/p95 per split.",
         "pass requires every vision_gate_spec.ACCEPTANCE gate to report pass on both splits — "
         "accuracy ≥ 0.90, fire-rate ≤ 0.10, recall ≥ 0.95, p50 ≤ 60 ms, ≥300 non-trigger fixtures — "
         "with the new report's model_digests.onnx_sha256 equal to the shipped e0069220… hash, "
         "superseding the stale c8e60406… verdict as the committed sealed evidence."),
    ],
    "voice-commands": [
        ("code",
         "Add a host timing lane for the voice bundle (a labs/shave_models script or a --backend host "
         "flag on device.py) that loads the same compiled FP16 IR on the CPU plugin and replays the "
         "same 901-fixture test set with the runner's existing p50/p95 report.",
         "Closes the unmeasured-host-placement gap: today the runner refuses to run without a visible "
         "MA2450 and both records are MYRIAD-only (labs/shave_models/device.py:43-50)."),
        ("code",
         "Add rejection to the voice decision path: a calibrated confidence gate (top-1 logit / top-2 "
         "margin threshold) on device.py's voice CLI and serve outputs that returns proposal null "
         "instead of an in-vocabulary guess, plus a sweep script that calibrates it on the frozen test "
         "replay.",
         "Closes the open-set gap: today every clip is forced into one of eight words by a bare argmax "
         "(labs/shave_models/device.py:201-203)."),
        ("device",
         "Preregistered NCS1 stick run: one session replays the 901-clip voice test set with per-clip "
         "wall-clock timing that includes host WAV parse and mel extraction, alongside host-side "
         "CPU-plugin timing of the same fixtures, both written to a committed verdict JSON.",
         "Pass gate: device decisions match the committed record exactly (817/901, reference agreement "
         "1.0) and both placements' end-to-end p95s are published; the stick stays the recommended "
         "placement only if its end-to-end p95 is at or under the host's, otherwise the option flips to "
         "host-only."),
    ],
    "voice-to-tool": [
        ("code",
         "Extend eval_voicetools.py to take a sealed-manifest split (the make_sealed_negatives.py "
         "output) and emit a single sealed-acceptance verdict JSON reporting all four ACCEPTANCE gates "
         "— exact match, false-action rate, p95 end-to-end and held-out-negative count.",
         "the ≥300-negative sealed lane becomes runnable end-to-end in-repo, with the verdict schema "
         "enforcing tools_spec.ACCEPTANCE (exact ≥ 90%, false ≤ 1%, p95 ≤ 300 ms, ≥ 300 negatives) "
         "before any stick time is booked"),
        ("device",
         "Preregistered NCS1 stick run: replay the frozen 2,680-clip fixture set plus the sealed ≥300 "
         "negative set with the utterance rule on the resident v2 graph, measuring exact ordered-call "
         "match, false-action rate on negatives and per-window end-to-end p95 — also refreshing the "
         "bundle's verdict file past the committed v1 report.",
         "pass = exact ≥ 90%, false actions ≤ 1%, p95 ≤ 300 ms and ≥ 300 held-out negatives per the "
         "preregistered tools_spec.ACCEPTANCE block; any miss is recorded as a fail, not re-thresholded"),
        ("code",
         "Build the confidence suite's planned risk-coverage curves for voicetools: sweep "
         "FIRE_THRESHOLD, SLOT_FIRE_THRESHOLD and the two-stage command threshold over cached "
         "development logits, count every abstention, and freeze the operating point to carry into the "
         "sealed run.",
         "a frozen operating point with false actions ≤ 1% on the dev split at a recorded exact-match "
         "cost — the entry condition for the device run"),
    ],
}

# Roadmap records, keyed by the ROADMAP_POTENTIAL names (the spec slugs carry a
# "roadmap · " prefix that the keys here drop).
ROADMAP_NOTES = {
    "Mirage vision features (describe / OCR-lite)":
        "Would add on-stick describe/OCR-lite vision for the decoded Mirage model — a few MB of FP16 "
        "tower weights resident on the NCS2 with the stem already inferring at 21.8 ms p50, versus the "
        "describe output that today comes only from the host-CPU ctypes harness.",
    "BGE embeddings on NCS2":
        "Would put the full 33.6M-param bge-small-en-v1.5 (~67 MB FP16) resident on the NCS2 for "
        "embeddings without the distilled static-embedder student's quality cost — a one-graph "
        "footprint well inside the 224 MiB envelope.",
    "Dictation student (asr suite)":
        "Would add the first trained dictation lane — a windowed conv-CTC encoder student ≤ 25 MB "
        "resident on the NCS1 (direct-ish on NCS2) — riding the whisper-tiny front end that already "
        "passes both sticks at the 15-s window.",
    "functiongemma teacher → tool-call student v3":
        "Would add a typed tool-call student v3 distilled from the 270M functiongemma teacher — a "
        "≤12M-param student in the proven voicetools shape on the NCS1, while the teacher itself stays "
        "off the sticks at 872 MB FP16 (3.9× the NCS2 envelope).",
    "Multi-stick pool (fast-first MULTI)":
        "Would add throughput capacity, not memory relief — a two-stick MULTI pool ordered fast-first "
        "at async depth 4 measures 74.2 inf/s vs 66.5 for the fast stick alone (+12%); the footprint is "
        "a second stick plus a serving-path change.",
    "MobileNet-V5 hybrid offload":
        "Would add a partial-offload vision encoder for Gemma 3n — stages 0-2 as one 135 MB FP16 device "
        "graph on the NCS2 with stage 3 (423 MB) plus the embedding projection (9 MB) on the host, "
        "keeping 135 of the tower's 597 MB off the host.",
}

ROADMAP_GAPS = {
    "Mirage vision features (describe / OCR-lite)": [
        "The stem run's verdict is FAILED-OPEN at stage numerics: device-vs-CPU cosine 0.982433 with "
        "max_abs 0.506923, against the C3 gate of ≥0.999 image-feature cosine — "
        "tools/ncs2/measurements/verify-2026/mirage-stem.ncs2-native.json.",
        "Only the stem (tensors 319-332) is exported — the stage mask is omitted and the multi-scale "
        "DenseHead taps are not in the graph, so no full vision forward runs on-device — "
        "tools/ncs2/mirage_vision.py.",
        "The golden check against cactus_describe is recorded as unverified (\"later session\"); the "
        "golden reference exists only as the host-CPU ctypes harness and end-to-end describe agreement "
        "has never been measured — tools/mirage_describe.py.",
        "Depthwise convolutions ship as a Pad/Slice/Mul/Add unroll because of a GroupConvolution "
        "factory bug in this wheel, and unroll-vs-GroupConvolution parity on MYRIAD was never measured "
        "— tools/ncs2/measurements/verify-2026/mirage-stem.ncs2-native.json.",
    ],
    "BGE embeddings on NCS2": [
        "The conversion ladder is exhausted at FAILED-OPEN — LayerNorm lowering, GatherElements folding, "
        "BOOL elimination, 8/8 hang, default hang and the HETERO rung all tried, with the dynamic "
        "attention-head Reshapes still raising dynamic_to_static_shape_reshape GENERAL_ERROR — "
        "docs/shave/VERIFY_2026_CAMPAIGN.md.",
        "No device numbers exist for BGE at all — no compile, no latency, no parity measurement; the "
        "matrix row is still attempt/pending with only ladder progress — docs/shave/VERIFY_2026_CAMPAIGN.md.",
        "Only the LayerNorm-lowering pass is committed (tools/lower_layernorm.py); the "
        "GatherElements-folding pass the ladder relied on is not in the tree, so the ladder is not "
        "fully reproducible from the repo — docs/shave/VERIFY_2026_CAMPAIGN.md.",
        "The row is explicitly deprioritized because the static-embedder student covers the role, so "
        "nothing currently pulls it out of the backlog — docs/shave/VERIFY_2026_CAMPAIGN.md.",
    ],
    "Dictation student (asr suite)": [
        "The asr suite is spec-only — it is listed 'spec' with the planned gate 'real-time factor <=1 at "
        "acceptable WER per language' and no frozen artifacts yet — labs/suites.json.",
        "The asr row still reads 'spec (after vad)', and the trainer directory holds trainers for vad, "
        "voicetools, forms, grounding, retrieval and vision-gate but none for a CTC dictation student — "
        "labs/SUITES.md.",
        "Training corpora and labelled replays live outside the repo under the research workspace, "
        "digest-checked rather than committed — labs/shave_models/fetch_data.py.",
        "The Whistle teacher's size is unknown — params and FP16 MB are '?' in the matrix and the row "
        "records only 'cached' — docs/shave/VERIFY_2026_CAMPAIGN.md.",
    ],
    "functiongemma teacher → tool-call student v3": [
        "The disqualification is memory-math only (stage 'memory-math'): no teacher forward, not even on "
        "host CPU, has produced the hidden states and labels a student would distill from — "
        "tools/ncs2/measurements/verify-2026/functiongemma-270m.ncs2.json.",
        "The baseline to beat is recorded at the v2 generation (74.9% exact / 6.8% false / 27.8 ms) and "
        "no v3 typed-tool-call student has been trained — docs/shave/2026_MODELS_ON_THE_STICKS.md.",
        "The teacher weights are a gated-HF download outside the repo's fixtures, reproducible only from "
        "the cache whose license was accepted 2026-12-19 — "
        "tools/ncs2/measurements/verify-2026/functiongemma-270m.ncs2.json.",
    ],
    "Multi-stick pool (fast-first MULTI)": [
        "Verified at probe level only — the numbers come from a standalone 100-iteration probe of one "
        "MobileNetV2-7 IR, not from the serving path — tools/ncs1/measurements/multi-stick-probe.json.",
        "The probe hard-codes its model outside the repo (the recorded \"model\" field points to "
        "D:\\NTVStudy\\models\\ncs1\\ir\\mobilenetv2-7.xml) and runs only the NCS1 lane — "
        "tools/ncs1/measurements/multi-stick-probe.json.",
        "The stick service resolves exactly one device suffix per lane and raises when it is absent; "
        "there is no MULTI composite or pool placement in the service — src/myriadforge/stick_service.py.",
    ],
    "MobileNet-V5 hybrid offload": [
        "The two-sided verdict is memory-math from a safetensors scan (552 tensors, 298.6M params) — no "
        "stage graph has been compiled or inferred on a stick — "
        "tools/ncs2/measurements/verify-2026/mobilenet-v5-300m.ncs2.json.",
        "There is no MobileNet-V5 slicer or host-side stage-3/projection runner in the tree; the only "
        "hybrid shim in the repo is the SmolLM2 two-graph decode shim — tools/ncs2/shim_two_graph.py.",
        "Slicing inside stage 3 (218 blocks, ~2 MB per block) is documented as mechanically possible via "
        "the shim pattern but heavy, so the ~423 MB host share stands unless that lane is built — "
        "tools/ncs2/measurements/verify-2026/mobilenet-v5-300m.ncs2.json.",
    ],
}

ROADMAP_BUILD_ITEMS = {
    "Mirage vision features (describe / OCR-lite)": [
        ("code",
         "Extend tools/ncs2/mirage_vision.py from the stem to the full vision forward — body hconv + "
         "attention layers, stage_mask and multi-scale taps included — dumping tensors against the "
         "cactus_describe golden.",
         "The three unverified items in the stem record (golden check, stage_mask, multi-scale taps) "
         "close together, giving the preregistered run a complete graph."),
        ("device",
         "Preregistered NCS2 run of the full-tower graph measuring end-to-end describe agreement vs the "
         "cactus_describe golden, image-feature cosine vs host CPU, and p50/p95 latency.",
         "Pass = image-feature parity ≥ 0.999 cosine with p95 inside the USB envelope (the C3 gate in "
         "docs/shave/2026_MODELS_ON_THE_STICKS.md); fail moves the row to the failure catalog."),
    ],
    "BGE embeddings on NCS2": [
        ("code",
         "Write a reshape-elimination pass — fold or const-slice the attention-head Reshapes into static "
         "shapes — beside the committed surgery tools (tools/lower_layernorm.py, "
         "tools/export_whisper_15s.py) and commit the folding pass with it.",
         "The documented requeue condition — eliminating the dynamic attention-head Reshapes before "
         "HETERO (docs/shave/VERIFY_2026_CAMPAIGN.md:141-144)."),
        ("device",
         "Preregistered NCS2 compile+verify of the fixed graph, measuring cosine vs same-IR CPU and "
         "per-text latency at the embedder duty.",
         "Pass = compile+infer OK with cosine ≥ 0.999 vs same-IR CPU (the campaign's parity bar); any "
         "hang or GENERAL_ERROR moves the row to the failure catalog."),
    ],
    "Dictation student (asr suite)": [
        ("code",
         "Freeze the asr spec per the suites.json contract — asr_spec.py with the RTF/WER gates, a "
         "fixtures manifest and a reproducible, SHA-256-verified builder.",
         "asr leaves 'spec (after vad)' status in labs/SUITES.md with gates a device run can be "
         "preregistered against."),
        ("code",
         "Train the windowed CTC encoder student against Whistle teacher outputs, sized so the converted "
         "FP16 IR bin lands inside the NCS1 gate.",
         "The student IR sits inside the NCS1 (5.1, 25.6) MB weight budget at the ≤ ~12M-param shape "
         "(docs/shave/2026_MODELS_ON_THE_STICKS.md:14)."),
        ("device",
         "Preregistered NCS1 run of the student measuring real-time factor and WER on frozen held-out "
         "windows per language.",
         "Pass = RTF ≤ 1 at acceptable WER (the suite's planned gate); fail moves the row to the "
         "failure catalog."),
    ],
    "functiongemma teacher → tool-call student v3": [
        ("code",
         "Build the teacher-side distillation harness: a host-CPU functiongemma forward that dumps "
         "hidden states and typed tool-call labels over the voicetools utterance set.",
         "The memory-math-only verdict gains an executed teacher forward — the input the ≤12M student "
         "needs before any training run."),
        ("code",
         "Train the ≤12M dense-conv tool-call student on those labels with honest metrics in model.json, "
         "converted to the NCS1 FP16 IR.",
         "The student IR lands inside the 25.6 MB NCS1 gate with the ≤12M-param proven shape held."),
        ("device",
         "Preregistered NCS1 run measuring exact-match, false-call rate and p95 latency on ≥300 "
         "held-out negatives.",
         "Pass = exact > 74.9% at p95 ≤ 27.8 ms (beating the recorded v2 bar; the suite contract's "
         "release gate is ≥90% exact / ≤1% false / p95 ≤300 ms per labs/suites.json); fail moves the "
         "row to the failure catalog."),
    ],
    "Multi-stick pool (fast-first MULTI)": [
        ("code",
         "Add MULTI pool placement to myriadforge-serve — composite MULTI: device strings ordered "
         "fast-first with an async-depth knob per lane.",
         "The probe's rule (fast-first at depth 4, or depth ≥ 8, per docs/NCS2_ROADMAP.md:193) becomes "
         "a serving option instead of a script."),
        ("code",
         "Parameterize tools/ncs1/multi_stick_probe.py (--model/--devices) so the probe runs against any "
         "committed bundle instead of the hard-coded research-workspace IR.",
         "The fixtures-outside-repo caveat on the probe record; the serving-path numbers become "
         "reproducible from the repo."),
        ("device",
         "Preregistered serving-path run over the mixed ma2450+ma2480 pair measuring end-to-end "
         "requests/s and p50 at fast-first depth 4 vs depth 8 vs single-fast-stick.",
         "Pass = pooled serving throughput above the single-fast-stick baseline measured in the same "
         "run, with p50 no worse than the fast-alone p50 (28.2 ms in the probe); fail moves the row to "
         "the failure catalog."),
    ],
    "MobileNet-V5 hybrid offload": [
        ("code",
         "Build the sliced exporter and hybrid runner: stages 0-2 as one static device graph, stage 3 + "
         "embedding projection executed on the host, reusing the shim_two_graph.py pattern.",
         "The documented requeue lane — the \"sliced multi-graph variant\" "
         "(docs/shave/VERIFY_2026_CAMPAIGN.md:153-155)."),
        ("device",
         "Preregistered NCS2 run compiling the 135 MB stages 0-2 graph and measuring end-to-end top-1 "
         "agreement vs host on frozen fixtures.",
         "Pass = top-1 agreement ≥ 99% vs host on frozen fixtures with the graph allocating without OOM "
         "(the C4 gate, docs/shave/2026_MODELS_ON_THE_STICKS.md); fail moves the row to the failure "
         "catalog."),
    ],
}
