"""Content of the use-case pages (docs/use-cases/<slug>/).

Commands follow each tool's own documented usage and were checked against its
argparse on 2026-12-20; the whisper and pollen recipes were re-executed on both
sticks that day, the four NCS1 lab bundles (intent, voice, forms, grounding)
were replayed on their labelled test sets, and the NCS2 static embedder's
single-query command was run on both backends. Every number traces to a verdict
file, a measurement JSON or the linked research note — not to a summary table.
The list order is the home-page card order — the three featured (dark) cards
are placed so the 3-column grid fills without a hole (18 cards + 3 extra
row-spans = 21 cells).
"""
from __future__ import annotations

from render import GH, keep, num

NCS1 = r"tools\ncs1\.venv\Scripts\python.exe"
NCS2 = r"tools\ncs2\.venv\Scripts\python.exe"
CAMPAIGN = ("Verify-2026 campaign", f"{GH}/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md")
QUIRKS = ("Measured limits (quirks)", f"{GH}/blob/main/docs/shave/DEVICE_QUIRKS.md")
FAILURES = ("Failure catalog", f"{GH}/blob/main/docs/shave/FAILURES.md")
# Verify-2026 verdict files, committed beside the lane they ran on
V2 = f"{GH}/blob/main/tools/ncs2/measurements/verify-2026"
V1 = f"{GH}/blob/main/tools/ncs1/measurements/verify-2026"
# The lab bundles run through device.py / eval_*.py inside the NCS1 Python 3.7 venv.
LAB = "$lane = (Resolve-Path tools/ncs1).Path\n$lab = 'labs/shave_models'\n"
# Committed lab records: each bundle's evaluation, its manifest, and the 2026-12-20 replay
BUNDLE = f"{GH}/blob/main/labs/shave_models/bundles"
RERUN = "device-evaluation-2026-12-20.json"
EMBEDDER = f"{GH}/blob/main/tools/ncs2/measurements/static-embedder"
# The labelled replays read the fixtures fetch_data.py downloads.
DATA = "$data = 'D:/models/ncs-shave-research'  # the fetch_data.py cache directory\n"
# What the 2020.3 runtime prints around a device session, and what the timings cover.
NOISE = ("The 2020.3 runtime prints <code>[E:] [BSL] found 0 ioexpander device</code> on every run, and "
         "sometimes <code>XLinkResetRemote:249 can't wait dispatcherClosedSem</code> as the process exits. "
         "Both are normal on this host: the exit code stays 0 and the result is unaffected.")
SCOPE = ("Latency is a synchronous batch-one call after five warm-ups, in one device session per model. "
         "Host feature extraction and model load are outside it: cold network load took 1.64–1.89 s in the "
         "committed records and 1.38–1.45 s in the re-run.")
# The campaign tools carry the research workspace's paths; say so wherever they are used.
CAMPAIGN_PATHS = (
    "The campaign tools keep their own paths: the verifiers cache IR and write verdicts under "
    "<code>D:/models/verify-2026</code>, and the NCS1 tools load the 2020.3.2 runtime from "
    "<code>tools/ncs1/ov2020</code> (created by <code>setup_env.ps1</code> in the checkout you run from). "
    "Edit those constants before running on another machine.")


def code(tag, title, text, files, bullets=()):
    return {"kind": "code", "tag": tag, "title": title, "text": text, "bullets": bullets, "files": files}


def table(tag, title, text, headers, rows, note=None, bullets=()):
    return {"kind": "table", "tag": tag, "title": title, "text": text, "bullets": bullets,
            "headers": headers, "rows": rows, "note": note}


def notes(tag, title, text, callouts):
    return {"kind": "notes", "tag": tag, "title": title, "text": text, "callouts": callouts}


def replay(family: str) -> tuple[str, str, str]:
    """The labelled replay of one lab bundle, as the lab README documents it (one family at a time)."""
    return (f"{family}-replay.ps1", "ps",
            "# rewrites device-evaluation.json in the bundle: copy the bundle first\n"
            + LAB + DATA
            + f"& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/{family}\" `\n"
              f"  --toolchain $lane --test \"$data/{family}-test.npz\"")


def lab_evidence(family: str) -> list[tuple[str, str]]:
    """The four records behind a lab-bundle page."""
    return [("Committed evaluation", f"{BUNDLE}/{family}/device-evaluation.json"),
            ("Re-run 2026-12-20", f"{BUNDLE}/{family}/{RERUN}"),
            ("Model manifest", f"{BUNDLE}/{family}/model.json"),
            ("device.py", f"{GH}/blob/main/labs/shave_models/device.py"),
            ("Lab README", f"{GH}/blob/main/labs/shave_models/README.md")]


CASES: list[dict] = [
    {
        "slug": "audio-encoder", "title": "Whisper audio encoder", "role": "NCS1 + NCS2",
        "brand": "whisper-tiny · 7.9M params", "glyph": "sine", "featured": True,
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "A 7.9M-parameter transformer encoder cut to 15-second windows, at <b>43× real-time</b> on the "
                "NCS2 — the verified building block for dictation and audio-search lanes.",
        "h1": "Whisper audio encoder — a transformer at 43× real-time on a $20 stick",
        "lead": "The whisper-tiny encoder cut to 15-second windows (7.9M params, 15.8 MB FP16 IR) runs "
                "natively on both stick generations — the verified building block for dictation, audio "
                "search and always-on audio lanes. The recipe below was re-exported from the Hugging Face "
                "weights and re-verified on both sticks on 2026-12-20.",
        "keywords": "whisper audio encoder stt asr mel transformer realtime speech features",
        "rows": [
            table("Measured", "Real silicon, real numbers",
                  "Parity is the cosine similarity of the device output against the same IR run on the "
                  "CPU; throughput is warm steady-state per 15-second window.",
                  ["Stick", "Parity (cosine vs same-IR CPU)", "Throughput"], [
                      ["NCS2 · Myriad X", num("0.999907"),
                       f"{num('348 ms')} p50 per 15 s window — RTF 0.023 ({num('43× real-time')}), p95 352 ms over 40 warm runs"],
                      ["NCS1 · Myriad 2", num("0.999978"),
                       f"{num('6.8 s')} per 15 s window — RTF 0.45, about 2.2× faster than real-time"],
                      ["Re-run 2026-12-20, both sticks", "same cosines", "NCS2 347 ms · NCS1 6.81 s — from a fresh export"],
                  ],
                  note="<b>Why it's fast on the NCS2:</b> the NCE absorbs the convolutions and the graph "
                       "runs transport-bound — the SHAVEs stay cool and no thermal duty cycle engages."),
            code("Reproduce", "Export, lower, verify",
                 "Four steps from Hugging Face weights to a verified device run. The window cut is required "
                 "(the encoder refuses a shorter mel until its length check and positional table are sliced) "
                 "and so is the LayerNormalization lowering: the 2022.3 frontend segfaults on the torch-2.15 "
                 "LN export and the 2020.3 Model Optimizer tops out at opset 11.",
                 [("1-export.ps1", "ps",
                   "# host venv with torch + transformers; cuts the window to 15 s\n"
                   "python tools\\export_whisper_15s.py out\\whisper-15s.onnx"),
                  ("2-lower.ps1", "ps",
                   "# LayerNormalization to primitives at opset 11 (attribute axes, the 2020.3 ceiling)\n"
                   "python tools\\lower_layernorm.py out\\whisper-15s.onnx out\\whisper-15s-lowered.onnx `\n"
                   "  --opset 11 --axes_attr"),
                  ("3-verify-ncs2.ps1", "ps",
                   "# memory gate + compile ladder + cosine vs same-IR CPU\n"
                   f"{NCS2} tools\\ncs2\\verify_2026.py out\\whisper-15s-lowered.onnx "
                   "--name whisper-15s-reexport-check --compare cosine"),
                  ("4-verify-ncs1.ps1", "ps",
                   f"{NCS1} tools\\ncs1\\verify_2026_ncs1.py out\\whisper-15s-lowered.onnx "
                   "--name whisper-15s-reexport-check --compare cosine")],
                 bullets=["15-second windows — the verified shape",
                          "The export is weight-identical to the published artifact: all 67 weight tensors match by value",
                          "OpenVINO 2022.3.1 LTS on the NCS2, 2020.3.2 on the NCS1; each verifier writes a verdict JSON"]),
            notes("Limits", "Read before you ship",
                  "Two constraints come with the artifact: the window size and the scope.",
                  [("Window rule",
                    "Use the <b>15-second window</b>. The 30 s window drifts to cosine 0.9975 on the NCS2 "
                    "(FP16 accumulation span) and wedges the NCS1 infer queue. Longer audio = chain 15 s windows."),
                   ("Limitations",
                    "Encoder only — the decoder stays on the host (the asr-suite CTC student is the on-stick "
                    "dictation lane). The numeric gate is cosine ≥ 0.999 on the hidden state; end-to-end "
                    "transcription WER is a training lane, not a property of this artifact."),
                   ("Where the scripts write", CAMPAIGN_PATHS)]),
        ],
        "evidence": [CAMPAIGN,
                     ("NCS2 verdict", f"{V2}/whisper-tiny-encoder-15s.ncs2.json"),
                     ("Steady-state timing", f"{V2}/whisper-15s-steady-state.ncs2.json"),
                     ("NCS1 verdict", f"{V1}/whisper-tiny-encoder-15s.ncs1.json"),
                     ("Re-run, NCS2", f"{V2}/whisper-15s-reexport-check.ncs2.json"),
                     ("Re-run, NCS1", f"{V1}/whisper-15s-reexport-check.ncs1.json"),
                     ("NCS2 verifier", f"{GH}/blob/main/tools/ncs2/verify_2026.py"),
                     ("NCS1 verifier", f"{GH}/blob/main/tools/ncs1/verify_2026_ncs1.py"),
                     ("Export script", f"{GH}/blob/main/tools/export_whisper_15s.py")],
    },
    {
        "slug": "vision-gate", "title": "Always-on vision gate", "role": "NCS1 + NCS2",
        "brand": "MobileNetV2 · vision-gate v1", "glyph": "eye",
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "Classify video frames on the stick at about a watt; the CPU only wakes for frames "
                "the gate flags. Gate + cascade + 48%-throughput pipelining.",
        "h1": "Always-on vision gate — classify frames at ~1 W",
        "lead": "A MobileNet-class gate runs continuously on the stick; your CPU only wakes for frames the "
                "gate flags. The gate costs ~76 ms/frame at ~1 W while the host brain costs ~1.59 s/frame on "
                "a 30 W CPU — and the gate never touches your CPU.",
        "keywords": "vision gate image classification mobilenet footage triage video cascade always-on",
        "rows": [
            code("Run it", "Classify a frame, triage a video",
                 "The gate runs on the stick; your CPU only wakes for frames the gate flags. On a hit, the "
                 "host runs the heavy describe model.",
                 [("single-frame.ps1", "ps",
                   "# the NCS1 bench lane\n"
                   "uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad\n"
                   "# the reusable gate object, in the NCS2 venv\n"
                   f"{NCS2} -m apps.gate.runner photo.jpg --model models/ncs2/mobilenetv2-12.onnx `\n"
                   "  --device myriad --watch \"golden retriever\" --threshold 0.3"),
                  ("footage-triage.ps1", "ps",
                   "# 2 fps sampling, 2 in-flight requests (the measured +48% pipelining sweet spot)\n"
                   f"{NCS1} -m apps.footage.triage clip.mp4 --device myriad "
                   "--model models/ncs1/mobilenetv2-7.onnx --fps 2 --threshold 0.1 --pipeline 2"),
                  ("cascade.ps1", "ps",
                   "# gate on the stick, describe on the host\n"
                   f"{NCS2} -m apps.cascade.run data/samples/gate_input.jpg --device myriad `\n"
                   "  --watch \"golden retriever\" --threshold 0.3")],
                 bullets=["With no <code>--watch</code> the gate fires on top-1 confidence ≥ threshold",
                          "Emits a <code>myriadforge.event/1</code> JSON when the gate fires, above threshold",
                          "Triage writes a timestamp / label / confidence index under <code>results/</code>"]),
            table("Measured", "Cascade economics",
                  "Measured on cartoon content the original ImageNet gate fired 59–60/60 — which is why the "
                  "suite ships the task-specific vision-gate v1. Train the decision, not a general "
                  "perception front-end.",
                  ["Metric", "Value", "Conditions"], [
                      ["Gate vs host brain", num("~26×"), "per-frame ratio — gate ~76 ms at ~1 W, host ~1.59 s on a 30 W CPU"],
                      ["Sustained triage", num("21.1 frames/s"), "30-minute soak — 38,100 inferences, zero failures"],
                      ["Async-2 pipelining", num("15.7 → 23.2 inf/s"), "single-request throughput, +48%"],
                      ["vision-gate v1", num("8.1 ms"), "100% diagnostic / 99.9% sealed generalization"],
                  ]),
            notes("Limits", "Read before you ship",
                  "What the gate is not, and when it warms up.",
                  [("Thermal note",
                    "Sustained full-SHAVE load engages a firmware duty cycle at ~10 minutes (−24% throughput, "
                    "reversible on idle). At gate-class duty cycles (MobileNetV2's mixed structure) it does not "
                    "engage in 15 minutes. See <a href=\"../thermal-reliability/\">thermal &amp; reliability</a>."),
                   ("Limitations",
                    "Windows-native (the WinUSB driver story); static shapes — swap models, don't resize "
                    "inputs; the ImageNet-generalist gate mis-fires confidently on cartoon and animation "
                    "content — use the task-specific vision-gate for footage triage.")]),
        ],
        "evidence": [("apps/gate", f"{GH}/tree/main/apps/gate"), ("SUITES.md", f"{GH}/blob/main/labs/SUITES.md"),
                     ("Shave notes", f"{GH}/blob/main/docs/shave/README.md")],
    },
    {
        "slug": "object-detection", "title": "Object detection (YOLOX)", "role": "NCS2",
        "brand": "yolox-tiny · 5M params", "glyph": "target", "featured": True,
        "status": "verified", "sticks": "NCS2",
        "card": "The full YOLOX-Tiny detector at <b>96 ms per 416×416 frame</b> on the NCS2 — 2.8× the "
                "bare-metal bonnet number. Boxes decode on the host in a millisecond.",
        "h1": "Object detection — YOLOX-Tiny at 96 ms per frame on the NCS2",
        "lead": "The full YOLOX-Tiny detector (5M params, 20.3 MB FP16) runs on the Myriad X with cosine "
                "0.9998 against the same-IR CPU reference. The stick returns anchors; boxes and scores "
                "decode on the host as deterministic post-processing.",
        "keywords": "object detection yolox tiny boxes nms coco vision frames",
        "rows": [
            code("Run it", "Detect, decode, soak",
                 "The device returns a [1, 3549, 85] anchor tensor for a 416×416 frame — 4 box coordinates, "
                 "objectness and 80 COCO class scores per anchor. Sigmoid, the box conversion and NMS are "
                 "host-side and anchor-count agnostic.",
                 [("selftest.ps1", "ps",
                   "# decode a synthetic [1, N, 85] array; NMS must keep the planted boxes\n"
                   "# (no stick needed)\n"
                   f"{NCS2} tools\\vision\\yolox_decode.py --selftest"),
                  ("detect.ps1", "ps",
                   "# compile the IR on the NCS2, infer once, decode to vision/yolox-detect.json\n"
                   f"{NCS2} tools\\vision\\yolox_decode.py --device"),
                  ("soak.ps1", "ps",
                   "# 12 minutes at detection duty — the thermal test for this workload\n"
                   f"{NCS2} tools\\ncs2\\yolox_soak.py")],
                 bullets=["The decode costs 1.06 ms on the host",
                          "Score threshold 0.25, IoU 0.45, top 100 by default",
                          "Run under the serial-stick protocol — one process owns a stick"]),
            table("Measured", "Verifier run and steady state",
                  "96 ms is the verifier's single-shot device time; the soak shows where it settles.",
                  ["Metric", "Value", "Conditions"], [
                      ["Verifier run", num("96.24 ms"), "device infer, 8 SHAVE / 8 CMX, compile 1.9 s — cosine 0.999827"],
                      ["Steady state", num("74.6–74.8 ms"), "p50 across a 12-minute soak — 9,581 inferences, p95 75.5–77.4 ms, no split"],
                      ["Thermal drift", num("0%"), "798 → 798 inf/min; clean recovery after idle"],
                      ["Footprint", num("20.3 MB"), "FP16 — inside both generations' single-graph envelope"],
                  ],
                  note="<b>Reference point:</b> 96 ms is 2.8× faster than the bare-metal bonnet number for "
                       "the same model family."),
            notes("Status", "What is open",
                  "The detector is verified on the NCS2. Two things are not closed.",
                  [("Export note",
                    "Export through <b>torch.hub at opset 11</b>. The OpenVINO export carries opset-14 "
                    "MaxPool declarations the pinned 2022.3.1 frontend cannot read; the tools fall back to "
                    "the campaign-verified IR and record the fallback in their JSON."),
                   ("NCS1 status",
                    "<b>FAILED-OPEN.</b> The 2020.3.2 model-optimizer conversion fails extracting a "
                    "<code>dilations</code> attribute on a dark5 node. The weights fit (10.1 MB estimated); "
                    "requeued with an opset 9–10 export or a SiLU decomposition."),
                   ("Where the tools look",
                    "<code>yolox_decode.py</code> and <code>yolox_soak.py</code> default to the campaign's IR "
                    "under <code>D:/models/verify-2026</code> — pass <code>--model</code> to the decoder, or "
                    "edit the paths at the top of each script."),
                   ("Limitations",
                    "Static 416×416 input — resize on the host. Anchor-only output: every frame costs a host "
                    "decode. The verified run uses a seeded input; accuracy on real footage is a dataset-lane "
                    "question.")]),
        ],
        "evidence": [CAMPAIGN, ("NCS2 verdict", f"{V2}/yolox-tiny.ncs2.json"),
                     ("Soak verdict", f"{V2}/yolox-thermal-soak.ncs2.json"),
                     ("NCS1 verdict (FAILED-OPEN)", f"{V1}/yolox-tiny.ncs1.json"),
                     ("Decode source", f"{GH}/blob/main/tools/vision/yolox_decode.py"),
                     ("Soak script", f"{GH}/blob/main/tools/ncs2/yolox_soak.py")],
    },
    {
        "slug": "podcast-vad", "title": "Speech gating (VAD)", "role": "NCS1",
        "brand": "BreakShot VAD · vad/1 bundle", "glyph": "bars",
        "status": "verified", "sticks": "NCS1",
        "card": "Speech gating on the stick — the always-on audio front-end, with its false-wake numbers "
                "published next to the CPU model that still beats it indoors.",
        "h1": "Speech gating — the always-on audio front-end on the NCS1",
        "lead": "A speech gate scores fixed windows on the NCS1. The committed bundle's device evaluation and "
                "the windowed-v7 stream study are both on the record — including the comparison a CPU model wins.",
        "keywords": "vad voice activity detection speech podcast audio gate wake windows",
        "rows": [
            code("Run it", "Evaluate the bundle on the NCS1",
                 "Scores every window of the frozen fixture set on the stick and sweeps the decision threshold. "
                 "The report lands in the run directory as <code>device-evaluation-myriad.json</code>.",
                 [("vad-eval.ps1", "ps",
                   LAB +
                   "& \"$lane/.venv/Scripts/python.exe\" \"$lab/eval_vad.py\" \"$lab/bundles/vad\" `\n"
                   "  --toolchain $lane --sweep")],
                 bullets=["The frozen fixtures live outside this repository — pass their directory with <code>--fixtures</code>",
                          "<code>device.py</code> with <code>--test</code> replays a labelled <code>.npz</code> instead",
                          "<code>apps.podcast.triage</code> is a host-only skeleton: it windows a WAV and gates on RMS energy, with no stick in the loop"]),
            table("Measured", "What the stick recorded",
                  "The first three rows are the committed bundle's own reports — re-run on 2026-12-20 with the "
                  "command above to 96.74% accuracy and 98.01% recall at threshold 0.9. The last two rows are "
                  "the suite record.",
                  ["Measurement", "Result", "Conditions"], [
                      ["Bundle device evaluation", f"{num('96.75%')} window accuracy · 98.23% speech recall · 0.0 false wakes/hour",
                       "13,640 windows at threshold 0.9; p95 9.95 ms per window"],
                      ["Same bundle, default threshold", "99.38% speech recall at 13.5 false wakes/hour",
                       "threshold 0.5 — recall is bought with false wakes"],
                      ["Paired-gap timing", "3.89 ms p95 against 2.45 ms for a zero-compute gap graph — ratio 1.59",
                       "600 windows, one session, both graphs resident (gate ≤ 2.0)"],
                      ["Windowed v7 on VoxConverse", num("1,138/1,236"),
                       "speech events, 71 false-wake candidates — 22 recordings, 4.6 h"],
                      ["Corrected 512 ms stream", f"1,130 events, {num('63')} false wakes", "6.79 ms p95 per block"],
                  ]),
            notes("Limits", "Read before you ship",
                  "The honest comparison, not the flattering one.",
                  [("Honest limits",
                    "Continuous CPU Silero still beats the native graph on indoor audio (474 vs 411 events / "
                    "51 vs 93 false wakes on DESED) — the native graph's win is <i>placement</i> (~1 W "
                    "always-on), not raw quality. Speaker-disjoint recall drops to 90.41%. The "
                    "adaptive-recurrence and Mini-4 architecture variants failed their gates (see the "
                    "failure catalog)."),
                   ("Limitations",
                    "The 3.89 ms historical p95 was measured on precomputed features — the honest end-to-end "
                    "number is 6.79 ms p95 per block on the 512 ms stream. The windowed-v7 stream model is "
                    "recorded in the suite notes but not committed as a runnable bundle. Windows-native.")]),
        ],
        "evidence": [("VAD suite record", f"{GH}/blob/main/labs/SUITES.md"),
                     ("Bundle and reports", f"{GH}/tree/main/labs/shave_models/bundles/vad"), FAILURES],
    },
    {
        "slug": "voice-to-tool", "title": "Voice-to-tool commands", "role": "NCS1",
        "brand": "voicetools v2 · 134k params", "glyph": "mic",
        "status": "verified", "sticks": "NCS1",
        "card": "A trained 134k-parameter student turns speech into typed tool calls — it beats its own "
                "host reference on exactness, false actions <b>and</b> latency, and still misses its own "
                "90% / 1% gates.",
        "h1": "Voice-to-tool — speech becomes typed tool calls on the stick",
        "lead": "A 134k-parameter trained student replaces a general ASR→LLM pipeline: spoken request in, "
                "schema-checked tool call out, with rejection. It beats its host reference on every axis and "
                "still fails most of its own acceptance gates — both facts are measured.",
        "keywords": "voice command tool call intent speech student voicetools asr replacement",
        "rows": [
            code("Run it", "Evaluate the bundle on the NCS1",
                 "The acceptance run scores every window of the frozen fixtures on the stick — host framing plus "
                 "device inference — and writes <code>device-evaluation-myriad-utterance.json</code> to the run directory.",
                 [("voicetools.ps1", "ps",
                   LAB +
                   "& \"$lane/.venv/Scripts/python.exe\" \"$lab/eval_voicetools.py\" \"$lab/bundles/voicetools\" `\n"
                   "  --toolchain $lane --rule utterance --run-dir results/voicetools")],
                 bullets=["<code>--rule window</code> reads each window on its own; <code>utterance</code> assembles ordered calls from the firing windows",
                          "The frozen fixtures live outside this repository — pass their directory with <code>--fixtures</code>",
                          "Device decisions matched the CPU control on 297/297 fixtures (research note)"]),
            table("Measured", "The stick against its own host reference",
                  "The reference is Cactus's Whistle ASR feeding Needle 3 over the same task split. The student "
                  "column is the command above, run on 2026-12-20.",
                  ["Metric", "Whistle→Needle 3 host reference", "voicetools v2 on the NCS1", "Conditions"], [
                      ["Exact ordered calls", "44.4%", num("77.6%"), "173 of 223 positives, utterance rule"],
                      ["False actions", "13.5%", num("5.4%"), "4 of 74 negatives"],
                      ["Latency p95", "430 ms", num("19.2 ms"), "per window end-to-end; p50 6.7 ms"],
                      ["Device/CPU agreement", "—", num("297/297"), "research note — the FP16 graph is decision-identical to its CPU control"],
                  ],
                  note="The host reference fails all three of its gates (exact ≥ 90%, false actions ≤ 1%, p95 ≤ 300 ms) — "
                       "and so does the student: better is not passing. Before utterance-level aggregation the research "
                       "note records 74.9% exact, 6.8% false actions and 27.8 ms p95 for v2's first hardware run; "
                       "the report committed "
                       "with it is the earlier architecture's — 22.4% exact, 8.1% false actions, 27.4 ms p95."),
            notes("Limits", "Read before you ship",
                  "Three gates are open, and the later iterations are not in this repository yet.",
                  [("Open gates",
                    "Of the bundle's four acceptance gates it passes one — latency (p95 ≤ 300 ms). Exact (≥ 90%), "
                    "false actions (≤ 1%) and a 300-negative evaluation set (it has 74) are all open; the lanes that "
                    "close them are utterance-level aggregation and abstention calibration."),
                   ("Later iterations",
                    "The suite record carries the work forward: v6 reached 11.40% false actions on a sealed negative set "
                    "(77.6% exact / 2.7% false on the diagnostic split, p95 20.2 ms); v7 and v8 were falsified by the "
                    "sealed gates. Those bundles are not committed here — the bundle in this repository is v2."),
                   ("Limitations",
                    "A fixed tool schema — 12 tools with ordered calls and typed slots. Windows-native.")]),
        ],
        "evidence": [("Suite record", f"{GH}/blob/main/labs/SUITES.md"),
                     ("voicetools spec", f"{GH}/blob/main/labs/shave_models/tools_spec.py"),
                     ("Host-reference comparison", f"{GH}/blob/main/docs/RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md")],
    },
    {
        "slug": "tts", "title": "On-stick speech synthesis", "role": "NCS1",
        "brand": "CueBall Voice v0.3 + v0.2", "glyph": "speaker",
        "status": "verified", "sticks": "NCS1",
        "card": "CueBall Voice: three learned graphs synthesize speech on the NCS1 at "
                "<b>28.6% word error and 10.5 s per utterance</b> — the earlier 3.4 MB release answers in 63 ms.",
        "h1": "CueBall Voice — speech synthesis with three learned graphs on the stick",
        "lead": "CueBall Voice v0.3 runs its duration, acoustic and vocoder graphs as three FP16 graphs on the NCS1. "
                "It is clearer than the earlier unit-selection release and far slower — every number below was "
                "measured on a physical stick.",
        "keywords": "tts speech synthesis cueball voice utterance vocoder",
        "rows": [
            code("Run it", "Synthesize with the v0.2 release",
                 "The earlier release is the fast one: a 960-byte native graph on the stick decodes 8-bit sample "
                 "codes into PCM while the host picks and stitches the learned units. From the unpacked package "
                 "directory, on a cold NCS1:",
                 [("cueball.ps1", "ps",
                   "# from the unpacked package directory; --toolchain is this repo's tools/ncs1\n"
                   "$toolchain = 'C:/path/to/myriadforge/tools/ncs1'\n"
                   "$python = Join-Path $toolchain '.venv/Scripts/python.exe'\n"
                   "& $python cueball_voice.py --bundle model --backend myriad --toolchain $toolchain `\n"
                   "  --espeak-dir 'C:/path/to/espeakng_loader' --out cueball.wav `\n"
                   "  --text 'The cooling fan needs a replacement.'")],
                 bullets=["The runtime ships with the model package, not with this repository: "
                          "<code>tablinum/CueBall-Voice-v0.2-NCS1</code> on Hugging Face",
                          "<code>--toolchain</code> is this repository's <code>tools/ncs1</code>: the runtime imports "
                          "its <code>ncs1_paths</code> module and loads the graph on <code>MYRIAD</code>",
                          "<code>--serve</code> keeps the model loaded and reads JSONL requests: 54–63 ms warm per request"]),
            table("Measured", "Two releases, one trade-off",
                  "Intelligibility against latency, each row a median scored by a frozen automatic transcription "
                  "model. The v0.3 rows share one matched ten-prompt set; v0.2 and Kokoro were scored on eight "
                  "held-out prompts.",
                  ["Build", "Where", "Model", "Synthesis", "Word error", "Prompts"], [
                      ["CueBall v0.2 · unit selection", "NCS1", keep("3.43 MB"), keep("63 ms"), keep("48.9%"), "held-out 8"],
                      ["CueBall v0.3 full", "NCS1", keep("37.9 MB"), num("10.517 s"), num("28.6%"), keep("matched 10")],
                      ["CueBall v0.3 student", "NCS1", keep("17.1 MB"), keep("3.343 s"), keep("29.9%"), keep("matched 10")],
                      ["CueBall v0.3 full · ONNX", keep("CPU"), keep("75.8 MB"), keep("2.886 s"), keep("22.1%"), keep("matched 10")],
                      ["CueBall v0.3 student · ONNX", keep("CPU"), keep("34.3 MB"), keep("0.790 s"), keep("26.0%"), keep("matched 10")],
                      ["Kokoro-82M INT8 · host reference", keep("CPU"), keep("120.6 MB"), keep("2,026 ms"), keep("4.3%"), "held-out 8"],
                  ],
                  note="Both v0.3 NCS1 builds are slower than real time on the recorded workload. The stick wins "
                       "placement — synthesis at about a watt — never latency."),
            notes("Limits", "Read before you ship",
                  "The honest ledger, experiments that missed their gates included.",
                  [("What did not pass",
                    "Every v0.2 experiment missed its preregistered gate: larger selection banks scored 64.4–109.6% "
                    "word error on the frozen development screen (v0.1: 43.8%); wider USB tiles gave byte-identical "
                    "audio but only a 10.3–17.9% speed-up against a 20% gate, so the 4096-sample tile stayed. v0.3 "
                    "missed its &lt;14.8% stretch goal — the plateau is about 22% on CPU — and its residual errors "
                    "are proper nouns and numbers."),
                   ("Limitations",
                    "One synthetic English voice at 16 kHz, and intelligibility far from a general TTS model. v0.3 "
                    "needs the host for phonemization, duration expansion and WAV output. A 1D transposed "
                    "convolution crashes the MA2450 runtime: the vocoder loads only after being rewritten as 2D "
                    "convolutions.")]),
        ],
        "evidence": [("CueBall page", "https://chadstthomas-svg.github.io/myriadforge/cueball/"),
                     ("Model packages", "https://huggingface.co/tablinum/CueBall-Voice"), FAILURES],
    },
    {
        "slug": "decisions", "title": "Typed decisions + durable streams", "role": "NCS1 + NCS2",
        "brand": "MagicEightBall · 480 bytes", "glyph": "branch",
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "MagicEightBall — a <b>480-byte compiled decision model</b> with a 131,072-token context — "
                "behind RailShot's restartable JSONL sessions.",
        "h1": "MagicEightBall + RailShot — decisions that survive restarts",
        "lead": "A 480-byte compiled Boolean decision model answers yes/no/category/action over a "
                "131,072-token context, and RailShot wraps it in durable, ordered JSONL sessions with "
                "retry, veto and restart recovery.",
        "keywords": "decision policy railshot jsonl sessions retry veto magic eight ball boolean",
        "rows": [
            code("Run it", "RailShot on CPU, then the native NCS1 release",
                 "Pipe JSONL appends into RailShot; each append returns the Boolean answer, category and "
                 "proposed action. Re-running the same journal replays committed results — continue the "
                 "document with seq 4.",
                 [("railshot.ps1", "ps",
                   "python -m pip install numpy onnxruntime sentencepiece\n\n"
                   '@"\n'
                   '{"stream_id":"case-42","seq":1,"append":"Duplicate charge. "}\n'
                   '{"stream_id":"case-42","seq":2,"append":"Review authorized."}\n'
                   '{"stream_id":"case-42","seq":3,"append":" Do not route."}\n'
                   '"@ | python -m apps.railshot --db results/railshot.sqlite3'),
                  ("native-ncs1.ps1", "ps",
                   "$b = 'labs\\shave_models\\boolean'\n"
                   f"& {NCS1} $b\\release.py $b\\bundles\\magiceightball-batch $b\\bundles\\magiceightball.m8b\n"
                   f"& {NCS1} $b\\runtime.py $b\\bundles\\magiceightball.m8b "
                   "--release-stick ncs1 --text 'package missing. review authorized.'")],
                 bullets=["The 2nd result proposes <code>review_billing</code>; the 3rd clears it",
                          "Use a separate journal per backend",
                          "The adapter checks for a cold <code>03E7:2150</code> device before loading the compact archive"]),
            table("Measured", "What the release holds",
                  "Decision throughput, context and recovery — all measured on the release artifact.",
                  ["Metric", "Value"], [
                      ["Compact compiled graph", f"{num('480 bytes')} — smallest known compiled decision model on any accelerator"],
                      ["128 decisions, one USB request", num("6.43 ms"), ],
                      ["Context limit", "131,072 tokens, mixed inputs + final veto passed on device"],
                      ["Restart / retry / late-veto recovery", f"{num('48/48')} industry checks"],
                  ]),
            notes("Limits", "Read before you ship",
                  "The stick's value is placement, not raw speed.",
                  [("Limitations",
                    "The host is faster on short batches: a compiled C lookup finishes the same matched batch "
                    "in 3.29 ms, and a 192-byte portable ONNX model runs the 128 short decisions in 2.55 ms "
                    "under ONNX Runtime, against the stick's 6.43 ms packed request — the stick's value is "
                    "power and placement. Host prep dominates fresh 131,072-token requests (41.82 ms median): "
                    "keep resident graphs, feed appends. Gather width must stay ≤ 16,384 (shard wider indexes).")]),
        ],
        "evidence": [("RailShot README", f"{GH}/blob/main/apps/railshot/README.md"),
                     ("MagicEightBall release", f"{GH}/blob/main/labs/shave_models/boolean/RELEASE-NCS1.md")],
    },
    {
        "slug": "hybrid-decode", "title": "Hybrid LLM decode", "role": "NCS2",
        "brand": "SmolLM2-135M · 30 layers", "glyph": "layers", "featured": True,
        "status": "experimental", "sticks": "NCS2",
        "card": "A 30-layer Llama decoder split across two resident device graphs + CPU layers — the "
                "resident-memory wall, measured and worked around. Topology proven; numerics still open.",
        "h1": "Hybrid LLM decode — 30 layers across two resident graphs + CPU",
        "lead": "The NCS2's graph-allocation budget is ≈224 MiB <b>total across all resident graphs</b> "
                "(measured by layer bisection: 16 layers OK, 24 OOM). A 30-layer decoder therefore runs as "
                "two resident device graphs plus CPU layers — the stick carries what fits, the CPU carries "
                "the overflow, and the host shuttles the hidden state between segments.",
        "keywords": "llm decoder llama smollm hybrid kv cache resident memory shim generate",
        "rows": [
            code("Run it", "Prepare the checkpoint, run the shim",
                 "Teacher-forced per-step parity is the metric — a free-running argmax comparison cascades "
                 "one early flip into eight wrong steps and measures nothing about per-step agreement.",
                 [("prepare.ps1", "ps",
                   "# prepare the checkpoint from HF weights (Llama-family, split RoPE)\n"
                   f"{NCS2} tools\\ncs2\\decoder_checkpoint.py <hf-dir> D:\\models\\verify-2026\\SmolLM2-135M.ckpt "
                   "--revision <sha>"),
                  ("hybrid.ps1", "ps",
                   "# 22 resident layers in two graphs + 8 numpy CPU layers\n"
                   f"{NCS2} tools\\ncs2\\shim_two_graph.py D:\\models\\verify-2026\\SmolLM2-135M.ckpt "
                   "--contexts 24 --steps 8 --hybrid --cpu-layers 8")],
                 bullets=["Two 11-layer device graphs stay resident; the CPU segment runs the same op math in numpy",
                          "The seam delta between segments localizes any divergence"]),
            table("Measured", "Where it stands",
                  "The architecture works. The numbers that are still short are the parity numbers.",
                  ["Metric", "Value", "Conditions"], [
                      ["Resident topology", num("22 + 8"), "two 11-layer graphs resident (within budget) + 8 CPU layers shuttled"],
                      ["Compile", num("80.3 s"), "both graphs, no OOM — the single-graph 40+ min compile hang does not apply"],
                      ["Throughput", num("1.54 s/token"), "hybrid, recompute-each-step (no KV cache)"],
                      ["Teacher-forced parity", num("7/192 (3.65%)"), "per-step agreement vs CPU; first step 2/24"],
                      ["Layer bisection", "≤16 layers parity cos ≥ 0.988", "24+ layers fail at allocation (NC_OUT_OF_MEMORY)"],
                  ],
                  note="<b>Verdict: FAILED-OPEN (numeric), topology validated.</b> The remaining gap is "
                       "numerics research, not the shim: FP16 rounding noise compounds with depth against "
                       "SmolLM2's tight logit margins."),
            notes("Research", "The rule and the dead ends",
                  "What the bisection established, and what has already been falsified.",
                  [("The resident-budget rule",
                    "≈224 MiB FP16 weights is the total across <b>all</b> resident graphs on one ma2480 — not "
                    "per graph. A 30-layer 135M decoder (~269 MB FP16) exceeds it even split across two "
                    "graphs; the hybrid mode puts the overflow layers on the CPU and shuttles activations. "
                    "Sharded re-entry across compile/evict cycles is the documented next lane."),
                   ("What was falsified",
                    "Two magnitude hypotheses are dead: a global residual rescale (<code>/128</code>) and "
                    "per-channel scaling — the probe found zero outlier channels (median |x| 7.17). The "
                    "parity wall is depth-compounding FP16 noise. Remaining fix class: FP32 checkpoint "
                    "points inside the device graphs — more, smaller graphs with FP32 hidden handoffs."),
                   ("Limitations",
                    "Recompute-each-step (no KV cache yet); Windows-native; FP16 only; end-to-end text "
                    "quality is a training-lane question, not a property of this artifact.")]),
        ],
        "evidence": [("Shim source", f"{GH}/blob/main/tools/ncs2/shim_two_graph.py"), CAMPAIGN],
    },
    {
        "slug": "vector-search", "title": "kNN vector search", "role": "NCS1",
        "brand": "kNN-as-MatMul · FP16 table", "glyph": "dots",
        "status": "verified", "sticks": "NCS1",
        "card": "kNN-as-MatMul with a resident FP16 table — 10k×256 queries at <b>~285 qps</b> on the NCS1, "
                "with the measured ceilings that decide how large a table can get.",
        "h1": "kNN-as-MatMul — a resident vector table on the stick",
        "lead": "A 10,000×256 FP16 table lives in the graph; queries stream in at batch 32 and the stick "
                "returns scores. The host merges shard scores and owns IDs.",
        "keywords": "knn vector search embedding similarity matmul ann retrieval shard",
        "rows": [
            code("Run it", "Query a table, size the next one",
                 "The table is baked into the graph at convert time; queries are the only thing that crosses USB.",
                 [("query.ps1", "ps",
                   "# 10k x 256 FP16 table resident in the graph - the measured NCS1 lane, in its venv\n"
                   f"{NCS1} -m apps.knn_engine.engine --n 10000 --device myriad\n"
                   "# the engine's documented default: a 100k x 256 table, in the NCS2 venv\n"
                   f"{NCS2} -m apps.knn_engine.engine --n 100000 --dim 256 --batch 32 --queries 100 --device myriad"),
                  ("capacity.ps1", "ps",
                   "# arithmetic only, against the roadmap's original ~1 GB envelope - not the measured ceilings\n"
                   f"{NCS1} -m apps.knn_engine.capacity --n 50000 --dim 256")],
                 bullets=["On the NCS1 keep tables to roughly 10k–20k rows; wider score tensors hang at first inference",
                          "The 100k table is a Myriad X target — do not point it at an NCS1",
                          "The host merges shard scores and owns the IDs"]),
            table("Measured", "Numbers and cliffs",
                  "Two of these are hard failures, not slowdowns — they are listed as measured.",
                  ["Metric", "Value"], [
                      ["10k×256 FP16 table, batch 32", num("~285 queries/s")],
                      ["Wide-output ceiling", "Gemm outputs ≤ 20k OK, 40k hangs"],
                      ["Gather width cliff", "≤ 16,384 elements — beyond it the device returns <b>silent zeros</b>"],
                      ["Weight-fit boundary", "(5.1, 25.6) MB per graph — above it the stick drops off USB"],
                  ]),
            notes("Limits", "Read before you ship",
                  "Rules learned the hard way, each with a replug in its history.",
                  [("Hard rules learned the hard way",
                    "Shard any index wider than 16,384 elements (the failure is silent zeros, not an error); "
                    "keep outputs ≤ 20k wide; keep total resident weights under ~25.6 MB per graph on the "
                    "NCS1 — at 25.6 MB the device drops off USB and needs a replug."),
                   ("Calculator caveat",
                    "<code>apps/knn_engine/capacity.py</code> still sizes against the roadmap's original ~1 GB "
                    "envelope — it calls a 50,000×256 table (24.4 MB) a fit. The measured ceilings are lower: "
                    "about 25.6 MB of weights per graph on the NCS1, a first-inference hang past roughly 20k "
                    "scores, and about 224 MiB across all resident graphs on the NCS2. Trust the table above "
                    "over its <code>fits: true</code>."),
                   ("Limitations",
                    "Windows-native; the table is baked at convert time — version the index with the model "
                    "that embeds into it.")]),
        ],
        "evidence": [("apps/knn_engine", f"{GH}/tree/main/apps/knn_engine"),
                     ("NCS1 roadmap", f"{GH}/blob/main/docs/NCS1_ROADMAP.md")],
    },
    {
        "slug": "thermal-reliability", "title": "Thermal & reliability testing", "role": "NCS1 + NCS2",
        "brand": "drift probe + soak", "glyph": "thermo",
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "The drift-probe + soak methodology: find the firmware's thermal duty cycle before your "
                "deployment does. Four conditions mapped, no sensor required.",
        "h1": "Thermal & reliability — find the limits before your deployment does",
        "lead": "The drift-probe + soak methodology measures what the firmware does under sustained load "
                "(neither generation exposes a temperature sensor) and proves stability before you claim it.",
        "keywords": "thermal drift soak throttle duty cycle reliability multi stick stability p95",
        "rows": [
            code("Run it", "Probe, chart, pool",
                 "Each condition runs cold p50 → soak → per-minute p50/p95 → zero-compute gap checkpoints → "
                 "5 min idle → recovery. The chart generator renders the thermal study page.",
                 [("drift-probe.ps1", "ps",
                   "# NCS1 max-dense 20 min, NCS1 MobileNet 15 min, NCS2 max-dense 20 min\n"
                   f"{NCS1} tools\\ncs1\\thermal_drift_probe.py"),
                  ("charts.ps1", "ps",
                   "# render docs/thermal-drift.html from the measurement JSON\n"
                   f"{NCS1} tools\\ncs1\\thermal_charts.py"),
                  ("multi-stick.ps1", "ps",
                   "# five conditions across both attached generations\n"
                   f"{NCS1} tools\\ncs1\\multi_stick_probe.py")],
                 bullets=["No watt-meter in the loop — drift is the measured proxy",
                          "Detect throttling as a p95/p50 split, never as a median shift",
                          "Soak before every claim"]),
            table("Measured", "What it found",
                  "Four conditions, four different answers — that is the map.",
                  ["Condition", "Result"], [
                      ["NCS1 + max-dense (36.7 GFLOPS)",
                       "<b>thermal duty cycle at ~min 10</b> — p50 flat 9.98 ms, p95 doubles to 21.4 ms "
                       "(bimodal, ~50% slowed), throughput −24%; gap floor flat (clock-side); 5-min idle "
                       "restores cold exactly"],
                      ["NCS1 + MobileNetV2 (14.4 GFLOPS)", "no throttle in 15 min (below threshold)"],
                      ["NCS2 + same dense graph", "no throttle — the NCE owns the math; transport-bound at ≈1.7 TFLOPS effective"],
                      ["NCS2 + YOLOX detection duty", "no throttle in 12 min — p50 74.6–74.8 ms, p95 never splits, 0% drift"],
                      ["Bonnet cross-check (65% duty, no heatsink)", "clean at 20 min — the threshold sits between 65%-duty sustained and full-dense sustained"],
                  ],
                  note="Soaks behind the claims: 38,100 inferences @ 21.14 inf/s zero-failure; "
                       "107,104-request decision soak zero-mismatch."),
            notes("Limits", "Read before you ship",
                  "A baseline, not a characterization — and a pool rule.",
                  [("Multi-stick",
                    "Five conditions across both attached generations. The rule that fell out: <b>naive "
                    "round-robin MULTI is worse than the fast stick alone</b> (46.2 vs 66.5 inf/s); "
                    "fast-device-first at depth 4 = <span class='num'>74.2 inf/s (+12%)</span>; depth 8 "
                    "recovers regardless of order. Resolve devices by chip suffix — the MYRIAD.N index "
                    "flips across rescans."),
                   ("What the probe expects",
                    "<code>thermal_drift_probe.py</code> loads its dense-gate variants from "
                    "<code>D:/models/ncs-shave-research/dense-gate-variants</code> and writes "
                    "<code>results/thermal_drift_probe.json</code> under the repository root — edit the "
                    "constants at the top before running it elsewhere."),
                   ("Limitations",
                    "Single run at room temperature is a baseline, not a characterization; no watt-meter — "
                    "energy claims stay “unknown”; drift is the measured proxy.")]),
        ],
        "evidence": [("thermal-drift.html", "https://chadstthomas-svg.github.io/myriadforge/thermal-drift.html"),
                     ("Measurement JSON", f"{GH}/blob/main/tools/ncs1/measurements/thermal-drift.json")],
    },
    {
        "slug": "mcp-integration", "title": "MCP / agent integration", "role": "NCS1 + NCS2",
        "brand": "MCP server + stick service", "glyph": "plug",
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "Expose decision, intent, voice and embedding models to desktop agents (Unsloth Studio, "
                "any MCP client) over loopback HTTP — or through one stick-service daemon.",
        "h1": "MCP integration — the sticks as agent tools",
        "lead": "An MCP server exposes evaluated stick workloads (typed decisions, intent, voice commands, "
                "embeddings, device discovery) to any MCP client — verified end-to-end in Unsloth Studio "
                "with a local Qwen3 invoking all five tools.",
        "keywords": "mcp agent tools server unsloth studio http streamable embeddings intent",
        "rows": [
            code("Setup", "Expose the sticks to any MCP client",
                 "Run both lane setups and bind the driver first (see the guide's setup section).",
                 [("1-prereqs.ps1", "ps",
                   f"{NCS1} -m pip install sentencepiece==0.1.99\nuv sync --extra unsloth"),
                  ("2-embedding.ps1", "ps",
                   "# optional embedding tool (EmbeddingGemma-2 output projection)\n"
                   "uv run --no-sync hf download google/embeddinggemma-2 config.json tokenizer_config.json "
                   "tokenizer.json tokenizer.model model.safetensors "
                   "--revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir models/embeddinggemma2\n"
                   "$env:MYRIAD_EMBEDDINGGEMMA_CHECKPOINT = (Resolve-Path models/embeddinggemma2).Path"),
                  ("3-serve.ps1", "ps",
                   "uv run --no-sync myriadforge-unsloth-mcp --transport streamable-http --host 127.0.0.1 --port 8765")],
                 bullets=["Point your MCP client at <code>http://127.0.0.1:8765/mcp</code> — loopback only, no auth",
                          "Or use stdio for other hosts"]),
            table("Tools", "The five tools",
                  "Each result names its placement.",
                  ["Tool", "Stick", "What it returns"], [
                      ["myriad_devices", "both", "enumerated devices + placement policy"],
                      ["myriad_policy_decision", "NCS1", "MagicEightBall typed decision"],
                      ["myriad_classify_intent", "NCS1", "intent class (measured held-out 80.1%)"],
                      ["myriad_classify_voice_command", "NCS1", "8-class isolated-word (not ASR)"],
                      ["myriad_embed_texts", "NCS2", "EmbeddingGemma-2 output projection, cosine ≥ 0.9999965"],
                  ]),
            code("Stick service", "One daemon, both lanes",
                 "<code>myriadforge-serve</code> is a stdlib HTTP daemon with one persistent worker per stick "
                 "lane (framed stdio, never a process per request). Requests to a busy stick queue — or "
                 "return 409 with the strict flag. <code>/whisper-encode</code> runs on the NCS2; "
                 "<code>/decide</code> runs the radix bundle in ONNX Runtime on the host, inside the NCS1-lane "
                 "worker, and says so. The response below is abridged to the decision's result fields.",
                 [("serve.ps1", "ps", "uv run myriadforge-serve --host 127.0.0.1 --port 8766 --strict-concurrency"),
                  ("decide.http", "text",
                   "POST http://127.0.0.1:8766/decide\nContent-Type: application/json\n\n"
                   "{\"text\": \"package missing. review authorized.\"}"),
                  ("response.json", "json",
                   "{\n  \"ok\": true,\n  \"placement\": \"cpu\",\n  \"lane\": \"ncs1\",\n"
                   "  \"engine\": \"onnxruntime\",\n"
                   "  \"decision\": { \"result\": { \"answers\": { \"may_route\": true },\n"
                   "    \"category\": \"delivery\", \"action\": \"review_delivery\" } }\n}")],
                 bullets=["Live: <code>/devices</code>, <code>/whisper-encode</code> (NCS2), <code>/decide</code> (host CPU in the NCS1 lane)",
                          "<code>/gate</code>, <code>/knn</code> and <code>/railshot</code> return 501 in this build",
                          "Every response names its placement — a CPU fallback is never credited as stick inference"]),
            notes("Limits", "Read before you ship",
                  "What runs where, and the runtime constraints.",
                  [("Placement honesty",
                    "Every result names its placement — <code>device=myriad</code> fails if the stick is "
                    "missing; a CPU fallback is never silently credited as stick inference. "
                    "<code>myriad_embed_texts</code> runs EmbeddingGemma-2's output projection on the NCS2 — "
                    "an offload path, not the full embedding backbone."),
                   ("Limitations",
                    "Legacy runtimes need their own Python versions (3.7 / 3.10) — the bridge spawns "
                    "isolated workers; MCP results return as JSON text content (SDK behavior); embedding "
                    "results overflow a 4,096-token chat context (fine at 8,192).")]),
        ],
        "evidence": [("UNSLOTH_MYRIAD_MCP.md", f"{GH}/blob/main/docs/UNSLOTH_MYRIAD_MCP.md"),
                     ("unsloth_mcp.py", f"{GH}/blob/main/src/myriadforge/unsloth_mcp.py"),
                     ("stick_service.py", f"{GH}/blob/main/src/myriadforge/stick_service.py")],
    },
    {
        "slug": "keyword-spotting", "title": "Keyword spotting", "role": "NCS1 + NCS2",
        "brand": "pollen wake-word · 0.1M params", "glyph": "pulse",
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "A real INT8 TFLite wake-word detector de-quantized to FP16 and verified on both sticks — "
                f"<b>{num('3.5 ms')} per inference on either stick</b> in the 2026-12-20 re-run.",
        "h1": "Keyword spotting — an INT8 wake-word model verified on both sticks",
        "lead": "The pollen-robotics wake-word detector (0.1M params, a real INT8 TFLite export) reaches the sticks "
                "through a two-tool recipe: one tf2onnx flag removes the INT8 Q/DQ scheme, then a boundary fix makes "
                "the input float32 with a static shape and drops the residual no-op Cast. The recipe was re-run from "
                "the de-quantized export and passed on both generations on 2026-12-20.",
        "keywords": "keyword spotting wake word kws pollen tflite int8 dequant quantized always-on",
        "rows": [
            code("Reproduce", "De-quantize, fix the boundary, verify",
                 "Step 1 is a flag; step 2 replaces what had been eight rounds of hand surgery. Applied to the "
                 "campaign's own de-quantized export, step 2 reproduces the recorded final file exactly — 38 nodes "
                 "and 14 initializers, identical by value.",
                 [("1-dequantize.ps1", "ps",
                   "# the source TFLite export is INT8; one flag removes the Q/DQ scheme\n"
                   "tf2onnx --tflite wake_word_detector.tflite --output pollen-deq.onnx --opset 13 --dequantize"),
                  ("2-boundary.ps1", "ps",
                   "# float32 input, static batch, no-op Cast removed - both frontends reject the raw boundary\n"
                   "python tools\\finalize_tflite_boundary.py pollen-deq.onnx pollen-final.onnx"),
                  ("3-verify-ncs2.ps1", "ps",
                   f"{NCS2} tools\\ncs2\\verify_2026.py pollen-final.onnx "
                   "--name pollen-reexport-check --compare cosine"),
                  ("4-verify-ncs1.ps1", "ps",
                   f"{NCS1} tools\\ncs1\\verify_2026_ncs1.py pollen-final.onnx "
                   "--name pollen-reexport-check --compare cosine")],
                 bullets=["One file passes on both generations — no per-stick variant",
                          "38 nodes, 11 op types, 100,711 weights; input <code>[1, 16, 96]</code> float32, output 2 classes",
                          "Pick a fresh <code>--name</code> for a fresh export: the verifiers cache IR by name and reuse it"]),
            table("Measured", "Both sticks pass",
                  "Parity is cosine against the same IR on the CPU. Latency is a single-shot first inference "
                  "after compile — the two NCS2 runs differ, so both are listed.",
                  ["Stick", "Parity", "Published verdict (2026-12-19)", "Re-run (2026-12-20)"], [
                      ["NCS2 · Myriad X", num("1.0"), f"{num('8.8 ms')} — convert {keep('1.2 s')}, compile {keep('1.5 s')}", f"{num('3.54 ms')}"],
                      ["NCS1 · Myriad 2", num("1.0"), f"{num('3.73 ms')} — convert {keep('5.4 s')}, compile {keep('1.8 s')}", f"{num('3.53 ms')}"],
                  ],
                  note="Footprint: 0.4 MB FP16 on the NCS2, a 0.2 MB IR on the NCS1."),
            notes("Why it matters", "The funnel template is proven",
                  "A small model with an outsized result for the campaign.",
                  [("Funnel template",
                    "This is the micro-sweep funnel's first full verification: source model → de-quant → "
                    "boundary fix → memory gate → compile ladder → cosine. The same sequence applies to the "
                    "next static-quantized candidate."),
                   ("Limitations",
                    "Static input shape; a single keyword detector, not open-vocabulary — pair it with the "
                    "<a href=\"../voice-to-tool/\">voice-to-tool</a> student for command slotting. Windows-native."),
                   ("Where the scripts write", CAMPAIGN_PATHS)]),
        ],
        "evidence": [CAMPAIGN,
                     ("NCS2 verdict", f"{V2}/pollen-wakeword.ncs2.json"),
                     ("NCS1 verdict", f"{V1}/pollen-wakeword.ncs1.json"),
                     ("Re-run, NCS2", f"{V2}/pollen-reexport-check.ncs2.json"),
                     ("Re-run, NCS1", f"{V1}/pollen-reexport-check.ncs1.json"),
                     ("Boundary fix", f"{GH}/blob/main/tools/finalize_tflite_boundary.py"),
                     ("NCS1 verifier", f"{GH}/blob/main/tools/ncs1/verify_2026_ncs1.py"),
                     ("NCS2 verifier", f"{GH}/blob/main/tools/ncs2/verify_2026.py")],
    },
    {
        "slug": "break-room", "title": "Rack Lab workflows", "role": "NCS1",
        "brand": "MagicEightBall · BankShot", "glyph": "layers",
        "status": "verified", "sticks": "NCS1",
        "card": "Rack Lab&rsquo;s five compact models — decisions, source retrieval, speech gating, speech "
                "synthesis and restartable streams — with eleven industry workflows and <b>the parts that ran "
                "on a physical NCS1</b>.",
        "h1": "The Break Room — Rack Lab&rsquo;s models and the work that reached the stick",
        "lead": "The Break Room is Rack Lab&rsquo;s model home inside this site: five compact models, eleven "
                "industry workflows across automotive, facilities and retail, and a live browser search. Most of "
                "it runs on the CPU or in the page. The commands below are the documented way in; the table "
                "lists what has a physical NCS1 record.",
        "keywords": "rack lab break room magiceightball bankshot railshot breakshot cueball industry workflow automotive recall",
        "rows": [
            code("Try it", "Service-intake preview, then your own events",
                 "From a clean checkout with Python 3.11 or newer. The demo opens a recall reference and approves it, "
                 "reopens the journal, retrieves the exact prior reply and applies a hold. Both commands were re-run "
                 "on 2026-12-20; every decision came back with <code>backend: cpu</code>.",
                 [("1-install.ps1", "ps", "python -m pip install \".[racklab,racklab-tuning]\""),
                  ("2-demo.ps1", "ps", "myriadforge racklab demo"),
                  ("3-run.ps1", "ps",
                   "# one JSON object per line from a trusted local caller\n"
                   "myriadforge racklab run --journal automotive.sqlite < events.jsonl"),
                  ("events.jsonl", "json",
                   "{\"stream_id\":\"case-a\",\"seq\":1,\"event\":\"append\",\"text\":\"2016 Ford F-150 door latch freezes. Find recall 17V652.\"}\n"
                   "{\"stream_id\":\"case-a\",\"seq\":2,\"event\":\"approve\"}\n"
                   "{\"stream_id\":\"case-a\",\"seq\":3,\"event\":\"hold\"}"),
                  ("reply.json", "json",
                   "# the second event's result, expanded; the reference URL is omitted\n"
                   "{\n  \"decision\": {\n    \"backend\": \"cpu\",\n    \"needle_tokens\": 21,\n"
                   "    \"pack_version\": \"automotive-service-preview.1\",\n"
                   "    \"proposal\": \"review_service_reference\",\n"
                   "    \"reason\": \"Reference and approval verified for staff review\",\n"
                   "    \"references\": [\n"
                   "      {\"id\": \"17V652\", \"kind\": \"recall_lookup\", \"title\": \"NHTSA campaign 17V652\"}\n    ],\n"
                   "    \"route\": \"recall_lookup\",\n    \"status\": \"proposed\",\n"
                   "    \"subject\": {\"make\": \"Ford\", \"model\": \"F-150\", \"year\": 2016}\n  },\n"
                   "  \"ok\": true,\n  \"schema\": \"racklab.result/1\",\n  \"seq\": 2,\n  \"stream_id\": \"case-a\"\n}")],
                 bullets=["Three events in, three results out: <code>needs_approval</code>, then <code>proposed</code>, then <code>held</code>",
                          "The proposal cites its source — an NHTSA campaign with a link",
                          "The <a href=\"../../break-room/index.html\">Break Room</a> has the model lineup, the live search and the workflow pages"]),
            table("On the stick", "What has a physical NCS1 record",
                  "Two Rack Lab workloads reached a physical NCS1; everything else in the Break Room runs on the "
                  "CPU or in the browser.",
                  ["Workload", "Where", "Recorded result"], [
                      ["Automotive policy head — <code>gather</code>, 32 slots, no learned parameters", "NCS1",
                       f"{num('32 of 32')} Boolean assignments; warm batch p50 {num('2.3986 ms')} over six samples. "
                       "Routing and evidence stayed on the host."],
                      ["BankShot Search, field notes — five editorial cases, scoped ranking", "NCS1",
                       "Four of five targets in the top ten: three at rank 1, one at rank 2, the fifth below it. "
                       "Median of seven timed requests per case: 11.5–15.3 ms."],
                      ["BankShot live search, industry workflows, CueBall samples", "browser or CPU",
                       "No stick needed — open them from the Break Room."]],
                  note="The smoke record is a development smoke of the Boolean head only; the field notes are "
                       "editorial examples, not a holdout."),
            code("Reproduce", "Compile the policy head, qualify it on the NCS1",
                 "The head is an exact Boolean policy compiled to a static graph. Step 1 was re-run on 2026-12-20 "
                 "(Python 3.13 with onnx and sentencepiece) and produced a byte-identical <code>model.onnx</code> "
                 "to the one named in the committed smoke record — SHA-256 <code>de21322e…</code>, 142 bytes. "
                 "Step 2 was not re-run: the qualifier wants the NCS1 to be the only stick on the USB bus and "
                 "stops when the NCS2 is attached as well (<code>Expected one cold NCS1 … Windows reported "
                 "['2485', '2150']</code>).",
                 [("1-compile.ps1", "ps",
                   "python labs/shave_models/boolean/build.py src/myriadforge/racklab/packs/policy.json out/auto-head `\n"
                   "  --variant gather --slots 32"),
                  ("2-qualify.ps1", "ps",
                   "# NCS1 Python 3.7 venv; --out must be a new file\n"
                   f"{NCS1} tools\\qualify_racklab_ncs1.py out\\auto-head `\n"
                   "  --toolchain tools\\ncs1 --out out\\auto-head\\physical.json")],
                 bullets=["The compiled policy is 142 bytes of ONNX — a rule, not a trained network",
                          "Retrieval, routing and journaling were outside the NCS1 smoke"]),
            notes("Around the Break Room", "Where each model leads",
                  "Five models, one page each — all inside this site.",
                  [("MagicEightBall · BankShot Search",
                    "Structured decisions and source retrieval. Try the <a href=\"../../bankshot/index.html\">live "
                    "browser search</a>, read the <a href=\"../../bankshot/field-notes/index.html\">physical NCS1 "
                    "field notes</a>, or start with the <a href=\"../decisions/\">typed-decisions use case</a>."),
                   ("BreakShot Listen · CueBall Voice",
                    "Voice activity detection and compact speech — the <a href=\"../podcast-vad/\">speech-gating</a> "
                    "and <a href=\"../tts/\">speech-synthesis</a> use cases."),
                   ("RailShot Stream · the workflows",
                    "Restartable text streams under the eleven "
                    "<a href=\"../../workflows/index.html\">industry workflows</a>; the stick results per workload "
                    "are on the <a href=\"../../hardware/benchmarks/index.html\">benchmark page</a>.")]),
        ],
        "evidence": [("Rack Lab automotive guide", f"{GH}/blob/main/docs/RACKLAB_AUTOMOTIVE.md"),
                     ("CPU demo record", f"{GH}/blob/main/docs/workflows/automotive-preview.json"),
                     ("NCS1 head smoke record", f"{GH}/blob/main/docs/workflows/automotive-ncs1-smoke.json"),
                     ("BankShot NCS1 field notes", f"{GH}/blob/main/docs/bankshot/field-notes/ncs1-results.json"),
                     ("Field-note cases", f"{GH}/blob/main/docs/bankshot/field-notes/cases.json"),
                     ("Head compiler", f"{GH}/blob/main/labs/shave_models/boolean/build.py"),
                     ("NCS1 qualifier", f"{GH}/blob/main/tools/qualify_racklab_ncs1.py"),
                     ("racklab CLI", f"{GH}/blob/main/src/myriadforge/racklab/commands.py")],
    },
    {
        "slug": "text-embeddings", "title": "Text embeddings", "role": "NCS2",
        "brand": "static embedder · 5,120 dims", "glyph": "dots",
        "status": "verified", "sticks": "NCS2",
        "card": "A whole text-embedding encoder in one FP16 graph on the NCS2 — the table, the pooling, the "
                f"keyword weights and the normalization — at <b>{num('10.6 ms')} median per query</b>, with "
                "cosine 0.9999995 against the CPU path.",
        "h1": "Text embeddings — a full static encoder in one NCS2 graph",
        "lead": "The NCS2 runs the complete learned encoder in one FP16 MYRIAD graph. The host tokenizes English "
                "text and counts tokens; the stick applies the embedding table, pools token contributions, applies "
                "the keyword weights and returns a normalized vector — cosine search stays on the host. The "
                "retrieval scores below come from the committed physical-device reports; the single-query command "
                "was re-run on 2026-12-20 with both backends.",
        "keywords": "text embeddings semantic search retrieval static embedder embeddinggemma vector ncs2 myriad x",
        "rows": [
            table("Measured", "Retrieval quality on the physical NCS2",
                  "nDCG@10 over 50 queries against 384 documents per sample. Latency is the median and p95 of 24 "
                  "warmed batch-one calls (12 documents, 12 queries) including tokenization, on an i7-12650H host.",
                  ["Encoder", "Dims", "SciFact", "HotpotQA", "Median / p95"], [
                      ["Table + keyword weights · NCS2", num("5,120"), num("0.864"), num("0.944"),
                       f"{num('10.61 ms')} / {keep('11.66 ms')}"],
                      ["Static table · NCS2", num("1,024"), num("0.808"), num("0.915"),
                       f"{num('9.85 ms')} / {keep('10.31 ms')}"],
                      ["Distilled table · NCS2", num("256"), num("0.725"), num("0.802"),
                       f"{num('4.22 ms')} / {keep('4.90 ms')}"],
                      ["EmbeddingGemma 2 · CPU teacher", num("768"), num("0.919"), num("0.967"),
                       f"{num('142.57 ms')} / {keep('198.27 ms')}"],
                      ["EmbeddingGemma 2 at 256 dims · CPU", num("256"), num("0.878"), num("0.954"), "—"]],
                  note="On the six Rack Lab queries in the reports the NCS2 model put the expected result first "
                       "on all six (nDCG@10 1.0); the base table on the CPU managed five (0.905)."),
            code("Run it", "One query in, one 5,120-dim vector out",
                 "The device step uses the NCS2 lane&rsquo;s Python 3.10 runtime. It needs <code>tokenizers</code>, "
                 "which that venv does not install by default — step 1 adds it beside the pinned inputs instead "
                 "of into the venv. The inputs (the embedding table, its tokenizer and the fitted keyword weights) "
                 "are listed in the research note. Steps 1–2 were re-run on 2026-12-20; step 3 is the measurement "
                 "as the research note documents it and was not repeated.",
                 [("1-setup.ps1", "ps",
                   "$scratch = 'C:/path/to/scratch'  # the pinned inputs listed in docs/NCS2_STATIC_EMBEDDER.md\n"
                   f"{NCS2} -m pip install --target \"$scratch/py\" tokenizers==0.22.2\n"
                   "$env:PYTHONPATH = \"$PWD/src;$scratch/py\""),
                  ("2-encode.ps1", "ps",
                   f"{NCS2} -m apps.static_embedder \"$scratch/tokenizer.json\" \"$scratch/base1024-fp16.npy\" `\n"
                   "  \"Find the service procedure for a brake rotor\" `\n"
                   "  --backend myriad --lexical-weights \"$scratch/scifact-lexical4096.npy\""),
                  ("output.json", "json",
                   "# the embedding array is shortened here\n"
                   "{\n  \"runtime\": {\n    \"device\": \"Intel Movidius Myriad X VPU\",\n"
                   "    \"runtime\": \"2022.3.1-9227-cf2c7da5689-releases/2022/3\",\n    \"shaves\": 16\n  },\n"
                   "  \"embedding\": [ ... ]\n}"),
                  ("3-measure.ps1", "ps",
                   "# the full retrieval measurement behind the table: SciFact, then HotpotQA\n"
                   f"{NCS2} -m tools.ncs2.measure_static_embedder $scratch --variant hybrid\n"
                   f"{NCS2} -m tools.ncs2.measure_static_embedder $scratch --dataset hotpot --variant hybrid")],
                 bullets=["Re-run 2026-12-20: a unit vector (norm 0.999975), identical across two runs",
                          "The same command with <code>--backend cpu</code> agreed to cosine 0.9999999",
                          "Across the two measurement samples the stick&rsquo;s worst cosine against its CPU "
                          "reference was 0.9999995"]),
            notes("Limits", "Read before you build an index on this",
                  "What the reports do and do not establish.",
                  [("Parity is unresolved",
                    "The stick trailed the 768-dim teacher by 0.055 nDCG on SciFact (95% bootstrap −0.1208 to "
                    "+0.0032) and by 0.023 on HotpotQA (−0.0540 to +0.0059). Both intervals cross zero. The stick "
                    "and the CPU path returned the same aggregate scores on both samples."),
                   ("What 5,120 dimensions cost",
                    "The vectors need 6.7× as many stored values per document as the full teacher. The weights "
                    "are 59.6 MiB of FP16 semantic weights — 31,254,528 parameters — plus a 16 KiB keyword table."),
                   ("A quirk the graph design avoids",
                    "The first graph gathered token vectors by ID and produced wrong vectors for native high "
                    "token IDs during the hardware probe. The deployed graph computes a token histogram and one "
                    "learned matrix multiply instead — the same sum of token vectors, without the Gather."),
                   ("Contract",
                    "An index and its query encoder must share the table, tokenizer and frequency weights. The "
                    "semantic input is capped at 128 WordPieces; the keyword input uses the first 128 matched "
                    "words.")]),
        ],
        "evidence": [("Research note", f"{GH}/blob/main/docs/NCS2_STATIC_EMBEDDER.md"),
                     ("SciFact · table + keywords", f"{EMBEDDER}/scifact-hybrid-physical-16.json"),
                     ("HotpotQA · table + keywords", f"{EMBEDDER}/hotpot-hybrid-physical-16.json"),
                     ("SciFact · static table", f"{EMBEDDER}/scifact-static1024-physical-16.json"),
                     ("HotpotQA · static table", f"{EMBEDDER}/hotpot-static1024-physical-16.json"),
                     ("SciFact · distilled", f"{EMBEDDER}/scifact-distilled-physical-16.json"),
                     ("HotpotQA · distilled", f"{EMBEDDER}/hotpot-distilled-physical-16.json"),
                     ("Single-query re-run", f"{EMBEDDER}/single-query-2026-12-20.json"),
                     ("Encoder CLI", f"{GH}/blob/main/apps/static_embedder/__main__.py"),
                     ("Measurement tool", f"{GH}/blob/main/tools/ncs2/measure_static_embedder.py")],
    },
    {
        "slug": "intent-routing", "title": "Intent routing", "role": "NCS1",
        "brand": "intent · 91 SLURP labels", "glyph": "branch",
        "status": "verified", "sticks": "NCS1",
        "card": "A hashed-text router trained on SLURP: one 4,096-wide feature vector in, one of 91 intents out — "
                f"<b>{num('80.1%')} on 2,967 held-out utterances</b> at {num('3.08 ms')} p95 on the NCS1.",
        "h1": "Intent routing — 91 intents from a 4,096-wide text vector",
        "lead": "The intent bundle routes a novel English utterance to one of 91 intents learned from the SLURP "
                "dataset. The host hashes the text into a 4,096-wide feature vector; the stick runs the whole "
                "classifier and returns a label. Its labelled test set was replayed on the NCS1 on 2026-12-20: "
                "2,376 of 2,967, the same count as the committed record.",
        "keywords": "intent classification routing slurp text nlu utterance command understanding",
        "rows": [
            code("Run it", "One utterance in, one intent out",
                 "The interpreter and the <code>tools/ncs1</code> toolchain can come from any checkout with a "
                 "working 2020.3.2 installation — the 2026-12-20 run used one. The device name carries its USB "
                 "port path, so yours will differ.",
                 [("1-route.ps1", "ps",
                   LAB + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/intent\" `\n"
                   "  --toolchain $lane --text \"what will the weather be tomorrow\""),
                  ("output.json", "json",
                   "{\n  \"model\": \"intent\",\n  \"device\": \"MYRIAD.1.2-ma2450\",\n  \"proposal\": \"weather_query\"\n}"),
                  ("2-second.ps1", "ps",
                   LAB + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/intent\" `\n"
                   "  --toolchain $lane --text \"turn on the kitchen lights\""),
                  ("output-2.json", "json",
                   "{\n  \"model\": \"intent\",\n  \"device\": \"MYRIAD.1.2-ma2450\",\n  \"proposal\": \"iot_hue_lighton\"\n}"),
                  replay("intent")],
                 bullets=["804,187 parameters; 91 labels seen in training",
                          "Agrees with the FP32 reference on every held-out utterance",
                          "A route in 2–3 ms once the network is loaded"]),
            table("Measured", "Held-out SLURP test split, 2,967 utterances",
                  "Official SLURP train/validation/test splits are kept after text deduplication. One held-out "
                  "example carries a label that never appears in training and counts as a miss.",
                  ["Run", "Correct", "p50", "p95", "Agrees with FP32 reference"], [
                      ["Committed record", f"{num('2,376')} / 2,967 (80.1%)", num("2.60 ms"), num("3.08 ms"),
                       f"{num('1.0')} · max logit error 0.0094"],
                      ["Re-run 2026-12-20", f"{num('2,376')} / 2,967", num("2.14 ms"), num("2.41 ms"), num("1.0")]]),
            notes("Limits", "Read before you ship",
                  "What the number covers, and what the runtime prints.",
                  [("A route, nothing more",
                    "The model produces a route only — no slot values, no arguments. Free dictation and typed "
                    "voice arguments remain open in the lab&rsquo;s own notes."),
                   ("Timing scope", SCOPE),
                   ("Runtime noise", NOISE)]),
        ],
        "evidence": lab_evidence("intent") + [("SLURP dataset", "https://github.com/pswietojanski/slurp")],
    },
    {
        "slug": "voice-commands", "title": "Voice commands", "role": "NCS1",
        "brand": "voice · 8 isolated words", "glyph": "mic",
        "status": "verified", "sticks": "NCS1",
        "card": "Eight isolated English commands on held-out speakers: <b>90.7% on 901 recordings</b> at "
                f"{num('3.89 ms')} p95 on the NCS1, from a one-second clip.",
        "h1": "Voice commands — eight isolated words at 90.7% on held-out speakers",
        "lead": "The voice bundle classifies a pre-segmented, one-second clip as one of eight words: down, go, "
                "left, no, right, stop, up, yes. It was trained on the eight-word Speech Commands excerpt with a "
                "seeded-by-speaker split, so the test speakers are unseen. Its labelled test set was replayed on "
                "the NCS1 on 2026-12-20: 817 of 901, the same count as the committed record.",
        "keywords": "voice command isolated word speech commands audio classification control",
        "rows": [
            code("Run it", "One clip in, one word out",
                 "The clip must be mono 16-bit PCM at 16 kHz, up to one second; the model always answers with one "
                 "of its eight words. Both clips below were run on 2026-12-20. The fetch step is the lab "
                 "README&rsquo;s — the excerpt was already on this machine, so it was not repeated.",
                 [("1-yes.ps1", "ps",
                   DATA + "$clip = \"$data/cache/mini_speech_commands/mini_speech_commands/yes/004ae714_nohash_0.wav\"\n"
                   + LAB + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/voice\" `\n"
                   "  --toolchain $lane --wav $clip"),
                  ("output.json", "json",
                   "{\n  \"model\": \"voice\",\n  \"device\": \"MYRIAD.1.2-ma2450\",\n  \"proposal\": \"yes\"\n}"),
                  ("2-stop.ps1", "ps",
                   DATA + "$clip = \"$data/cache/mini_speech_commands/mini_speech_commands/stop/012c8314_nohash_0.wav\"\n"
                   + LAB + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/voice\" `\n"
                   "  --toolchain $lane --wav $clip"),
                  ("output-2.json", "json",
                   "{\n  \"model\": \"voice\",\n  \"device\": \"MYRIAD.1.2-ma2450\",\n  \"proposal\": \"stop\"\n}"),
                  ("fetch.ps1", "ps",
                   "# download and digest-check the excerpt once\n" + DATA + LAB
                   + "python \"$lab/fetch_data.py\" voice --cache $data"),
                  replay("voice")],
                 bullets=["296,120 parameters; 901 recordings from held-out speakers",
                          "Agrees with the FP32 reference on every recording",
                          "The network loads in 1.4–1.8 s; a clip classifies in about 3 ms"]),
            table("Measured", "Held-out speakers, 901 recordings",
                  "Speech Commands uses a seeded-by-speaker hash split.",
                  ["Run", "Correct", "p50", "p95", "Agrees with FP32 reference"], [
                      ["Committed record", f"{num('817')} / 901 (90.7%)", num("3.40 ms"), num("3.89 ms"),
                       f"{num('1.0')} · max logit error 0.0284"],
                      ["Re-run 2026-12-20", f"{num('817')} / 901", num("2.88 ms"), num("3.14 ms"), num("1.0")]]),
            notes("Limits", "Read before you ship",
                  "What this is, and what it is not.",
                  [("Not ASR",
                    "Eight words, always one of them — there is no rejection and no free speech. For wake words "
                    "on both sticks see <a href=\"../keyword-spotting/\">keyword spotting</a>; for spoken "
                    "requests with typed arguments see the <a href=\"../voice-to-tool/\">voice-to-tool student</a>."),
                   ("Timing scope", SCOPE),
                   ("Runtime noise", NOISE)]),
        ],
        "evidence": lab_evidence("voice") + [("Speech Commands dataset",
                                              "https://www.tensorflow.org/datasets/catalog/speech_commands")],
    },
    {
        "slug": "form-localization", "title": "UI control localization", "role": "NCS1",
        "brand": "forms · 4 roles from pixels", "glyph": "target",
        "status": "verified", "sticks": "NCS1",
        "card": "Find a button, a text field, a checkbox and a radio button from pixels: "
                f"<b>{num('89.2%')} of 360 point checks</b> on 90 unseen form renders at {num('45.49 ms')} p95.",
        "h1": "UI control localization — four controls located from a single image",
        "lead": "The forms bundle reads an image of a form, resized to a single-channel 128×192 input, and returns "
                "a point for each of four roles: button, text box, checkbox, radio button. The host maps the points "
                "back to the picture&rsquo;s own pixel dimensions. On 90 new randomized Windows Forms renders it "
                "passed 321 of 360 point-in-box checks — the same count when the test set was replayed on the NCS1 "
                "on 2026-12-20.",
        "keywords": "ui form localization controls button textbox checkbox radio vision desktop automation pixels",
        "rows": [
            code("Run it", "One image in, four points out",
                 "The points are pixel coordinates in the image&rsquo;s own size — here a 384×256 render. The "
                 "model assumes every role is visible. Both commands were run on 2026-12-20; the output is shown "
                 "expanded.",
                 [("1-locate.ps1", "ps",
                   LAB + DATA + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/forms\" `\n"
                   "  --toolchain $lane --image \"$data/forms/form-0.png\""),
                  ("output.json", "json",
                   "{\n  \"device\": \"MYRIAD\",\n  \"points\": {\n    \"button\": [268, 212],\n    \"textbox\": [268, 12],\n"
                   "    \"checkbox\": [212, 100],\n    \"radio\": [220, 100]\n  }\n}"),
                  replay("forms")],
                 bullets=["19,252 parameters; four 32×48 heatmaps out, one per role",
                          "Buttons and text boxes located on all 90 test images; checkboxes and radio buttons carry the misses",
                          "About 41–45 ms per image once the network is loaded"]),
            table("Measured", "90 unseen renders, four checks each",
                  "Each image is scored with four point-in-box checks, one per role.",
                  ["Run", "Checks correct", "Button · text box · checkbox · radio", "p50 / p95 per image"], [
                      ["Committed record", f"{num('321')} / 360 (89.2%)", "90 · 90 · 65 · 76 out of 90",
                       f"{num('43.91 ms')} / {keep('45.49 ms')}"],
                      ["Re-run 2026-12-20", f"{num('321')} / 360", "90 · 90 · 65 · 76 out of 90",
                       f"{num('40.92 ms')} / {keep('41.37 ms')}"]],
                  note="The device matched the FP32 reference&rsquo;s exact grid point on 98.3% of checks (max "
                       "logit error 0.1426) — the only one of the four lab bundles that does not agree everywhere."),
            notes("Limits", "Read before you point it at a real screen",
                  "What the 89.2% covers.",
                  [("Same renderer, new layouts",
                    "The test images come from the same Windows Forms renderer and layout generator as training. "
                    "General desktop screenshots, absent controls and repeated roles remain open."),
                   ("Timing scope", SCOPE),
                   ("Runtime noise", NOISE)]),
        ],
        "evidence": lab_evidence("forms") + [("Forms renderer", f"{GH}/blob/main/labs/shave_models/render_forms.ps1")],
    },
    {
        "slug": "browser-grounding", "title": "Browser target ranking", "role": "NCS1",
        "brand": "grounding · 7,265 params", "glyph": "eye",
        "status": "experimental", "sticks": "NCS1",
        "card": "An honest negative: a 7,265-parameter ranker picks the right browser control on "
                f"<b>{num('7.4%')} of held-out Mind2Web steps</b> — because the target only reaches its "
                "32-candidate shortlist on 22% of them.",
        "h1": "Browser target ranking — fast, faithful, and not yet useful",
        "lead": "The grounding bundle ranks DOM candidates for a task such as “Open the reading list”, using the "
                "task text, earlier actions and up to 32 controls. On the stick it is numerically faithful and "
                "takes about 2.5 ms. On 310 held-out Mind2Web steps it picks the right control 23 times — the "
                "same count when the test set was replayed on the NCS1 on 2026-12-20 — so it is published as an "
                "experimental result with its bottleneck named.",
        "keywords": "browser grounding dom candidate ranking mind2web automation agent experimental negative",
        "rows": [
            code("Run it", "One screen description in, one control out",
                 "The input is UTF-8 JSON: a task, optional history, and the controls in accessibility order, each "
                 "with a unique ID. This is the lab README&rsquo;s example; run on 2026-12-20, the ranker chose the "
                 "“Reading list” link.",
                 [("controls.json", "json",
                   "{\n  \"task\": \"Open the reading list\",\n  \"controls\": [\n"
                   "    {\"id\": \"a\", \"name\": \"Download\", \"role\": \"button\", \"clickable\": true},\n"
                   "    {\"id\": \"b\", \"name\": \"Reading list\", \"role\": \"link\", \"clickable\": true}\n  ]\n}"),
                  ("1-rank.ps1", "ps",
                   LAB + "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/grounding\" `\n"
                   "  --toolchain $lane --screen controls.json"),
                  ("output.json", "json",
                   "{\n  \"model\": \"grounding\",\n  \"device\": \"MYRIAD.1.2-ma2450\",\n  \"proposal\": \"b\"\n}"),
                  replay("grounding")],
                 bullets=["7,265 parameters; up to 32 candidates, 96 features each",
                          "The stick and the FP32 reference chose the same candidate on all 310 held-out steps",
                          "It returns an ID and stops — no click, no typing, no tool run"]),
            table("Measured", "310 held-out Mind2Web steps, ten websites",
                  "The steps carry recorded prior actions; steps with missing candidates count as misses.",
                  ["Shortlist of up to 32 candidates", "Steps", "Share"], [
                      ["Contains the correct target", num("68"), num("21.9%")],
                      ["Learned ranker picks the target — committed record", num("23"), num("7.4%")],
                      ["Learned ranker picks the target — re-run 2026-12-20", num("23"), num("7.4%")],
                      ["First candidate picks the target (no model)", num("6"), num("1.9%")]],
                  note="2.46 / 2.82 ms p50 / p95 per shortlist in the committed record, 2.04 / 2.30 ms in the "
                       "re-run; agreement with the FP32 reference 1.0 (max logit error 0.0145)."),
            notes("Why it fails", "The bottleneck is upstream of the ranker",
                  "A faithful model at the wrong place in the pipeline.",
                  [("The shortlist is the ceiling",
                    "The correct target reached the 32-candidate shortlist on only 68 of 310 steps, so even a "
                    "perfect ranker tops out at 21.9% on this input. The lab names that limit as the first thing "
                    "to remove: score all eligible controls in blocks, count collapsed and hidden targets in the "
                    "failure accounting, and evaluate a fresh site split."),
                   ("What the score is not",
                    "Not multi-step task completion: one-step proposals with recorded prior actions, over ten "
                    "held-out websites, on the CC BY 4.0 Mind2Web recordings."),
                   ("Runtime noise", NOISE)]),
        ],
        "evidence": lab_evidence("grounding") + [("Mind2Web dataset",
                                                  "https://huggingface.co/datasets/osunlp/Mind2Web")],
    },
]

for _case in CASES:  # the verdict pill and the search blurb derive from the same fields
    _case["group"] = "Verified use cases" if _case["status"] == "verified" else "Experimental"
    _case["text"] = _case["brand"] + " · " + _case["sticks"]
