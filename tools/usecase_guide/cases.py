"""Content of the twelve use-case pages (docs/use-cases/<slug>/).

Every command is the exact invocation used in the December sessions; every
number is measured and traced by the `evidence` list. The list order is the
home-page card order — the three featured (dark) cards are placed so the
3-column grid fills without a hole (12 cards + 3 extra row-spans = 15 cells).
"""
from __future__ import annotations

from render import GH, num

NCS1 = r"tools\ncs1\.venv\Scripts\python.exe"
NCS2 = r"tools\ncs2\.venv\Scripts\python.exe"
CAMPAIGN = ("Verify-2026 campaign", f"{GH}/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md")
QUIRKS = ("Measured limits (quirks)", f"{GH}/blob/main/docs/shave/DEVICE_QUIRKS.md")
FAILURES = ("Failure catalog", f"{GH}/blob/main/docs/shave/FAILURES.md")


def code(tag, title, text, files, bullets=()):
    return {"kind": "code", "tag": tag, "title": title, "text": text, "bullets": bullets, "files": files}


def table(tag, title, text, headers, rows, note=None, bullets=()):
    return {"kind": "table", "tag": tag, "title": title, "text": text, "bullets": bullets,
            "headers": headers, "rows": rows, "note": note}


def notes(tag, title, text, callouts):
    return {"kind": "notes", "tag": tag, "title": title, "text": text, "callouts": callouts}


CASES: list[dict] = [
    {
        "slug": "audio-encoder", "title": "Whisper audio encoder", "role": "NCS1 + NCS2",
        "brand": "whisper-tiny · 8.2M params", "glyph": "sine", "featured": True,
        "status": "verified", "sticks": "NCS1 + NCS2",
        "card": "An 8.2M-parameter transformer encoder at <b>43× real-time</b> on the NCS2 — "
                "the verified building block for dictation and audio-search lanes.",
        "h1": "Whisper audio encoder — a transformer at 43× real-time on a $20 stick",
        "lead": "The whisper-tiny encoder (8.2M params, 16.4 MB FP16 IR) runs natively on both stick "
                "generations at 15-second windows — the verified building block for dictation, audio "
                "search and always-on audio lanes.",
        "keywords": "whisper audio encoder stt asr mel transformer realtime speech features",
        "rows": [
            table("Measured", "Real silicon, real numbers",
                  "Parity is the cosine similarity of the device output against the same IR run on the "
                  "CPU; throughput is warm steady-state per 15-second window.",
                  ["Stick", "Parity (cosine vs same-IR CPU)", "Throughput"], [
                      ["NCS2 · Myriad X", num("0.999907"),
                       f"{num('348 ms')} p50 per 15 s window — RTF 0.023 ({num('43× real-time')}), p95 352 ms over 40 warm runs"],
                      ["NCS1 · Myriad 2", num("0.999978"), "6.8 s per 15 s window first shot (RTF ≈ 0.45)"],
                  ],
                  note="<b>Why it's fast on the NCS2:</b> the NCE absorbs the convolutions and the graph "
                       "runs transport-bound — the SHAVEs stay cool and no thermal duty cycle engages."),
            code("Reproduce", "Export, lower, convert, verify",
                 "Three steps from Hugging Face weights to a verified device run. The LayerNormalization "
                 "lowering is required: the 2022.3 frontend segfaults on the torch-2.15 LN export.",
                 [("1-export.ps1", "ps",
                   "python -c \"import torch; from transformers import WhisperForConditionalGeneration; "
                   "m = WhisperForConditionalGeneration.from_pretrained('openai/whisper-tiny').eval().model.encoder; "
                   "torch.onnx.export(m, (torch.randn(1,80,1500),), 'whisper-15s.onnx', opset_version=17, "
                   "input_names=['mel'], dynamo=False)\""),
                  ("2-lower.ps1", "ps",
                   "# lower LayerNormalization to primitives (the 2022.3 frontend segfaults on torch-2.15 LN)\n"
                   "python lower_layernorm.py whisper-15s.onnx whisper-15s-lowered.onnx --opset 14"),
                  ("3-verify.ps1", "ps",
                   "# memory gate + compile + cosine vs same-IR CPU\n"
                   f"{NCS2} tools\\ncs2\\verify_2026.py whisper-15s-lowered.onnx "
                   "--name whisper-tiny-encoder-15s --compare cosine")],
                 bullets=["15-second windows — the verified shape",
                          "OpenVINO 2022.3.1 LTS on the NCS2, 2020.3.2 on the NCS1",
                          "The verifier writes a verdict JSON beside the model"]),
            notes("Limits", "Read before you ship",
                  "Two constraints come with the artifact: the window size and the scope.",
                  [("Window rule",
                    "Use the <b>15-second window</b>. The 30 s window drifts to cosine 0.9975 on the NCS2 "
                    "(FP16 accumulation span) and wedges the NCS1 infer queue. Longer audio = chain 15 s windows."),
                   ("Limitations",
                    "Encoder only — the decoder stays on the host (the asr-suite CTC student is the on-stick "
                    "dictation lane). The numeric gate is cosine ≥ 0.999 on the hidden state; end-to-end "
                    "transcription WER is a training lane, not a property of this artifact.")]),
        ],
        "evidence": [CAMPAIGN, ("Verifier source", f"{GH}/blob/main/tools/ncs2/verify_2026.py")],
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
                   f"uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad\n"
                   f"{NCS1} -m apps.gate.runner frame.png --device myriad --threshold 0.3"),
                  ("footage-triage.ps1", "ps",
                   "# 2 fps sampling, 2 in-flight requests (the measured +48% pipelining sweet spot)\n"
                   f"{NCS1} -m apps.footage.triage clip.mp4 --device myriad "
                   "--model models/ncs1/mobilenetv2-7.onnx --fps 2 --threshold 0.1 --pipeline 2"),
                  ("cascade.ps1", "ps",
                   f"{NCS2} -m apps.cascade.run frame.png --device myriad")],
                 bullets=["Emits a <code>myriadforge.event/1</code> JSON when the gate fires, above threshold",
                          "Top-3 label indices match the CPU reference exactly",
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
                   ("Limitations",
                    "Static 416×416 input — resize on the host. Anchor-only output: every frame costs a host "
                    "decode. The verified run uses a seeded input; accuracy on real footage is a dataset-lane "
                    "question.")]),
        ],
        "evidence": [CAMPAIGN, ("Decode source", f"{GH}/blob/main/tools/vision/yolox_decode.py"),
                     ("Soak script", f"{GH}/blob/main/tools/ncs2/yolox_soak.py")],
    },
    {
        "slug": "podcast-vad", "title": "Podcast / audio VAD gate", "role": "NCS1",
        "brand": "windowed VAD v7", "glyph": "bars",
        "status": "verified", "sticks": "NCS1",
        "card": "Windowed speech gating on device — the always-on audio front-end with measured "
                "false-wake rates.",
        "h1": "Podcast / audio VAD gate — the always-on audio front-end",
        "lead": "Window the audio on the host, gate speech on the stick, index the hits. The VAD suite "
                "passed all quality gates on device with measured false-wake rates.",
        "keywords": "vad voice activity detection speech podcast audio gate wake windows",
        "rows": [
            code("Run it", "Window, gate, index",
                 "Window the audio on the host, gate speech on the stick, index the hits. Writes a "
                 "speech-event index (timestamp + confidence) under <code>results/</code>.",
                 [("podcast-triage.ps1", "ps",
                   f"{NCS1} -m apps.podcast.triage episode.wav --window-s 1.0 --hop-s 0.5 --out-dir results")],
                 bullets=["1.0 s windows at a 0.5 s hop", "Windows-native"]),
            table("Measured", "Device numbers",
                  "Every row is a paired-gap measurement on the stick: the zero-compute gap model cancels "
                  "transfer and dispatch.",
                  ["Metric", "Value", "Conditions"], [
                      ["Paired-gap accuracy", f"{num('96.75%')} acc / 98.2% recall", "single session, 600 windows"],
                      ["Windowed v7 on VoxConverse", num("1,138/1,236"), "speech events — 22 intact recordings, 4.6 h"],
                      ["512 ms corrected stream", f"1,130 events, {num('63')} false wakes", "6.79 ms p95 per block"],
                      ["0 dB speech @ calibrated threshold", num("198/199"), "detected — 18/320 ambient false fires"],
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
                    "number is 6.79 ms p95 per block on the 512 ms stream. Windows-native.")]),
        ],
        "evidence": [("apps/podcast", f"{GH}/tree/main/apps/podcast"), ("VAD suite evidence", f"{GH}/blob/main/labs/SUITES.md")],
    },
    {
        "slug": "voice-to-tool", "title": "Voice-to-tool commands", "role": "NCS1",
        "brand": "voicetools v6 · 2.6M params", "glyph": "mic",
        "status": "verified", "sticks": "NCS1",
        "card": "A trained student turns speech into typed tool calls — beats its own host reference on "
                "exactness, false actions <b>and</b> latency.",
        "h1": "Voice-to-tool — speech becomes typed tool calls on the stick",
        "lead": "A trained 2.6M-param student replaces a general ASR→LLM pipeline: spoken request in, "
                "schema-checked tool call out, with rejection. It beats its own host reference on every axis.",
        "keywords": "voice command tool call intent speech student voicetools asr replacement",
        "rows": [
            code("Run it", "Run the trained bundle on the NCS1",
                 "The bundle manifest pins the model, IR, tokenizer and fixture digests; the eval writes a "
                 "device-evaluation JSON beside the bundle.",
                 [("voicetools.ps1", "ps",
                   "$lab = 'labs\\shave_models'\n"
                   f"& {NCS1} $lab\\device.py $lab\\bundles\\voicetools --toolchain tools\\ncs1 "
                   "--wav request.wav --rule utterance")],
                 bullets=["Typed output: schema-checked calls with rejection, not free text",
                          "The same bundle runs on the host for paired comparison"]),
            table("Measured", "Device vs its own host reference",
                  "Same model, same fixtures — the stick against the host CPU.",
                  ["Metric", "Whistle→Needle 3 host", "Voicetools student on NCS1"], [
                      ["Exact ordered calls", "44.4%", num("74.9%")],
                      ["False actions", "13.5%", num("6.8%")],
                      ["Latency p95", "430 ms", num("27.8 ms")],
                      ["Device/CPU agreement", "—", num("297/297")],
                  ],
                  note="v6 ships; v7 and v8 were falsified by the sealed gates — negative results kept in "
                       "the failure catalog. That is the point of the gates."),
            notes("Limits", "Read before you ship",
                  "One gate is missed, and the scope is fixed.",
                  [("Limitations",
                    "The v6 artifact misses the ≤1% false-action gate (53/421) — the sealed-eval discipline "
                    "exists because of exactly this. Scope: a fixed tool schema (12 benign tools, two ordered "
                    "calls); open slots route through the CTC head.")]),
        ],
        "evidence": [("device.py runner", f"{GH}/tree/main/labs/shave_models"),
                     ("voicetools spec", f"{GH}/blob/main/labs/shave_models/tools_spec.py")],
    },
    {
        "slug": "tts", "title": "On-stick speech synthesis", "role": "NCS1",
        "brand": "CueBall v0.2", "glyph": "speaker",
        "status": "verified", "sticks": "NCS1",
        "card": "CueBall v0.2: three learned stages on the stick, <b>55 ms per utterance</b>, "
                "byte-identical audio with 2 USB requests.",
        "h1": "CueBall — speech synthesis with three learned stages on the stick",
        "lead": "Duration network, acoustic network and decoder all run on the NCS1. v0.2 is the verified "
                "release: 55 ms per utterance, byte-identical audio, USB requests cut 8 → 2.",
        "keywords": "tts speech synthesis cueball voice utterance vocoder",
        "rows": [
            code("Run it", "Synthesize on the stick",
                 "Three learned stages — duration, acoustic, decoder — run on the NCS1.",
                 [("cueball.ps1", "ps",
                   "$lab = 'labs\\shave_models'\n"
                   f"& {NCS1} $lab\\device.py $lab\\bundles\\cueball --toolchain tools\\ncs1 "
                   "--text 'hello from the discontinued stick'")]),
            table("Measured", "The ladder",
                  "Each variant against the Kokoro host reference.",
                  ["Variant", "Latency", "Quality"], [
                      ["Kokoro host reference (INT8)", "2,026 ms", "4.3% WER"],
                      ["CueBall v0.1 (960-byte decoder)", "63 ms", "48.9% WER"],
                      ["<b>CueBall v0.2</b> (wider decoder tile)", num("55 ms"), "byte-identical audio"],
                      ["CueBall v0.3 (three learned stages)", "—", "28.6% device / 22.1% CPU"],
                  ],
                  note="The quality gap at this parameter budget is architectural and recorded as the "
                       "frontier — v0.2 remains the verified release; a pretrained HiFi-GAN vocoder failed "
                       "to run on the stick."),
            notes("Limits", "Read before you ship",
                  "What the measured numbers do and don't say.",
                  [("Limitations",
                    "28.6% device WER on v0.3's three-stage configuration; the intelligibility loss splits "
                    "between acoustic compression and unit selection. Free text scores separately from fixed "
                    "phrases.")]),
        ],
        "evidence": [("CueBall page", "https://chadstthomas-svg.github.io/myriadforge/cueball/"), FAILURES],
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
                    "OpenVINO CPU on the same host wins on short batches (3.91 ms) — the stick's value is "
                    "power and placement. Host prep dominates fresh 131,072-token requests: keep resident "
                    "graphs, feed appends. Gather width must stay ≤ 16,384 (shard wider indexes).")]),
        ],
        "evidence": [("RailShot README", f"{GH}/blob/main/apps/railshot/README.md"),
                     ("MagicEightBall release", f"{GH}/blob/main/labs/shave_models/boolean/RELEASE-NCS1.md")],
    },
    {
        "slug": "hybrid-decode", "title": "Hybrid LLM decode", "role": "NCS2",
        "brand": "SmolLM2-135M · experimental", "glyph": "layers", "featured": True,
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
        "card": "kNN-as-MatMul with a resident FP16 table — 10k×256 queries at <b>~285 qps</b>, plus the "
                "capacity calculator that sizes a table before you build it.",
        "h1": "kNN-as-MatMul — a resident vector table on the stick",
        "lead": "A 10,000×256 FP16 table lives in the graph; queries stream in at batch 32 and the stick "
                "returns scores. The host merges shard scores and owns IDs.",
        "keywords": "knn vector search embedding similarity matmul ann retrieval shard",
        "rows": [
            code("Run it", "Query a table, size the next one",
                 "The table is baked into the graph at convert time; queries are the only thing that crosses USB.",
                 [("query.ps1", "ps",
                   "# 10k×256 FP16 table resident in the graph, batch 32\n"
                   f"{NCS2} -m apps.knn_engine.engine --n 10000 --device myriad\n"
                   "# 100k×256 on the NCS1\n"
                   f"{NCS1} -m apps.knn_engine.engine --n 100000 --dim 256 --batch 32 --queries 100 --device myriad"),
                  ("capacity.ps1", "ps",
                   "# the capacity calculator sizes tables before you build them\n"
                   f"{NCS1} -m apps.knn_engine.capacity --n 50000 --dim 256")],
                 bullets=["Shard any index wider than 16,384 elements",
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
            code("Stick service", "One daemon, both sticks",
                 "<code>myriadforge-serve</code> is a stdlib HTTP daemon with one persistent worker per stick "
                 "lane (framed stdio, never a process per request). Requests to a busy stick queue — or "
                 "return 409 with the strict flag. The response below is abridged to the decision's "
                 "routing fields.",
                 [("serve.ps1", "ps", "uv run myriadforge-serve --host 127.0.0.1 --port 8766 --strict-concurrency"),
                  ("decide.http", "text",
                   "POST http://127.0.0.1:8766/decide\nContent-Type: application/json\n\n"
                   "{\"text\": \"package missing. review authorized.\"}"),
                  ("response.json", "json",
                   "{\n  \"ok\": true,\n  \"placement\": \"ncs1\",\n  \"engine\": \"onnxruntime\",\n"
                   "  \"decision\": { \"may_route\": true, \"action\": \"review_delivery\" }\n}")],
                 bullets=["Live: <code>/devices</code>, <code>/whisper-encode</code> (NCS2), <code>/decide</code> (NCS1)",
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
                "<b>3.73 ms on the NCS1</b>, 8.8 ms on the NCS2.",
        "h1": "Keyword spotting — an INT8 wake-word model verified on both sticks",
        "lead": "The pollen-robotics wake-word detector (0.1M params, a real TFLite export) reaches the sticks "
                "through a three-step de-quant recipe: one tf2onnx flag removes the INT8 Q/DQ scheme, the graph "
                "input is declared float32, and the residual no-op Cast is deleted. The result passes on both "
                "generations.",
        "keywords": "keyword spotting wake word kws pollen tflite int8 dequant quantized always-on",
        "rows": [
            code("Reproduce", "De-quantize, fix the boundary, verify",
                 "The recipe replaces eight hand-surgery attempts. Step 1 is a flag; steps 2 and 3 are small "
                 "ONNX graph edits, recorded in the campaign notes.",
                 [("1-dequantize.ps1", "ps",
                   "# one flag removes the INT8 Q/DQ scheme (<wake-word>.tflite is the source TFLite export)\n"
                   "tf2onnx --tflite <wake-word>.tflite --output pollen-deq.onnx --opset 13 --dequantize"),
                  ("2-verify-ncs2.ps1", "ps",
                   f"{NCS2} tools\\ncs2\\verify_2026.py pollen-final-clean3.onnx --name pollen-wakeword --compare cosine"),
                  ("3-verify-ncs1.ps1", "ps",
                   f"{NCS1} tools\\ncs1\\verify_2026_ncs1.py pollen-deq-fixed.onnx --name pollen-wakeword --compare cosine")],
                 bullets=["Declare the graph input <code>float32</code> — the dequantizer leaves the input boundary int8",
                          "Delete the residual no-op input Cast",
                          "38 nodes, 11 op types — it compiles on both generations with no workaround beyond the boundary fix"]),
            table("Measured", "Both sticks pass",
                  "The first 2026 external micro model verified on both generations.",
                  ["Stick", "Parity (cosine vs same-IR CPU)", "Throughput"], [
                      ["NCS2 · Myriad X", num("1.0"), f"{num('8.8 ms')} per inference — convert 1.2 s, compile 1.5 s (8 SHAVE / 8 CMX)"],
                      ["NCS1 · Myriad 2", num("1.0"), f"{num('3.73 ms')} per inference — convert 5.4 s, compile 1.8 s"],
                  ],
                  note="Input <code>[1, 16, 96]</code>. Footprint: 0.4 MB FP16 on the NCS2, a 0.2 MB IR on the NCS1."),
            notes("Why it matters", "The funnel template is proven",
                  "A small model with an outsized result for the campaign.",
                  [("Funnel template",
                    "This is the micro-sweep funnel's first full verification: source model → de-quant → "
                    "boundary fix → memory gate → compile ladder → cosine. The same sequence applies to the "
                    "next static-quantized candidate."),
                   ("Limitations",
                    "Static input shape; a single keyword detector, not open-vocabulary — pair it with the "
                    "<a href=\"../voice-to-tool/\">voice-to-tool</a> student for command slotting. Windows-native.")]),
        ],
        "evidence": [CAMPAIGN, ("NCS1 verifier", f"{GH}/blob/main/tools/ncs1/verify_2026_ncs1.py"),
                     ("NCS2 verifier", f"{GH}/blob/main/tools/ncs2/verify_2026.py")],
    },
]

for _case in CASES:  # the verdict pill and the search blurb derive from the same fields
    _case["group"] = "Verified use cases" if _case["status"] == "verified" else "Experimental"
    _case["text"] = _case["brand"] + " · " + _case["sticks"]
