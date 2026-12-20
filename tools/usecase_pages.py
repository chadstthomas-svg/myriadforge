"""Generate the MyriadForge use-case guide (docs/use-cases/*.html).

Builds one self-contained HTML page per use case in the light MyriadForge
site style (same palette/fonts as docs/thermal-drift.html) from a structured
content table below. Re-run after editing content:

    python tools/usecase_pages.py

Every command shown is the exact invocation used in the December sessions —
numbers are measured (see docs/shave/VERIFY_2026_CAMPAIGN.md and the linked
evidence), not projected.
"""
from __future__ import annotations

from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "docs" / "use-cases"

VERIFIED, EXPERIMENTAL, ROADMAP = "verified", "experimental", "roadmap"

CSS = """
@font-face{font-family:InstrumentSans;src:url('https://assets.21st.dev/42nd/studio/49c807bd7142e891d889981a800580cd395206a44a006bb1c5dfda04eca88601/assets/instrument-regular.woff2') format('woff2');font-weight:400;font-display:swap}
@font-face{font-family:InstrumentSans;src:url('https://assets.21st.dev/42nd/studio/49c807bd7142e891d889981a800580cd395206a44a006bb1c5dfda04eca88601/assets/instrument-medium.woff2') format('woff2');font-weight:500;font-display:swap}
@font-face{font-family:Plex;src:url('https://assets.21st.dev/42nd/studio/49c807bd7142e891d889981a800580cd395206a44a006bb1c5dfda04eca88601/assets/plex.woff2') format('woff2');font-weight:100 900;font-display:swap}
*{box-sizing:border-box}
body{margin:0;font-family:InstrumentSans,Arial,sans-serif;color:#171717;background:#fff;-webkit-font-smoothing:antialiased;font-feature-settings:'ss02','ss09'}
a{color:inherit;text-decoration:none}
h1,h2,h3{font-weight:400;letter-spacing:-1.8px;text-wrap:balance;margin:0}
p{margin:0;color:#525252;text-wrap:pretty}
code,pre{font-family:Plex,monospace}
.wrap{max-width:1280px;margin:auto;border-inline:1px solid #e5e5e5;position:relative}
.nav{display:flex;align-items:center;gap:28px;padding:0 32px;height:64px;border-bottom:1px solid #e5e5e5;position:sticky;top:0;background:rgba(255,255,255,.92);backdrop-filter:blur(8px);z-index:50}
.nav .wordmark{font-family:'Space Grotesk',InstrumentSans,sans-serif;font-weight:700;font-size:19px;color:#f53003;letter-spacing:-.5px}
.nav a.item{font-size:14px;font-weight:500;color:#525252;letter-spacing:-.3px}
.nav a.item:hover{color:#171717}
.nav .spacer{flex:1}
.nav .gh{font-size:13px;color:#737373;border:1px solid #e5e5e5;border-radius:8px;padding:5px 12px;background:#fff}
.nav .gh:hover{background:#fafafa}
.hero{padding:88px 48px 72px;position:relative}
.hero .kicker{font-family:Plex,monospace;font-size:13px;letter-spacing:.14em;color:#f53003;text-transform:uppercase;margin:0 0 18px}
.hero .kicker::before{content:'[ '}
.hero .kicker::after{content:' ]'}
.hero h1{font-size:clamp(34px,4.6vw,52px);line-height:1.12;letter-spacing:-2.2px;max-width:820px;color:#171717}
.hero p.lead{font-size:17px;line-height:26px;letter-spacing:-.4px;max-width:760px;margin-top:20px;color:#525252}
section.uc{border-top:1px solid #e5e5e5;position:relative}
section.uc::after{content:'';position:absolute;z-index:5;pointer-events:none;left:max(0px,calc(50% - 643px));top:-3px;width:7px;height:7px;background:#f53003;box-shadow:1285px 0 #f53003,0 531px #f53003,1285px 531px #f53003}
.section-container{max-width:1280px;margin:auto;display:flex;justify-content:space-between;gap:40px;padding:56px 48px;position:relative}
.backdrop{position:absolute;inset:0;background:radial-gradient(45% 100% at 70% 85%,rgba(245,48,3,.14),transparent),white;pointer-events:none}
.intro{position:relative;flex-shrink:0;width:400px}
.intro .tag{font-family:Plex,monospace;font-size:12.5px;letter-spacing:.12em;color:#f53003;text-transform:uppercase;margin:0 0 14px}
.intro .tag::before{content:'[ '}.intro .tag::after{content:' ]'}
.intro h2{font-size:32px;line-height:38px;letter-spacing:-1.6px;font-weight:400;text-wrap:pretty}
.intro p{margin:14px 0 0;font-size:15.5px;line-height:24px;letter-spacing:-.3px}
.benefits{list-style:none;padding:0;margin:20px 0 0;display:flex;flex-direction:column;gap:9px}
.benefits li{display:flex;gap:10px;line-height:21px;font-size:15px;letter-spacing:-.3px;color:#171717}
.benefits svg{width:16px;height:16px;margin-top:3px;flex-shrink:0;fill:#f53003}
.showcase{position:relative;min-width:0;flex:1;display:flex;flex-direction:column;gap:14px}
.editor-frame{border:1px solid white;border-radius:20px 0 0 0;background:rgba(245,48,3,.07);padding:8px 0 0 8px}
.editor{border-radius:12px 0 0 0;background:#fff;box-shadow:0 1px 3px #0000001a;display:flex;flex-direction:column;overflow:hidden}
.file-tabs{display:flex;min-height:43px;flex-shrink:0;overflow-x:auto;scrollbar-width:none;white-space:nowrap}
.ftab{display:flex;align-items:center;gap:8px;padding:10px 16px;background:#fafafa;border-right:1px solid #e5e5e5;border-bottom:1px solid #e5e5e5;font-size:13.5px;color:#171717;font-weight:500;flex-shrink:0}
.ftab .dot{width:8px;height:8px;border-radius:50%;background:#f53003;flex-shrink:0}
.tab-fill{flex:1;border-bottom:1px solid #e5e5e5;background:#fafafa;min-width:1px}
.code-panel{padding:20px 18px;background:#fff;overflow-x:auto}
.code-panel pre{margin:0;font:400 13.5px/21px Plex,monospace;color:#171717;white-space:pre}
.numbers{width:100%;border-collapse:collapse;font-size:14px;margin:14px 0 0;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 1px 3px #0000001a}
.numbers th{background:#fafafa;text-align:left;padding:10px 14px;font-weight:500;font-size:13px;color:#525252;border-bottom:1px solid #e5e5e5}
.numbers td{padding:10px 14px;border-bottom:1px solid #f0f0f0;letter-spacing:-.2px}
.numbers tr:last-child td{border-bottom:0}
.numbers .hot{color:#f53003;font-weight:500}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1px;background:#e5e5e5;border:1px solid #e5e5e5;border-radius:16px;overflow:hidden}
.ucard{background:white;padding:22px 24px;display:block;transition:background 80ms ease-out}
.ucard:hover{background:#fafafa}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}
.badge{font-family:Plex,monospace;font-size:10.5px;letter-spacing:.08em;padding:3px 9px;border-radius:999px;text-transform:uppercase}
.b-verified{background:#fff1ee;color:#f53003;border:1px solid rgba(245,48,3,.3)}
.b-experimental{background:#fff7e6;color:#9a6700;border:1px solid rgba(154,103,0,.3)}
.b-roadmap{background:#f5f5f5;color:#737373;border:1px solid #e5e5e5}
.b-ncs1{background:#f5f5f5;color:#171717;border:1px solid #e5e5e5}
.b-ncs2{background:#171717;color:#fff;border:1px solid #171717}
.b-both{background:#171717;color:#fff;border:1px solid #171717}
.ucard h3{font-size:19px;line-height:24px;letter-spacing:-.8px;font-weight:500;margin:0 0 6px}
.ucard p{font-size:14px;line-height:21px;letter-spacing:-.2px;color:#525252;margin:0}
.note{background:#fafafa;border:1px solid #e5e5e5;border-radius:14px;padding:14px 18px;font-size:14px;line-height:22px;color:#525252;margin:16px 0}
.note b{color:#171717;font-weight:500}
.ev{font-family:Plex,monospace;font-size:12px;color:#737373;margin-top:16px}
.ev a{text-decoration:underline;text-underline-offset:3px}
.ev a:hover{color:#f53003}
footer{border-top:1px solid #e5e5e5;padding:28px 48px;color:#737373;font-size:13px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px}
footer a{text-decoration:underline;text-underline-offset:3px}
@media(max-width:1023px){.section-container{flex-direction:column;gap:24px;padding:44px 24px}.intro{width:100%}.showcase{width:100%}.hero{padding:56px 24px 48px}.wrap{border-inline:0}}
"""

NAV = """<nav class="nav">
  <a class="wordmark" href="{home}">MyriadForge</a>
  <a class="item" href="{home}">Use cases</a>
  <a class="item" href="../index.html">The models</a>
  <a class="item" href="../hardware/index.html">Hardware</a>
  <a class="item" href="../thermal-drift.html">Thermal study</a>
  <span class="spacer"></span>
  <a class="gh" href="https://github.com/chadstthomas-svg/myriadforge">GitHub &#8599;</a>
</nav>"""
HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title} — MyriadForge use cases</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%238b7cf6'/%3E%3Cstop offset='.5' stop-color='%232bbd8e'/%3E%3Cstop offset='1' stop-color='%23f472b6'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='9' fill='url(%23g)'/%3E%3C/svg%3E" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
<style>{css}</style>
</head>
<body>
{nav}
<div class="blobs"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>
<div class="wrap">
  <header>
    <span class="kicker">{kicker}</span>
    <h1>{h1}</h1>
    {lead}
  </header>
  {body}
  <footer>MyriadForge use-case guide · <a href="{home}">all use cases</a> · <a href="https://chadstthomas-svg.github.io/myriadforge/">myriadforge.dev</a> · every number measured on real silicon</footer>
</div>
</body>
</html>"""


def page(slug: str, kicker: str, h1: str, lead: str, body: str, title: str | None = None) -> str:
    home = "index.html" if slug != "index" else "index.html"
    return HEAD.format(title=title or h1, css=CSS, kicker=kicker, h1=h1, lead=lead,
                       body=body, home=home, nav=NAV.format(home=home))


def cmd(line: str) -> str:
    return f"<pre><code>{line}</code></pre>"


def cmd_ps(lines: list[str], comment: str = "") -> str:
    c = f"<span class='c'># {comment}</span>\n" if comment else ""
    return f"<pre><code>{c}{chr(10).join(lines)}</code></pre>"


# ---------------------------------------------------------------- content --

SETUP_PREREQ = """
<div class="card"><h2>Prerequisites — once per machine</h2>
<h3>1 · Hardware</h3>
<p>Intel Neural Compute Stick 1 or 2 on a USB port with ~500 mA available
(windows enumerates them as <code class="inline">Movidius MA2X5X</code> /
<code class="inline">Movidius MyriadX</code>, USB IDs
<code class="inline">03E7:2150</code> / <code class="inline">03E7:2485</code>).
A powered hub is recommended when both are attached.</p>
<h3>2 · Driver (self-elevating, once)</h3>
<p>The WinUSB driver INF covers both generations:</p>
""" + cmd_ps(["powershell -ExecutionPolicy Bypass -File tools\\ncs2\\install_driver.ps1"]) + """
<p>Verify: Windows device manager shows the stick under the USBDevice class with status OK.</p>
<h3>3 · Runtimes (one per stick generation)</h3>
<p>Each lane pins the last OpenVINO that supports its silicon — NCS1 on
<b>2020.3.2</b> (Python 3.7), NCS2 on <b>2022.3.1 LTS</b> (Python 3.10). Both
scripts are idempotent and extract the MYRIAD plugin + firmware that the PyPI
wheels do not ship:</p>
""" + cmd_ps(["powershell -ExecutionPolicy Bypass -File tools\\ncs1\\setup_env.ps1",
              "powershell -ExecutionPolicy Bypass -File tools\\ncs2\\setup_env.ps1"]) + """
<h3>4 · The modern environment</h3>
""" + cmd_ps(["uv sync"]) + """
<p>Smoke-test the whole chain:</p>
""" + cmd_ps(["uv run myriadforge devices",
              "uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad",
              "tools\\ncs2\\.venv\\Scripts\\python.exe tools\\ncs2\\demo_mvp.py --lane ncs1 --device myriad --full"]) + """
<p class="msub">Expected: <span class="num">ncs1-myriad</span> and
<span class="num">ncs2-myriad</span> among the reported devices, and the MVP
summary printing MobileNetV2 gate timings, a kNN batch, and footage/podcast
gating counts.</p>
</div>"""


def evidence(*links: str) -> str:
    items = " · ".join(f'<a href="{h}">{t}</a>' for t, h in links)
    return f'<div class="ev">Evidence: {items}</div>'


PAGES: dict[str, dict] = {}

PAGES["index"] = {
    "title": "What you can build",
    "kicker": "use cases · both sticks",
    "h1": "What the discontinued sticks can do for you today",
    "lead": ("<p>Every use case below runs on real Intel Movidius silicon — the "
             "NCS1 (Myriad 2, 12 SHAVEs, ~1 W) and the NCS2 (Myriad X, 16 SHAVEs + "
             "NCE). Each page gives the exact setup, the exact commands, the "
             "measured numbers, and the honest limits. "
             "Badges: <span class='badge b-verified'>VERIFIED</span> reproduced with "
             "measured evidence · <span class='badge b-experimental'>EXPERIMENTAL</span> "
             "runs, numbers still settling · <span class='badge b-roadmap'>ROADMAP</span> "
             "designed, not yet demonstrated.</p>"),
    "body": SETUP_PREREQ + """
<div class="card"><h2>The use cases</h2>
<div class="grid">
  <a class="ucard" href="vision-gate/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-both">NCS1 + NCS2</span></span><h3>Always-on vision gate</h3><p>Classify video frames on the stick at ~1 W; the CPU only wakes for interesting frames. Gate + cascade + 48%-throughput pipelining.</p></a>
  <a class="ucard" href="podcast-vad/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-ncs1">NCS1</span></span><h3>Podcast / audio VAD gate</h3><p>Windowed speech gating on device — the always-on audio front-end with measured false-wake rates.</p></a>
  <a class="ucard" href="vector-search/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-ncs1">NCS1</span></span><h3>kNN vector search</h3><p>kNN-as-MatMul with a resident FP16 table — 10k×256 queries at ~285 qps, plus the capacity calculator.</p></a>
  <a class="ucard" href="voice-to-tool/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-ncs1">NCS1</span></span><h3>Voice-to-tool commands</h3><p>Trained student turns speech into typed tool calls — beats its own host reference on exactness, false actions AND latency.</p></a>
  <a class="ucard" href="tts/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-ncs1">NCS1</span></span><h3>On-stick speech synthesis</h3><p>CueBall v0.2: three learned stages on the stick, 55 ms per utterance, byte-identical audio with 2 USB requests.</p></a>
  <a class="ucard" href="decisions/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-both">NCS1 + NCS2</span></span><h3>Typed decisions + durable streams</h3><p>MagicEightBall (480-byte compiled decision model, 131,072-token context) behind RailShot's restartable JSONL sessions.</p></a>
  <a class="ucard" href="mcp-integration/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-both">NCS1 + NCS2</span></span><h3>MCP / agent integration</h3><p>Expose decision, intent, voice and embedding models to desktop agents (Unsloth Studio, any MCP client) over loopback HTTP.</p></a>
  <a class="ucard" href="audio-encoder/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-both">NCS1 + NCS2</span></span><h3>Whisper audio encoder</h3><p>An 8.2M-param transformer encoder at <span class="num">43× real-time</span> on the NCS2 — feature extraction for dictation and audio search lanes.</p></a>
  <a class="ucard" href="hybrid-decode/"><span class="badges"><span class="badge b-experimental">EXPERIMENTAL</span><span class="badge b-ncs2">NCS2</span></span><h3>Hybrid LLM decode</h3><p>A 135M Llama decoder split across two resident device graphs + CPU layers — the resident-memory wall, measured and worked around.</p></a>
  <a class="ucard" href="object-detection/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-ncs2">NCS2</span></span><h3>Object detection (YOLOX)</h3><p>The full YOLOX-Tiny detector at 96 ms per 416×416 frame on the NCS2 — 2.8× the bare-metal bonnet number. Boxes decode on the host.</p></a>
  <a class="ucard" href="thermal-reliability/"><span class="badges"><span class="badge b-verified">VERIFIED</span><span class="badge b-both">NCS1 + NCS2</span></span><h3>Thermal & reliability testing</h3><p>The drift-probe + soak methodology: find the firmware's thermal duty cycle before your deployment does.</p></a>
</div></div>

<div class="card"><h2>Which stick for what</h2>
<table>
<tr><th></th><th>NCS1 · Myriad 2</th><th>NCS2 · Myriad X</th></tr>
<tr><td><b>Best at</b></td><td>Dense 3×3 convs (31–50.6 GFLOPS), always-on gates, tiny decision graphs (480-byte compiled)</td><td>NCE-accelerated convs (transport-bound ≈ compute-free), transformer encoders (43× RT), decode loops up to ~16 resident layers</td></tr>
<tr><td><b>Watch out</b></td><td>depthwise/1×1 runs at 2.5–3.2 GFLOPS; RMSNorm-family inputs must stay |x| &lt; 256 (FP16 square overflow); thermal duty cycle at ~10 min full-SHAVE load (−24%)</td><td>graph allocation ≈ 224 MiB <i>total across all resident graphs</i>; INT8 graphs need the de-quant pipeline; 2022.3.1 LTS pin (plugin removed later)</td></tr>
<tr><td><b>Runtime</b></td><td>OpenVINO 2020.3.2 · Python 3.7</td><td>OpenVINO 2022.3.1 LTS · Python 3.10</td></tr>
</table>
</div>

<div class="card"><h2>Roadmap — designed, not yet demonstrated</h2>
<table>
<tr><th>Use case</th><th>Status</th><th>What closes it</th></tr>
<tr><td>Mirage vision features (describe / OCR-lite)</td><td><span class="badge b-experimental">EXPERIMENTAL</span> format decoded</td><td>Vision-forward port to OpenVINO ops (tower extracted, ~few MB FP16)</td></tr>
<tr><td>Keyword spotting (pollen-robotics)</td><td><span class="badge b-experimental">EXPERIMENTAL</span> INT8 pipeline 10/12</td><td>Last 2 nested-dequant constants</td></tr>
<tr><td>BGE embeddings on NCS2</td><td><span class="badge b-roadmap">ROADMAP</span></td><td>Dynamic-Reshape surgery on the attention heads</td></tr>
<tr><td>Dictation student (asr suite)</td><td><span class="badge b-roadmap">ROADMAP</span></td><td>Train the spec'd CTC student against the Whistle teacher</td></tr>
<tr><td>functiongemma teacher → tool-call student v3</td><td><span class="badge b-roadmap">ROADMAP</span></td><td>Training run (weights downloaded; teacher 3.9× over envelope as direct run — student lane as planned)</td></tr>
<tr><td>Multi-stick pool (fast-first MULTI)</td><td><span class="badge b-verified">VERIFIED</span> at probe level</td><td>Serving integration (+12% throughput measured: fast-device-first, depth 4)</td></tr>
</table>
</div>

""" + evidence((" VERIFY-2026 campaign", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md"),
               (" measured limits (quirks)", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/DEVICE_QUIRKS.md")),

}

PAGES["vision-gate"] = {
    "title": "Always-on vision gate",
    "kicker": "use case · verified",
    "h1": "Always-on vision gate — classify frames at ~1 W",
    "lead": ("<p>A MobileNet-class gate runs continuously on the stick; your CPU only "
             "wakes for frames the gate flags. The measured cascade economics: the "
             "gate costs ~76 ms/frame at ~1 W while the host brain costs ~1.59 s/frame "
             "on a 30 W CPU — a ~26× per-frame ratio, and the gate never touches your CPU.</p>"),
    "body": """
<div class="card"><h2>Quickstart — single image</h2>
""" + cmd_ps(["uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad",
              "tools\\ncs1\\.venv\\Scripts\\python.exe -m apps.gate.runner frame.png --device myriad --threshold 0.3"]) + """
<p>Emits a <code class="inline">myriadforge.event/1</code> JSON when the gate fires
(above threshold), with top-3 label indices matching the CPU reference exactly.</p>
</div>
<div class="card"><h2>Footage triage — video in, event index out</h2>
""" + cmd_ps(["tools\\ncs1\\.venv\\Scripts\\python.exe -m apps.footage.triage clip.mp4 --device myriad --model models/ncs1/mobilenetv2-7.onnx --fps 2 --threshold 0.1 --pipeline 2"], "2 fps sampling, 2 in-flight requests (the measured +48% pipelining sweet spot)") + """
<p>Writes a timestamp/label/confidence index under <code class="inline">results/</code>.
Measured: <span class="num">21.1 gated frames/s</span> sustained in the 30-minute
soak (38,100 inferences, zero failures); async-2 pipelining raises
15.7 → <span class="num">23.2 inf/s</span> single-request throughput.</p>
</div>
<div class="card"><h2>Cascade — gate wakes the host brain</h2>
""" + cmd_ps(["tools\\ncs2\\.venv\\Scripts\\python.exe -m apps.cascade.run frame.png --device myriad"]) + """
<p>The gate runs on-stick; on a hit the host runs the heavy describe model.
Measured on cartoon content the original ImageNet gate fired 59–60/60 —
which is why the suite now ships the task-specific vision-gate v1
(100% diagnostic / 99.9% sealed generalization at <span class="num">8.1 ms</span>).
The lesson is in every good gate design: train the decision, not a general
perception front-end.</p>
</div>
<div class="note"><b>Thermal note.</b> Sustained full-SHAVE load engages a firmware
duty cycle at ~10 minutes (−24% throughput, reversible on idle). At gate-class
duty cycles (MobileNetV2 mixed structure) it does not engage in 15 minutes. See
<a href="../thermal-reliability/" style="text-decoration:underline">thermal & reliability</a>.</div>
""" + evidence((" apps/gate", "https://github.com/chadstthomas-svg/myriadforge/tree/main/apps/gate"),
               (" SUITES.md", "https://github.com/chadstthomas-svg/myriadforge/blob/main/labs/SUITES.md"),
               (" vision-gate evidence", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/README.md")) + """
<div class="note"><b>Limitations.</b> Windows-native (the WinUSB driver story);
static shapes — swap models, don't resize inputs; the ImageNet-generalist gate
mis-fires confidently on cartoon/animation content — use the task-specific
vision-gate for footage triage.</div>""",
}

PAGES["podcast-vad"] = {
    "title": "Podcast / audio VAD gate",
    "kicker": "use case · verified",
    "h1": "Podcast / audio VAD gate — the always-on audio front-end",
    "lead": "<p>Window the audio on the host, gate speech on the stick, index the hits. The VAD suite passed all quality gates on device with measured false-wake rates.</p>",
    "body": """
<div class="card"><h2>Quickstart</h2>
""" + cmd_ps(["tools\\ncs1\\.venv\\Scripts\\python.exe -m apps.podcast.triage episode.wav --window-s 1.0 --hop-s 0.5 --out-dir results"]) + """
<p>Writes a speech-event index (timestamp + confidence) under
<code class="inline">results/</code>.</p>
</div>
<div class="card"><h2>Measured device numbers</h2>
<table>
<tr><th>Metric</th><th>Value</th><th>Conditions</th></tr>
<tr><td>Paired-gap accuracy</td><td><span class="num">96.75%</span> acc / 98.2% recall</td><td>single session, 600 windows</td></tr>
<tr><td>Windowed v7 on VoxConverse</td><td><span class="num">1,138/1,236</span> speech events</td><td>22 intact recordings, 4.6 h</td></tr>
<tr><td>512 ms corrected stream</td><td>1,130 events, <span class="num">63</span> false wakes</td><td>6.79 ms p95 per block</td></tr>
<tr><td>0 dB speech @ calibrated threshold</td><td><span class="num">198/199</span> detected</td><td>18/320 ambient false fires</td></tr>
</table>
</div>
<div class="note"><b>Honest limits.</b> Continuous CPU Silero still beats the
native graph on indoor audio (474 vs 411 events / 51 vs 93 false wakes on
DESED) — the native graph's win is <i>placement</i> (~1 W always-on), not raw
quality. Speaker-disjoint recall drops to 90.41%. The adaptive-recurrence and
Mini-4 architecture variants failed their gates (see the failure catalog).</div>
""" + evidence((" apps/podcast", "https://github.com/chadstthomas-svg/myriadforge/tree/main/apps/podcast"),
               (" VAD suite evidence", "https://github.com/chadstthomas-svg/myriadforge/blob/main/labs/SUITES.md")) + """
<div class="note"><b>Limitations.</b> The 3.89 ms historical p95 was measured on
precomputed features — the honest end-to-end number is 6.79 ms p95 per block on
the 512 ms stream. Windows-native.</div>""",
}

PAGES["vector-search"] = {
    "title": "kNN vector search",
    "kicker": "use case · verified",
    "h1": "kNN-as-MatMul — a resident vector table on the stick",
    "lead": "<p>A 10,000×256 FP16 table lives in the graph; queries stream in at batch 32 and the stick returns scores. The host merges shard scores and owns IDs.</p>",
    "body": """
<div class="card"><h2>Quickstart</h2>
""" + cmd_ps(["tools\\ncs2\\.venv\\Scripts\\python.exe -m apps.knn_engine.engine --n 10000 --device myriad",
              "tools\\ncs1\\.venv\\Scripts\\python.exe -m apps.knn_engine.engine --n 100000 --dim 256 --batch 32 --queries 100 --device myriad",
              "tools\\ncs1\\.venv\\Scripts\\python.exe -m apps.knn_engine.capacity --n 50000 --dim 256"], "the capacity calculator sizes tables before you build them") + """
</div>
<div class="card"><h2>Measured numbers</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>10k×256 FP16 table, batch 32</td><td><span class="num">~285 queries/s</span></td></tr>
<tr><td>Wide-output ceiling</td><td>Gemm outputs ≤ 20k OK, 40k hangs</td></tr>
<tr><td>Gather width cliff</td><td>≤ 16,384 elements — beyond it the device returns <b>silent zeros</b></td></tr>
<tr><td>Weight-fit boundary</td><td>(5.1, 25.6) MB per graph — above it the stick drops off USB</td></tr>
</table>
</div>
<div class="note"><b>Hard rules learned the hard way.</b> Shard any index wider
than 16,384 elements (the failure is silent zeros, not an error); keep outputs
≤ 20k wide; keep total resident weights under ~25.6 MB per graph on the NCS1 —
at 25.6 MB the device drops off USB and needs a replug.</div>
""" + evidence((" apps/knn_engine", "https://github.com/chadstthomas-svg/myriadforge/tree/main/apps/knn_engine"),
               (" NCS1 roadmap", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/NCS1_ROADMAP.md")) + """
<div class="note"><b>Limitations.</b> Windows-native; the table is baked at
convert time — version the index with the model that embeds into it.</div>""",
}

PAGES["voice-to-tool"] = {
    "title": "Voice-to-tool commands",
    "kicker": "use case · verified",
    "h1": "Voice-to-tool — speech becomes typed tool calls on the stick",
    "lead": "<p>A trained 2.6M-param student replaces a general ASR→LLM pipeline: spoken request in, schema-checked tool call out, with rejection. It beats its own host reference on every axis.</p>",
    "body": """
<div class="card"><h2>Quickstart — run the trained bundle on NCS1</h2>
""" + cmd_ps(["$lab = 'labs\\shave_models'",
              "& tools\\ncs1\\.venv\\Scripts\\python.exe $lab\\device.py $lab\\bundles\\voicetools --toolchain tools\\ncs1 --wav request.wav --rule utterance"]) + """
<p>The bundle manifest pins the model/IR/tokenizer/fixture digests; the eval
writes device-evaluation JSON beside the bundle.</p>
</div>
<div class="card"><h2>Measured (device vs its own host reference)</h2>
<table>
<tr><th>Metric</th><th>Whistle→Needle 3 host</th><th>Voicetools student on NCS1</th></tr>
<tr><td>Exact ordered calls</td><td>44.4%</td><td><span class="num">74.9%</span></td></tr>
<tr><td>False actions</td><td>13.5%</td><td><span class="num">6.8%</span></td></tr>
<tr><td>Latency p95</td><td>430 ms</td><td><span class="num">27.8 ms</span></td></tr>
<tr><td>Device/CPU agreement</td><td>—</td><td><span class="num">297/297</span></td></tr>
</table>
<p class="msub">v6 ships; v7 and v8 were falsified by the sealed gates (negative
results kept in the failure catalog — that is the point of the gates).</p>
</div>
""" + evidence((" device.py runner", "https://github.com/chadstthomas-svg/myriadforge/tree/main/labs/shave_models"),
               (" voicetools spec", "https://github.com/chadstthomas-svg/myriadforge/blob/main/labs/shave_models/tools_spec.py")) + """
<div class="note"><b>Limitations.</b> The v6 artifact misses the ≤1% false-action
gate (53/421) — the sealed-eval discipline exists because of exactly this.
Scope: fixed tool schema (12 benign tools, two ordered calls); open slots route
through the CTC head.</div>""",
}

PAGES["tts"] = {
    "title": "On-stick speech synthesis",
    "kicker": "use case · verified",
    "h1": "CueBall — speech synthesis with three learned stages on the stick",
    "lead": "<p>Duration network, acoustic network and decoder all run on the NCS1. v0.2 is the verified release: 55 ms per utterance, byte-identical audio, USB requests cut 8 → 2.</p>",
    "body": """
<div class="card"><h2>Quickstart</h2>
""" + cmd_ps(["$lab = 'labs\\shave_models'",
              "& tools\\ncs1\\.venv\\Scripts\\python.exe $lab\\device.py $lab\\bundles\\cueball --toolchain tools\\ncs1 --text 'hello from the discontinued stick'"]) + """
</div>
<div class="card"><h2>Measured ladder</h2>
<table>
<tr><th>Variant</th><th>Latency</th><th>WER</th></tr>
<tr><td>Kokoro host reference (INT8)</td><td>2,026 ms</td><td>4.3%</td></tr>
<tr><td>CueBall v0.1 (960-byte decoder)</td><td>63 ms</td><td>48.9%</td></tr>
<tr><td><b>CueBall v0.2 (wider decoder tile)</b></td><td><span class="num">55 ms</span></td><td>byte-identical audio</td></tr>
<tr><td>CueBall v0.3 (three learned stages)</td><td>—</td><td>28.6% device / 22.1% CPU</td></tr>
</table>
<p class="msub">The quality gap at this parameter budget is architectural and
recorded as the frontier — v0.2 remains the verified release; a pretrained
HiFi-GAN vocoder failed to run on the stick.</p>
</div>
""" + evidence((" CueBall page", "https://chadstthomas-svg.github.io/myriadforge/cueball/"),
               (" failure catalog", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/FAILURES.md")) + """
<div class="note"><b>Limitations.</b> 28.6% device WER on v0.3's three-stage
configuration; the intelligibility loss splits between acoustic compression and
unit selection. Free text scores separately from fixed phrases.</div>""",
}

PAGES["decisions"] = {
    "title": "Typed decisions + durable streams",
    "kicker": "use case · verified",
    "h1": "MagicEightBall + RailShot — decisions that survive restarts",
    "lead": "<p>A 480-byte compiled Boolean decision model answers yes/no/category/action over a 131,072-token context, and RailShot wraps it in durable, ordered JSONL sessions with retry, veto and restart recovery.</p>",
    "body": """
<div class="card"><h2>Quickstart — RailShot on CPU</h2>
""" + cmd_ps(['python -m pip install numpy onnxruntime sentencepiece',
              '@' + chr(34),
              chr(34) + 'stream_id' + chr(34) + ':' + chr(34) + 'case-42' + chr(34) + ',' + chr(34) + 'seq' + chr(34) + ':1,' + chr(34) + 'append' + chr(34) + ':' + chr(34) + 'Duplicate charge. ' + chr(34) + '}',
              chr(34) + 'stream_id' + chr(34) + ':' + chr(34) + 'case-42' + chr(34) + ',' + chr(34) + 'seq' + chr(34) + ':2,' + chr(34) + 'append' + chr(34) + ':' + chr(34) + 'Review authorized.' + chr(34) + '}',
              chr(34) + 'stream_id' + chr(34) + ':' + chr(34) + 'case-42' + chr(34) + ',' + chr(34) + 'seq' + chr(34) + ':3,' + chr(34) + 'append' + chr(34) + ':' + chr(34) + ' Do not route.' + chr(34) + '}',
              chr(34) + '@ | python -m apps.railshot --db results/railshot.sqlite3']) + """
<p>Each append returns the resulting Boolean answer, category and proposed
action as JSON. Re-running the same journal replays committed results;
continue the document with seq 4. The 2nd result proposes
<code class="inline">review_billing</code>; the 3rd clears it.</p>
</div>
<div class="card"><h2>Native NCS1 release</h2>
""" + cmd_ps(["$b = 'labs\\shave_models\\boolean'",
              "& tools\\ncs1\\.venv\\Scripts\\python.exe $b\\release.py $b\\bundles\\magiceightball-batch $b\\bundles\\magiceightball.m8b",
              "& tools\\ncs1\\.venv\\Scripts\\python.exe $b\\runtime.py $b\\bundles\\magiceightball.m8b --release-stick ncs1 --text 'package missing. review authorized.'"]) + """
<p>Use a separate journal per backend; the adapter checks for a cold
<code class="inline">03E7:2150</code> device before loading the compact archive.</p>
</div>
<div class="card"><h2>Measured</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Compact compiled graph</td><td><span class="num">480 bytes</span> — smallest known compiled decision model on any accelerator</td></tr>
<tr><td>128 decisions, one USB request</td><td><span class="num">6.43 ms</span> median (~35× vs per-request)</td></tr>
<tr><td>Context limit</td><td>131,072 tokens, mixed inputs + final veto passed on device</td></tr>
<tr><td>Restart/retry/late-veto recovery</td><td><span class="num">48/48</span> industry checks</td></tr>
</table>
</div>
""" + evidence((" RailShot README", "https://github.com/chadstthomas-svg/myriadforge/blob/main/apps/railshot/README.md"),
               (" MagicEightBall release", "https://github.com/chadstthomas-svg/myriadforge/blob/main/labs/shave_models/boolean/RELEASE-NCS1.md")) + """
<div class="note"><b>Limitations.</b> OpenVINO CPU on the same host wins on short
batches (3.91 ms) — the stick's value is power and placement, not raw speed;
host prep dominates fresh 131,072-token requests (keep resident graphs, feed
appends). Gather width must stay ≤ 16,384 (shard wider indexes).</div>""",
}

PAGES["mcp-integration"] = {
    "title": "MCP / agent integration",
    "kicker": "use case · verified",
    "h1": "MCP integration — the sticks as agent tools",
    "lead": "<p>An MCP server exposes evaluated stick workloads (typed decisions, intent, voice commands, embeddings, device discovery) to any MCP client — verified end-to-end in Unsloth Studio with a local Qwen3 invoking all five tools.</p>",
    "body": """
<div class="card"><h2>Setup</h2>
<div class="steps">
<li>Run both lane setups + bind the driver (see <a href="../index.html" style="text-decoration:underline">Prerequisites</a>); add SentencePiece to the NCS1 venv:
""" + cmd_ps(["tools\\ncs1\\.venv\\Scripts\\python.exe -m pip install sentencepiece==0.1.99"]) + """</li>
<li>Install the bridge extra: """ + cmd_ps(["uv sync --extra unsloth"]) + """</li>
<li>Optional embedding tool (EmbeddingGemma-2 output projection):
""" + cmd_ps(["uv run --no-sync hf download google/embeddinggemma-2 config.json tokenizer_config.json tokenizer.json tokenizer.model model.safetensors --revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir models/embeddinggemma2",
              "$env:MYRIAD_EMBEDDINGGEMMA_CHECKPOINT = (Resolve-Path models/embeddinggemma2).Path"]) + """</li>
<li>Start the server: """ + cmd_ps(["uv run --no-sync myriadforge-unsloth-mcp --transport streamable-http --host 127.0.0.1 --port 8765"]) + """</li>
<li>Point your MCP client at <code class="inline">http://127.0.0.1:8765/mcp</code>
(loopback only, no auth) — or use stdio for other hosts.</li>
</div>
</div>
<div class="card"><h2>The five tools</h2>
<table>
<tr><th>Tool</th><th>Stick</th><th>What it returns</th></tr>
<tr><td>myriad_devices</td><td>both</td><td>enumerated devices + placement policy</td></tr>
<tr><td>myriad_policy_decision</td><td>NCS1</td><td>MagicEightBall typed decision</td></tr>
<tr><td>myriad_classify_intent</td><td>NCS1</td><td>intent class (measured held-out 80.1%)</td></tr>
<tr><td>myriad_classify_voice_command</td><td>NCS1</td><td>8-class isolated-word (not ASR)</td></tr>
<tr><td>myriad_embed_texts</td><td>NCS2</td><td>EmbeddingGemma-2 output projection, cosine ≥ 0.9999965</td></tr>
</table>
</div>
<div class="note"><b>Placement honesty.</b> Every result names its placement —
<code class="inline">device=myriad</code> fails if the stick is missing; a CPU
fallback is never silently credited as NCS inference. Whisper/VLM/full
embedding backbones do NOT run on the sticks (the output projection is an
offload path, not a full model).</div>
""" + evidence((" UNSLOTH_MYRIAD_MCP.md", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/UNSLOTH_MYRIAD_MCP.md"),
               (" unsloth_mcp.py", "https://github.com/chadstthomas-svg/myriadforge/blob/main/src/myriadforge/unsloth_mcp.py")) + """
<div class="note"><b>Limitations.</b> Legacy runtimes need their own Python
versions (3.7 / 3.10) — the bridge spawns isolated workers; MCP results return
as JSON text content (SDK behavior); embedding results overflow a 4,096-token
chat context (fine at 8,192).</div>""",
}

PAGES["audio-encoder"] = {
    "title": "Whisper audio encoder",
    "kicker": "use case · verified",
    "h1": "Whisper audio encoder — a transformer at 43× real-time on a $20 stick",
    "lead": "<p>The whisper-tiny encoder (8.2M params, 16.4 MB FP16 IR) runs natively on both stick generations at 15-second windows — the verified building block for dictation, audio search and always-on audio lanes.</p>",
    "body": """
<div class="card"><h2>Measured on real silicon</h2>
<table>
<tr><th>Stick</th><th>Parity (cosine vs same-IR CPU)</th><th>Throughput</th></tr>
<tr><td>NCS2 · Myriad X (2022.3.1, 8 SHAVE/8 CMX)</td><td><span class="num">0.999907</span></td><td><span class="num">348 ms p50 per 15 s window — RTF 0.023 (43× real-time)</span>, p95 352 ms over 40 warm runs</td></tr>
<tr><td>NCS1 · Myriad 2 (2020.3.2, opset-11 path)</td><td><span class="num">0.999978</span></td><td>6.8 s per 15 s window first shot (RTF ≈ 0.45)</td></tr>
</table>
<p class="msub">Why it's fast on the NCS2: the NCE absorbs the convolutions and
the graph runs transport-bound — the SHAVEs stay cool and no thermal duty
cycle engages.</p>
</div>
<div class="card"><h2>Reproduce — export, lower, convert, verify</h2>
<div class="steps">
<li>Export (training venv, transformers 5.x):
""" + cmd_ps(["python -c \"import torch; from transformers import WhisperForConditionalGeneration; m = WhisperForConditionalGeneration.from_pretrained('openai/whisper-tiny').eval().model.encoder; torch.onnx.export(m, (torch.randn(1,80,1500),), 'whisper-15s.onnx', opset_version=17, input_names=['mel'], dynamo=False)\""]) + """</li>
<li>Lower LayerNormalization to primitives (the 2022.3 frontend segfaults on torch-2.15 LN):
""" + cmd_ps(["python lower_layernorm.py whisper-15s.onnx whisper-15s-lowered.onnx --opset 14"]) + """</li>
<li>Verify on the stick (memory gate + compile + cosine vs same-IR CPU):
""" + cmd_ps(["tools\\ncs2\\.venv\\Scripts\\python.exe tools\\ncs2\\verify_2026.py whisper-15s-lowered.onnx --name whisper-tiny-encoder-15s --compare cosine"]) + """</li>
</div>
</div>
<div class="note"><b>Window rule.</b> Use the <b>15-second window</b>. The 30 s
window drifts to cosine 0.9975 on NCS2 (FP16 accumulation span) and wedges the
NCS1 infer queue. Longer audio = chain 15 s windows.</div>
""" + evidence((" verify-2026 campaign", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md"),
               (" export tooling", "https://github.com/chadstthomas-svg/myriadforge/blob/main/tools/ncs2/verify_2026.py")) + """
<div class="note"><b>Limitations.</b> Encoder only — the decoder stays on host
(the asr-suite CTC student is the on-stick dictation lane). Numeric gate is
cosine ≥ 0.999 on the hidden state; end-to-end transcription WER is a training
lane, not a property of this artifact.</div>""",
}

PAGES["hybrid-decode"] = {
    "title": "Hybrid LLM decode",
    "kicker": "use case · experimental",
    "h1": "Hybrid LLM decode — 30 layers across two resident graphs + CPU",
    "lead": "<p>The NCS2's graph-allocation budget is ≈224 MiB <i>total across all resident graphs</i> (measured by layer bisection: 16 layers OK, 24 OOM). A 30-layer decoder therefore runs as two resident device graphs plus CPU layers — the stick carries what fits, the CPU carries the overflow, the CPU shuttles the hidden state between segments.</p>",
    "body": """
<div class="card"><h2>Quickstart</h2>
<div class="steps">
<li>Prepare the checkpoint from HF weights (Llama-family, split-RoPE):
""" + cmd_ps(["tools\\ncs2\\.venv\\Scripts\\python.exe tools\\ncs2\\decoder_checkpoint.py <hf-dir> D:\\models\\verify-2026\\SmolLM2-135M.ckpt --revision <sha>"]) + """</li>
<li>Run the shim (teacher-forced parity + per-token timing):
""" + cmd_ps(["tools\\ncs2\\.venv\\Scripts\\python.exe tools\\ncs2\\shim_two_graph.py D:\\models\\verify-2026\\SmolLM2-135M.ckpt --contexts 24 --steps 8 --split 15"]) + """</li>
</div>
</div>
<div class="card"><h2>Measured so far</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Both 15-layer graphs resident</td><td><span class="num">compile 88–139 s</span> — the single-graph 40+ min compile hang does not apply</td></tr>
<tr><td>Shim throughput (recompute-each-step)</td><td><span class="num">0.94 s/token</span> device</td></tr>
<tr><td>Teacher-forced parity</td><td>in progress — the seam delta localizes the divergence (see campaign)</td></tr>
<tr><td>Layer bisection</td><td>≤16 layers parity cos ≥ 0.988; 24+ OOM at allocation</td></tr>
</table>
<p class="msub">Status: the two-resident-graph mechanism works (compile + run);
the numeric verdict is being closed with teacher-forced per-step parity and
hidden-state seam deltas. Free-running argmax comparison cascades one early
flip into eight wrong steps — it measures nothing about per-step agreement.</p>
</div>
<div class="note"><b>The resident-budget rule.</b> ≈224 MiB FP16 weights is the
total across ALL resident graphs on one ma2480 — not per graph. A 30-layer
135M decoder (~269 MB FP16) exceeds it even split across two graphs; the
hybrid mode puts the overflow layers on the CPU and shuttles activations.
Sharded re-entry across compile/evict cycles is the documented next lane.</div>
""" + evidence((" shim source", "https://github.com/chadstthomas-svg/myriadforge/blob/main/tools/ncs2/shim_two_graph.py"),
               (" campaign matrix", "https://github.com/chadstthomas-svg/myriadforge/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md")) + """
<div class="note"><b>Limitations.</b> Recompute-each-step (no KV cache yet);
Windows-native; FP16 only; the greedy-parity gate is per-step teacher-forced —
end-to-end text quality is a training-lane question, not a property of this
artifact.</div>""",
}


PAGES["object-detection"] = {
    "title": "Object detection (YOLOX)",
    "kicker": "use case · verified on NCS2",
    "h1": "Object detection — YOLOX-Tiny at 96 ms per frame on the NCS2",
    "lead": "<p>The full YOLOX-Tiny detector (5M params) runs on the Myriad X at <span class='num'>96.24 ms</span> per 416×416 frame with cosine ≥ 0.999 vs the same-IR CPU reference — 2.8× faster than the bare-metal bonnet number for the same model family. Boxes and scores decode on the host (deterministic post-processing).</p>",
    "body": "placeholder",
}

PAGES["thermal-reliability"] = {
    "title": "Thermal & reliability testing",
    "kicker": "use case · verified",
    "h1": "Thermal & reliability — find the limits before your deployment does",
    "lead": "<p>The drift-probe + soak methodology measures what the firmware does under sustained load (no thermal sensor is exposed on either generation) and proves stability before you claim it.</p>",
    "body": """
<div class="card"><h2>Quickstart — the drift probe</h2>
""" + cmd_ps(["tools\\ncs1\\.venv\\Scripts\\python.exe tools\\ncs1\\thermal_drift_probe.py",
              "tools\\ncs1\\.venv\\Scripts\\python.exe tools\\ncs1\\thermal_charts.py"]) + """
<p>Three sequential conditions (NCS1 max-dense 20 min, NCS1 MobileNet 15 min,
NCS2 max-dense 20 min), each with cold p50, per-minute p50/p95, zero-compute
gap-floor checkpoints, 5-min idle and recovery. The chart generator renders
docs/thermal-drift.html.</p>
</div>
<div class="card"><h2>What it found</h2>
<table>
<tr><th>Condition</th><th>Result</th></tr>
<tr><td>NCS1 + max-dense (36.7 GFLOPS)</td><td><b>thermal duty cycle at ~min 10</b> — p50 flat 9.98 ms, p95 doubles to 21.4 ms (bimodal ~50% slowed), throughput −24%; gap floor flat (clock-side); 5-min idle restores cold exactly</td></tr>
<tr><td>NCS1 + MobileNetV2 (14.4 GFLOPS)</td><td>no throttle in 15 min (below threshold)</td></tr>
<tr><td>NCS2 + same dense graph</td><td>no throttle — the NCE owns the math; transport-bound at ≈1.7 TFLOPS effective</td></tr>
<tr><td>Bonnet cross-check (65% duty, no heatsink)</td><td>clean at 20 min — threshold sits between 65%-duty sustained and full-dense sustained</td></tr>
</table>
<p class="msub">Detect it from per-frame timing as a p95/p50 split, never a
median shift. Soaks before claims: 38,100 inferences @ 21.14 inf/s zero-failure;
107,104-request decision soak zero-mismatch.</p>
</div>
<div class="card"><h2>Multi-stick</h2>
""" + cmd_ps(["tools\\ncs1\\.venv\\Scripts\\python.exe tools\\ncs1\\multi_stick_probe.py"]) + """
<p>Five conditions across both attached generations. The rule that fell out:
<b>naive round-robin MULTI is worse than the fast stick alone</b> (46.2 vs
66.5 inf/s); fast-device-first at depth 4 = <span class="num">74.2 inf/s
(+12%)</span>; depth 8 recovers regardless of order. Resolve devices by chip
suffix — the MYRIAD.N index flips across rescans.</p>
</div>
""" + evidence((" thermal-drift.html", "https://chadstthomas-svg.github.io/myriadforge/thermal-drift.html"),
               (" measurement JSON", "https://github.com/chadstthomas-svg/myriadforge/blob/main/tools/ncs1/measurements/thermal-drift.json")) + """
<div class="note"><b>Limitations.</b> Single run at room temperature is a
baseline, not a characterization; no watt-meter — energy claims stay
"unknown"; drift is the measured proxy.</div>""",
}


def build_index() -> str:
    return page("index", PAGES["index"]["kicker"], PAGES["index"]["h1"],
                PAGES["index"]["lead"], PAGES["index"]["body"], title="MyriadForge use-case guide")


def build(slug: str) -> str:
    p = PAGES[slug]
    return page(slug, p["kicker"], p["h1"], p["lead"], p["body"], title=p.get("title"))


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for slug in PAGES:
        dest = DEST / slug if slug != "index" else DEST
        dest.mkdir(parents=True, exist_ok=True)
        f = dest / "index.html"
        f.write_text(build(slug) if slug != "index" else build_index(), encoding="utf-8")
        print("wrote", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
