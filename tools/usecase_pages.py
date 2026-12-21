"""Generate the MyriadForge site: the use-case guide and its pages.

The guide home is the site's landing page (docs/index.html); one self-contained
page per use case lives under docs/use-cases/, and the old guide URL
(docs/use-cases/index.html) forwards to the landing. docs/enterprise/index.html
renders the readiness assessment (tools/usecase_guide/readiness.py): scores,
options, gaps and the build-out backlog. Markup follows the design
language of the laravel.com capture (21st.dev sections 01-12). Content lives in
tools/usecase_guide/cases.py; markup, styles and artwork live beside it.

    python tools/usecase_pages.py

The build fails (exit 1) when a page uses a class no stylesheet defines, when
a tab points at a panel that does not exist, or when a relative link has no
target on disk — the checks a string-grep "verification" cannot make. Every
command shown is the exact invocation used in the December sessions; numbers
are measured (docs/shave/VERIFY_2026_CAMPAIGN.md and the linked evidence),
not projected.
"""
from __future__ import annotations

import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "usecase_guide"))

import cases  # noqa: E402
import charts  # noqa: E402
import iso  # noqa: E402
import readiness  # noqa: E402
import render  # noqa: E402

DOCS = HERE.parent / "docs"
DEST = DOCS / "use-cases"
GUIDE = HERE / "usecase_guide"
THERMAL = HERE / "ncs1" / "measurements" / "thermal-drift.json"
GH = render.GH
SITE = "https://chadstthomas-svg.github.io/myriadforge/"
esc = render.esc

# ------------------------------------------------------------ home content --
FEATURES: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("Audio", [
        ("whisper-verify.ps1", "ps",
         "# verify the whisper-tiny encoder: memory gate + compile + cosine vs same-IR CPU\n"
         f"{cases.NCS2} tools\\ncs2\\verify_2026.py out\\whisper-15s-lowered.onnx "
         "--name whisper-15s-reexport-check --compare cosine"),
        ("vad-eval.ps1", "ps",
         cases.LAB +
         "& \"$lane/.venv/Scripts/python.exe\" \"$lab/eval_vad.py\" \"$lab/bundles/vad\" `\n"
         "  --toolchain $lane --sweep"),
    ]),
    ("Vision", [
        ("vision-gate.ps1", "ps", "uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad"),
        ("yolox.ps1", "ps",
         "# the full YOLOX-Tiny detector on the NCS2; boxes decode on the host\n"
         f"{cases.NCS2} tools\\vision\\yolox_decode.py --device"),
        ("forms.ps1", "ps",
         "# four control points from one form image\n"
         f"{cases.LAB}{cases.DATA}"
         "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/forms\" `\n"
         "  --toolchain $lane --image \"$data/forms/form-0.png\""),
    ]),
    ("Voice", [
        ("voicetools.ps1", "ps",
         cases.LAB +
         "& \"$lane/.venv/Scripts/python.exe\" \"$lab/eval_voicetools.py\" \"$lab/bundles/voicetools\" `\n"
         "  --toolchain $lane --rule utterance --run-dir results/voicetools"),
        ("cueball.ps1", "ps",
         "# from the unpacked CueBall v0.2 package directory\n"
         "$toolchain = 'C:/path/to/myriadforge/tools/ncs1'\n"
         "$python = Join-Path $toolchain '.venv/Scripts/python.exe'\n"
         "& $python cueball_voice.py --bundle model --backend myriad --toolchain $toolchain `\n"
         "  --espeak-dir 'C:/path/to/espeakng_loader' --out cueball.wav `\n"
         "  --text 'The cooling fan needs a replacement.'"),
        ("voice-commands.ps1", "ps",
         "# one one-second clip, one of eight words\n"
         f"{cases.LAB}{cases.DATA}"
         "$clip = \"$data/cache/mini_speech_commands/mini_speech_commands/yes/004ae714_nohash_0.wav\"\n"
         "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/voice\" `\n"
         "  --toolchain $lane --wav $clip"),
    ]),
    ("Language", [
        ("intent.ps1", "ps",
         cases.LAB +
         "& \"$lane/.venv/Scripts/python.exe\" \"$lab/device.py\" \"$lab/bundles/intent\" `\n"
         "  --toolchain $lane --text \"what will the weather be tomorrow\""),
        ("embedder.ps1", "ps",
         "# $scratch holds the pinned inputs listed in docs/NCS2_STATIC_EMBEDDER.md\n"
         "$env:PYTHONPATH = \"$PWD/src;$scratch/py\"\n"
         f"{cases.NCS2} -m apps.static_embedder \"$scratch/tokenizer.json\" \"$scratch/base1024-fp16.npy\" `\n"
         "  \"Find the service procedure for a brake rotor\" `\n"
         "  --backend myriad --lexical-weights \"$scratch/scifact-lexical4096.npy\""),
    ]),
    ("Decisions", [
        ("railshot.ps1", "ps",
         '@"\n{"stream_id":"case-42","seq":1,"append":"Duplicate charge. "}\n'
         '{"stream_id":"case-42","seq":2,"append":"Review authorized."}\n'
         '"@ | python -m apps.railshot --db results/railshot.sqlite3'),
        ("magiceightball.ps1", "ps",
         "$b = 'labs\\shave_models\\boolean'\n"
         f"& {cases.NCS1} $b\\runtime.py $b\\bundles\\magiceightball.m8b "
         "--release-stick ncs1 --text 'package missing. review authorized.'"),
        ("racklab.ps1", "ps",
         "# the Rack Lab service-intake preview (CPU)\n"
         "myriadforge racklab demo"),
    ]),
    ("Search", [
        ("knn.ps1", "ps",
         "# 10k x 256 FP16 table on the NCS1, batch 32 - the measured lane\n"
         f"{cases.NCS1} -m apps.knn_engine.engine --n 10000 --device myriad"),
        ("capacity.ps1", "ps", "# arithmetic against the roadmap's original ~1 GB envelope\n"
         f"{cases.NCS1} -m apps.knn_engine.capacity --n 50000 --dim 256"),
    ]),
    ("MCP", [
        ("serve.ps1", "ps",
         "uv run --no-sync myriadforge-unsloth-mcp --transport streamable-http --host 127.0.0.1 --port 8765"),
        ("install.ps1", "ps", f"{cases.NCS1} -m pip install sentencepiece==0.1.99\nuv sync --extra unsloth"),
    ]),
    ("Serving", [
        ("stick-service.ps1", "ps", "uv run myriadforge-serve --host 127.0.0.1 --port 8766 --strict-concurrency"),
        ("response.json", "json",
         "{\n  \"ok\": true,\n  \"placement\": \"cpu\",\n  \"lane\": \"ncs1\",\n  \"engine\": \"onnxruntime\",\n"
         "  \"decision\": { \"result\": { \"answers\": { \"may_route\": true },\n"
         "    \"category\": \"delivery\", \"action\": \"review_delivery\" } }\n}"),
    ]),
    ("Reliability", [
        ("drift-probe.ps1", "ps", f"{cases.NCS1} tools\\ncs1\\thermal_drift_probe.py"),
        ("yolox-soak.ps1", "ps", f"{cases.NCS2} tools\\ncs2\\yolox_soak.py"),
    ]),
]

SETUP_FILES = [
    ("1-driver.ps1", "ps",
     "# self-elevating, once; the WinUSB INF covers both generations\n"
     "powershell -ExecutionPolicy Bypass -File tools\\ncs2\\install_driver.ps1"),
    ("2-runtimes.ps1", "ps",
     "# idempotent; extracts the MYRIAD plugin + firmware the PyPI wheels do not ship\n"
     "powershell -ExecutionPolicy Bypass -File tools\\ncs1\\setup_env.ps1\n"
     "powershell -ExecutionPolicy Bypass -File tools\\ncs2\\setup_env.ps1"),
    ("3-env.ps1", "ps", "uv sync"),
    ("4-smoke.ps1", "ps",
     "# the whole chain: devices, a bench, the MVP summary\n"
     "uv run myriadforge devices\n"
     "uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad\n"
     f"{cases.NCS1} tools\\ncs2\\demo_mvp.py --lane ncs1 --device myriad --full"),
]

MODELS = [  # the strip under the hero: models measured on real sticks
    ("whisper-tiny", "NCS2 · 348 ms / 15 s"), ("yolox-tiny", "NCS2 · 96 ms / frame"),
    ("pollen", "NCS1 + NCS2 · 3.5–8.8 ms"), ("MobileNetV2", "NCS1 · vision gate"),
    ("MagicEightBall", "480-byte graph"), ("CueBall Voice", "NCS1 · 63 ms (v0.2)"),
    ("voicetools v2", "NCS1 · 19.2 ms p95"), ("EmbeddingGemma 2", "NCS2 · output projection"),
    ("SmolLM2-135M", "NCS2 · hybrid decode"), ("Intent router", "NCS1 · 3.08 ms p95"),
    ("Static embedder", "NCS2 · 11.7 ms p95"),
]

ROADMAP = [  # designed, not yet demonstrated (or closed since the plan was written)
    ("Mirage vision features (describe / OCR-lite)", "experimental", "format decoded",
     "Vision-forward port to OpenVINO ops — the tower is extracted and the stem compiles on the NCS2 at 21.8 ms; numerics open (cosine 0.9824)"),
    ("BGE embeddings on NCS2", "roadmap", "roadmap", "Dynamic-Reshape surgery on the attention heads"),
    ("Dictation student (asr suite)", "roadmap", "roadmap", "Train the spec'd CTC student against the Whistle teacher"),
    ("functiongemma teacher → tool-call student v3", "roadmap", "roadmap",
     "Training run — the teacher is 3.9× over the envelope as a direct run; student lane as planned"),
    ("Multi-stick pool (fast-first MULTI)", "verified", "verified at probe level",
     "Serving integration (+12% throughput measured: fast-device-first, depth 4)"),
    ("MobileNet-V5 hybrid offload", "experimental", "stage map measured",
     "Stages 0–2 fit as one 135 MB device graph; stage 3 + projection stay on the CPU"),
]


def _read(name: str) -> str:
    return (GUIDE / name).read_text(encoding="utf-8")


def search_index(site: str) -> list[dict]:
    """`site` is the path to the site root from the page being built."""
    return [{"title": case["title"], "text": case["text"], "group": case["group"],
             "href": f"{site}use-cases/{case['slug']}/", "keywords": case["keywords"]} for case in cases.CASES]


# ------------------------------------------------------------------ home ----
def hero() -> str:
    grid = ('<div class="mobile-grid" aria-hidden="true"><svg width="1200" height="1200"><defs>'
            '<pattern id="mobile-lines" x="-1" y="-1" width="40" height="40" patternUnits="userSpaceOnUse">'
            '<path d="M40 0H0V40" fill="transparent" stroke="currentColor" stroke-width="1"/></pattern></defs>'
            '<rect width="100%" height="100%" fill="url(#mobile-lines)"/></svg></div>')
    return (
        f'<section class="hero" aria-labelledby="hero-heading">{grid}'
        f'<div class="container"><div class="copy"><h1 id="hero-heading">What the discontinued sticks can still do.</h1>'
        f'<p>MyriadForge revives Intel&rsquo;s Neural Compute Sticks on real silicon. {len(cases.CASES)} use cases, '
        f'each with the exact setup, the exact commands, and the measured numbers.</p>'
        f'<div class="actions">{render.button("Browse the use cases", "#use-cases", "primary")}'
        f'{render.button("Read the research notes", f"{GH}/blob/main/docs/shave/README.md", "secondary", icon="diagonal", external=True)}'
        f"</div></div></div>"
        f'<div class="artwork">{iso.hero_svg()}</div></section>'
    )


def strip() -> str:
    cells = "".join(f'<li class="model-cell"><b>{esc(name)}</b><small>{esc(note)}</small></li>' for name, note in MODELS)
    tracks = "".join(f'<ul class="model-list"{attr}>{cells}</ul>' for attr in ("", ' aria-hidden="true"'))
    return (
        f'<section class="strip" aria-label="Models measured on the sticks"><div class="gutter"></div>'
        f'<div class="strip-content"><div class="strip-row"><p class="strip-caption">Models that run on real sticks today</p>'
        f'<div class="strip-window"><div class="tracks">{tracks}</div>'
        f'<div class="edge-fade" aria-hidden="true"></div></div></div>'
        f'<i class="corner-marker" aria-hidden="true"></i></div></section>'
    )


def statement() -> str:
    states = [{"word": "43×", "caption": "NCS2 · Myriad X — 348 ms per 15 s window"},
              {"word": "2.2×", "caption": "NCS1 · Myriad 2 — 6.8 s per 15 s window, first shot"}]
    payload = json.dumps(states, ensure_ascii=False)
    return (
        f'<section class="statement"><div class="section-container"><div class="copy">'
        f'<h2>A whisper encoder at <span class="word-mask"><span class="word-width" data-word-width style="width:auto">'
        f'<span class="word" data-word>43×</span></span></span>'
        f'<button type="button" class="stick-toggle is-enabled" aria-pressed="true" '
        f'aria-label="Switch between the NCS2 and the NCS1 result" data-toggle-word=\'{payload}\'><span class="toggle-knob"></span></button>'
        f'<br class="mobile-break"/>real-time</h2><p class="caption" data-caption>{states[0]["caption"]}</p></div>'
        f"{render.corners()}</div></section>"
    )


def features_section() -> str:
    return render.row(
        "Use cases", "A field guide for builders",
        "Intel discontinued the Neural Compute Sticks; the silicon still does useful work. Each use case "
        "below is a recipe you can run today — the sticks do the inference, the host only wakes when told to.",
        render.tabbed_editor(FEATURES, "fx", "Use-case categories"),
        bullets=[f"{len(cases.CASES)} use cases, each with exact commands",
                 "Numbers measured on real NCS1 and NCS2 silicon",
                 "The failure catalog is published — the negatives too",
                 "One pinned runtime per stick generation"],
        explore_links=[("Browse all use cases", "#use-cases", False)], anchor="features")


def setup_section() -> str:
    return render.row(
        "Setup", "Up and running in four steps",
        ["Each lane pins the last OpenVINO that supports its silicon — <b>2020.3.2</b> for the NCS1 (Python 3.7), "
         "<b>2022.3.1 LTS</b> for the NCS2 (Python 3.10). Both setup scripts are idempotent.",
         "You need a stick on a USB port with ~500 mA available (Windows enumerates them as "
         "<code>Movidius MA2X5X</code> / <code>Movidius MyriadX</code>, USB IDs <code>03E7:2150</code> / "
         "<code>03E7:2485</code>). A powered hub is recommended when both are attached."],
        render.editor(SETUP_FILES, "setup", "Setup steps"),
        bullets=["The WinUSB driver INF covers both generations",
                 "Resolve devices by chip suffix, never by index — the MYRIAD.N order flips",
                 "Smoke-test the whole chain before benchmarking"],
        anchor="setup")


def readiness_marker(slug: str) -> str:
    """The assessment's score for one card, with the assessment as provenance."""
    score = readiness.READINESS[slug]["score"]
    return (f'<span class="readiness" title="{html.escape(readiness.ASSESSMENT, quote=True)}" '
            f'aria-label="Readiness {score} of 5">{score}/5</span>')


def cards_section(site: str) -> str:
    cards = "".join(
        f'<a class="uc-card{" featured" if case.get("featured") else ""}" href="{site}use-cases/{case["slug"]}/">'f'<span class="top"><span class="brand">{esc(case["brand"])}</span><span class="marks">{render.pill(case["status"], case["status"])}{readiness_marker(case["slug"])}</span></span>'
        f'<span class="quote">{case["card"]}</span>'
        f'<span class="foot"><span class="name">{esc(case["title"])}<span class="role">{esc(case["role"])}</span></span>'
        f'<span class="glyph">{render.glyph(case["glyph"])}</span></span></a>'
        for case in cases.CASES)
    return (
        f'<section class="proof" id="use-cases"><div class="backdrop" aria-hidden="true"></div>'
        f'<div class="container">{render.corners()}'
        f"<h2>{len(cases.CASES)} use cases. Measured, not projected.</h2>"
        f'<p class="sub">Verified means reproduced with measured evidence. Experimental means it runs and the numbers '
        f'are still settling. Nothing here is projected.</p>'
        f'<div class="explore-row" style="justify-content:center">'
        f'{render.explore("Enterprise readiness · 2026-12-20 assessment", f"{site}enterprise/index.html", title=readiness.ASSESSMENT)}</div>'
        f'<div class="uc-grid">{cards}</div></div></section>'
    )


def sticks_section() -> str:
    def card(title, text, bullets, link, meter) -> str:
        items = "".join(f"<li>{render.svg('check')}<span>{item}</span></li>" for item in bullets)
        label, href, external = link
        return (f'<article><div class="content"><h3>{esc(title)}</h3><p>{text}</p><ul>{items}</ul>'
                f"{render.explore(label, href, external)}</div>{meter}</article>")

    ncs2 = card(
        "NCS2 · Myriad X — the transformer stick",
        "Sixteen SHAVEs and a neural compute engine. The NCE absorbs the convolutions, so encoder-class graphs "
        "run transport-bound and the SHAVEs stay cool through a 12-minute detection soak.",
        ["Transformer encoders at 43× real-time — whisper-tiny, 348 ms per 15 s",
         "YOLOX-Tiny detection at 96 ms per 416×416 frame",
         "≈224 MiB across all resident graphs — total, not per graph"],
        ("NCS2 notes ↗", f"{GH}/blob/main/docs/NCS2_ROADMAP.md", True),
        charts.latency_meter([("whisper-tiny · 15 s audio", 348, "348 ms"),
                              ("yolox-tiny · 416² frame", 96.24, "96 ms"),
                              ("pollen · wake word", 8.8, "8.8 ms")], "#2563eb"))
    ncs1 = card(
        "NCS1 · Myriad 2 — the always-on stick",
        "Twelve SHAVEs at about a watt. Dense 3×3 convolutions are its sweet spot, tiny decision graphs compile "
        "to hundreds of bytes, and it runs gate-class work for a quarter hour without warming.",
        ["Dense 3×3 convs at 31–50.6 GFLOPS",
         "A 480-byte compiled decision graph with a 131,072-token context",
         "Thermal duty cycle at ~10 min of full-SHAVE load (−24%)"],
        ("NCS1 notes ↗", f"{GH}/blob/main/docs/NCS1_ROADMAP.md", True),
        charts.latency_meter([("CueBall v0.2 · utterance", 63, "63 ms"),
                              ("voicetools v2 · p95", 19.2, "19.2 ms"),
                              ("pollen · wake word", 3.73, "3.73 ms")], "#f53003"))
    return (
        '<section class="sticks-section"><div class="sticks-head"><h2>Two sticks, two jobs.</h2>'
        '<p>Same USB port, different temperaments. Pick by workload, then respect the limits.</p></div>'
        f'<div class="split">{ncs2}{ncs1}</div></section>'
    )


def bench_section() -> str:
    rows = "".join(
        f"<tr><td>{esc(name)}</td><td>{render.pill(kind, status)}</td><td>{esc(closes)}</td></tr>"
        for name, kind, status, closes in ROADMAP)
    return (
        '<section class="bench-section"><div class="bench"><div class="bench-content">'
        f"{render.bracket('On the bench')}<h2>Designed, not yet demonstrated</h2>"
        "<p>The roadmap is published with its closing condition on each row. A row leaves this table when a "
        "preregistered gate passes — or moves to the failure catalog when it does not.</p>"
        '<div class="table-scroll"><table class="table"><thead><tr><th>Use case</th><th>Status</th>'
        f"<th>What closes it</th></tr></thead><tbody>{rows}</tbody></table></div>"
        f'<div class="explore-row">{render.explore("Failure catalog", f"{GH}/blob/main/docs/shave/FAILURES.md", True)}'
        f'{render.explore("Preregistrations", f"{GH}/tree/main/docs/shave", True)}</div>'
        "</div></div></section>"
    )


def research_section(site: str) -> str:
    facts = charts.thermal_facts(THERMAL)
    return (
        '<section class="research-section"><div class="intro-border"><div class="hero-block container">'
        + render.corners() + '<div class="hero-content">' + render.bracket("Research")
        + "<h2>What we learned — including what failed</h2>"
        + "<p>Every claim on this guide traces to a preregistered gate, a frozen eval set or a measured run. "
          "The negative results are published with the same care as the passes — that is the point of the gates.</p>"
        + render.button("Read the failure catalog", f"{GH}/blob/main/docs/shave/FAILURES.md",
                        "secondary", size="sm", icon="diagonal", external=True)
        + "</div></div></div>"
        + '<div class="panel-carousel container"><div class="panel-card">' + charts.thermal_panel(THERMAL)
        + '<div class="panel-shade"><div class="panel-row"><div class="panel-details"><span class="panel-name">Thermal drift</span>'
        + f'<div class="panel-date"><span>NCS1</span><span class="muted">max-dense</span>'
          f'<span>{facts["minutes"]} min</span><span class="muted">soak</span></div></div>'
        + render.button("Open the thermal study", f"{site}thermal-drift.html", "primary", size="sm")
        + "</div></div></div></div></section>"
    )


def cta_section() -> str:
    grid = ('<div class="grid-mask" aria-hidden="true"><div class="grid-plane">'
            '<svg class="grid" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg"><defs>'
            '<pattern id="diagonal-grid" x="-1" y="-1" width="40" height="40" patternUnits="userSpaceOnUse">'
            '<path d="M 40 0 L 0 0 0 40" fill="transparent" stroke="currentColor" stroke-width="1"/></pattern></defs>'
            '<rect width="100%" height="100%" fill="url(#diagonal-grid)"/></svg></div></div>')
    return (
        f'<section class="create-section"><div class="create-container">{grid}{render.corners()}'
        "<h2>Production ended. The silicon didn&rsquo;t. What will you build?</h2>"
        f'<div class="actions">{render.button("Start with the setup", "#setup", "primary", size="sm")}'
        f'{render.button("Star the repository", GH, "secondary", size="sm", icon="diagonal", external=True)}</div>'
        "</div></section>"
    )


_LEGACY = ["models", "live", "industry", "hardware-results"]  # Break Room sections the old root URL linked to
_REDIRECT = ("(function(){var h=location.hash.slice(1);if(%s.indexOf(h)>=0)"
             "location.replace('break-room/index.html#'+h);})();" % json.dumps(_LEGACY))


def build_home(base: str, home: str, script: str) -> str:
    body = "".join((hero(), strip(), statement(), features_section(), setup_section(), cards_section(""),
                    sticks_section(), bench_section(), research_section(""), cta_section()))
    titles = [(case["title"], case["slug"]) for case in cases.CASES]
    return render.document(
        "MyriadForge — use-case guide for the Intel Neural Compute Sticks",
        f"{len(cases.CASES)} measured use cases for the Intel NCS1 and NCS2: exact setup, exact commands, "
        "measured numbers, honest limits.", body, render.nav("", "guide", search_index("")),
        render.footer("", titles), [base, home], _REDIRECT + "\n" + script)


def redirect_page() -> str:
    """The guide's old URL forwards to the landing and carries any #hash with it."""
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f'<title>MyriadForge — use-case guide</title>\n<meta name="robots" content="noindex">\n'
        f'<link rel="canonical" href="{SITE}">\n<meta http-equiv="refresh" content="0; url=../index.html">\n'
        '<script>location.replace("../index.html" + location.hash);</script>\n</head>\n'
        '<body><p>The use-case guide is now the site home: <a href="../index.html">open it here</a>.</p></body>\n'
        '</html>\n'
    )


# ----------------------------------------------------------------- pages ----
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _row(spec: dict, pid: str, anchor: str | None = None) -> str:
    kind = spec["kind"]
    wide = False
    if kind == "code":
        showcase = render.editor(spec["files"], pid, spec["title"])
    elif kind == "table":
        showcase = render.table_panel(f"{_slug(spec['title'])}.md", spec["headers"], spec["rows"], spec["note"])
        # a table with many columns or a lot of text gets the whole row instead of the right-hand column
        wide = (len(spec["headers"]) >= 4 or len(spec["rows"]) >= 5
                or sum(len(str(cell)) for line in spec["rows"] for cell in line) > 360)
    else:
        showcase = '<div class="callouts">' + "".join(
            render.callout(label, html) for label, html in spec["callouts"]) + "</div>"
    return render.row(spec["tag"], spec["title"], spec["text"], showcase, bullets=spec.get("bullets", ()),
                      anchor=anchor, wide=wide)


def _pager(index: int) -> str:
    def side(other: dict | None, label: str, icon: str) -> str:
        if other is None:
            return "<span></span>"
        return (f'<a href="../{other["slug"]}/"><span>{render.svg(icon)}{label}</span>'
                f"<b>{esc(other['title'])}</b></a>")

    return (f'<nav class="pager" aria-label="More use cases">'
            f"{side(cases.CASES[index - 1] if index else None, 'Previous', 'left')}"
            f"{side(cases.CASES[index + 1] if index + 1 < len(cases.CASES) else None, 'Next', 'arrow')}</nav>")


def build_page(index: int, base: str, page_css: str, script: str) -> str:
    case = cases.CASES[index]
    score = readiness.READINESS[case["slug"]]["score"]
    kicker = f"{case['status']} use case · {case['sticks']} · readiness {score}/5"
    first_code = next((i for i, spec in enumerate(case["rows"]) if spec["kind"] == "code"), None)
    hero_block = (
        '<section class="page-hero"><div class="hero-block container">'
        '<div class="backdrop" aria-hidden="true"></div>' + render.corners() + '<div class="hero-content">'
        + render.bracket(kicker, title=f"Readiness {score}/5 — {readiness.ASSESSMENT}")
        + f"<h1>{esc(case['h1'])}</h1><p>{case['lead']}</p>"
        + '<div class="actions">' + render.button("Run it", "#run", "primary", size="sm")
        + render.button("Evidence", "#evidence", "secondary", size="sm", icon="diagonal")
        + "</div></div></div></section>"
    )
    body = (
        hero_block
        + "".join(_row(spec, f"r{i}", anchor="run" if i == first_code else None)
                  for i, spec in enumerate(case["rows"]))
        + render.evidence_row(case["evidence"]) + _pager(index)
    )
    titles = [(c["title"], c["slug"]) for c in cases.CASES]
    # <title> and the meta description take plain text: strip the lead's markup, then decode entities
    plain = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s))  # noqa: E731
    description = plain(case["lead"])
    return render.document(plain(case["h1"]), description, body,
                           render.nav("../../", "guide", search_index("../../")),
                           render.footer("../../", titles), [base, page_css], script)


# ----------------------------------------------------------- enterprise ----
# docs/enterprise/index.html — the readiness assessment as a page. Scores are
# the assessment's judgements and are labelled as such wherever they appear;
# the measured numbers they sit beside stay untouched.
_KIND_META = {
    "code": ("Code", "Repo work, buildable and checkable from the checkout alone — no stick time booked."),
    "docs": ("Docs", "Published notes an evaluator can read before deployment; every number in them "
                     "traces to committed evidence."),
    "device": ("Device", "Runs on real silicon. Each item needs a preregistered run — the gate fixed "
                         "in advance, the result recorded as measured."),
}


def enterprise_hero() -> str:
    lead = (
        f"Readiness and potential scores are the judgement of the {readiness.ASSESSMENT}, weighed "
        f"against committed evidence — not new measurements. The table below places all "
        f"{len(cases.CASES)} use cases at their cheapest measured footprint, names the first build "
        "item that raises each score, and lays out the full build-out backlog.")
    return (
        '<section class="page-hero"><div class="hero-block container">'
        '<div class="backdrop" aria-hidden="true"></div>' + render.corners() + '<div class="hero-content">'
        + render.bracket("enterprise readiness · 2026-12-20", title=readiness.ASSESSMENT)
        + "<h1>Enterprise readiness.</h1><p>" + lead + "</p>"
        + '<div class="actions">' + render.button("Readiness table", "#readiness", "primary", size="sm")
        + render.button("Build-out backlog", "#backlog", "secondary", size="sm", icon="diagonal")
        + "</div></div></div></section>"
    )


def readiness_section(by_slug: dict[str, dict]) -> str:
    rows = []
    for slug, entry in readiness.READINESS.items():
        kind, item, _closes = readiness.BUILD_ITEMS[slug][0]
        rows.append([
            f'<a href="../use-cases/{slug}/">{esc(by_slug[slug]["title"])}</a>',
            render.num(f"{entry['score']}/5"),
            esc(entry["option"]),
            f'{render.pill("roadmap", kind)}<p>{esc(item)}</p>',
        ])
    table = render.table_panel(
        "readiness.md", ["Use case", "Readiness", "Cheapest measured option", "First build item"], rows,
        note=f"Readiness is the {readiness.ASSESSMENT}'s judgement from the committed evidence — not a "
             "measurement. The numbers inside each option line are measured; the score weighing them is not.")
    return render.row(
        "Assessment", "Eighteen use cases, placed and scored",
        "The cheapest footprint the committed evidence supports for each case, and the first build item "
        "the assessment says would raise its score. Each use case links to its full measured page.",
        table, anchor="readiness", wide=True)


def potential_section() -> str:
    rows = []
    for name, kind, status, _closes in ROADMAP:
        entry = readiness.ROADMAP_POTENTIAL[name]
        rows.append([esc(name), render.pill(kind, status),
                     render.num(f"{entry['potential']}/5"), esc(entry["angle"])])
    table = render.table_panel(
        "potential.md", ["Roadmap row", "Status", "Potential", "The angle"], rows,
        note=f"Potential is the {readiness.ASSESSMENT}'s judgement — the headroom each row holds if its "
             "closing condition passes. A row leaves the bench when a preregistered gate passes.")
    return render.row(
        "Potential", f"The {len(ROADMAP)} roadmap rows, scored",
        "The bench table's rows with the assessment's potential score and the angle each one takes. "
        "Statuses and closing conditions are the roadmap's own; the score is the assessment's judgement.",
        table, anchor="potential", wide=True)


def limits_section() -> str:
    callouts = "".join(render.callout(esc(title), esc(text)) for title, text in readiness.CROSS_CUTTING)
    return render.row(
        "Shared limits", "What every stick deployment shares",
        "Four constraints cut across all use cases. The case pages name the case-specific gaps; these "
        "are the ones an enterprise plan budgets for up front.",
        '<div class="callouts">' + callouts + "</div>", anchor="limits")


def backlog_sections(by_slug: dict[str, dict]) -> str:
    entries = [(kind, by_slug[slug]["title"], item, closes)
               for slug, items in readiness.BUILD_ITEMS.items() for kind, item, closes in items]
    entries += [(kind, name, item, closes)
                for name, items in readiness.ROADMAP_BUILD_ITEMS.items() for kind, item, closes in items]
    out = []
    for order, (kind, (label, blurb)) in enumerate(_KIND_META.items()):
        group = [entry for entry in entries if entry[0] == kind]
        rows = []
        for _kind, source, item, closes in group:
            cell = f"<p>{esc(item)}</p>"
            if kind == "device":
                cell += render.pill("roadmap", "needs a preregistered run")
            rows.append([esc(source), cell, esc(closes)])
        note = (f"{len(group)} runs — each carries its preregistered pass/fail gate and books no claim "
                "until it has run." if kind == "device" else f"{len(group)} items.")
        table = render.table_panel(f"backlog-{kind}.md", ["Case", "Build item", "What it closes"], rows, note=note)
        out.append(render.row("Build-out", f"{label} — {len(group)} items", blurb, table,
                              anchor="backlog" if not order else None, wide=True))
    return "".join(out)


def provenance_section(site: str) -> str:
    items = [("Assessment data and specs (readiness.py)", f"{GH}/blob/main/tools/usecase_guide/readiness.py"),
             ("Verify-2026 campaign", f"{GH}/blob/main/docs/shave/VERIFY_2026_CAMPAIGN.md"),
             ("Failure catalog", f"{GH}/blob/main/docs/shave/FAILURES.md"),
             ("The measured use-case pages", f"{site}index.html")]
    listing = "\n".join(f"{label}  <{href}>" for label, href in items)
    return render.row(
        "Provenance", "Where the scores come from",
        [f"Every score, gap and build item on this page comes from the {readiness.ASSESSMENT}; the "
         "committed files its evidence names are listed on each use case's own page.",
         "Readiness and potential are that assessment's judgements. The measurements they weigh live in "
         "the case pages' evidence rows — nothing here re-states a measurement."],
        f'<div class="panel-frame"><div class="panel"><div class="panel-bar">{iso.mark_svg()}provenance</div>'
        f'<div class="code-panel"><pre tabindex="0"><code>{render.highlight(listing, "text")}</code></pre></div></div></div>',
        explore_links=[(label, href, href.startswith("http")) for label, href in items],
        anchor="provenance", calm=True)


def build_enterprise(base: str, page_css: str, script: str) -> str:
    by_slug = {case["slug"]: case for case in cases.CASES}
    body = (enterprise_hero(), readiness_section(by_slug), potential_section(), limits_section(),
            backlog_sections(by_slug), provenance_section("../"))
    titles = [(case["title"], case["slug"]) for case in cases.CASES]
    description = (f"Enterprise readiness for all {len(cases.CASES)} MyriadForge use cases: scores, the "
                   "cheapest measured placement per case, the shared limits, and the build-out backlog.")
    return render.document("MyriadForge — enterprise readiness", description, "".join(body),
                           render.nav("../", "enterprise", search_index("../")),
                           render.footer("../", titles), [base, page_css], script)


# --------------------------------------------------------------- checks -----
_JS_ONLY = {"selection", "copied", "shown", "selected", "result-group", "search-empty"}
# Names the reference styles only inside one section: a bare rule for them is a bug.
_GUARDED = {"copy": ("hero", "statement")}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _ClassUses(HTMLParser):
    """Every element's classes together with its ancestor chain."""

    def __init__(self) -> None:
        super().__init__()
        self._open: list[tuple[str, list[str]]] = []
        self.uses: list[tuple[str, list[str], list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = (dict(attrs).get("class") or "").split()
        self.uses.append((tag, classes, [c for _, group in self._open for c in group]))
        if tag not in _VOID:
            self._open.append((tag, classes))

    def handle_endtag(self, tag: str) -> None:
        while self._open:
            open_tag, _ = self._open.pop()
            if open_tag == tag:
                break


def audit(dest: Path, page: str, css: str | None) -> tuple[list[str], set[str]]:
    """Undefined classes, dangling tab targets, broken relative links.

    `dest` is the file the page will be written to; links resolve from its
    directory. Returns the problems plus the set of styled classes the page
    never uses (empty when `css` is None — a page with no stylesheet of its own),
    so main() can report a dead rule only when no page uses it.
    """
    label = dest.relative_to(DOCS).as_posix()
    problems: list[str] = []
    if css is None:
        defined: set[str] = set()
    else:
        defined = set(re.findall(r"\.([A-Za-z_][\w-]*)", re.sub(r"/\*.*?\*/", "", css, flags=re.S)))
        used: set[str] = set()
        for attr in re.findall(r'class="([^"]*)"', page):
            used.update(attr.split())
        undefined = sorted(c for c in used - defined if c not in _JS_ONLY and not c.startswith("tk-"))
        if undefined:
            problems.append(f"{label}: classes used but not styled: {undefined}")
        parser = _ClassUses()
        parser.feed(page)
        for tag, classes, ancestors in parser.uses:
            for name in classes:
                if name in _GUARDED and not any(allowed in ancestors for allowed in _GUARDED[name]):
                    problems.append(f"{label}: class {name!r} used outside {' / '.join(_GUARDED[name])} on <{tag}>")
        ids = re.findall(r'\bid="([^"]+)"', page)
        dangling = sorted({t for t in re.findall(r'data-panel="([^"]+)"', page) if t not in ids})
        if dangling:
            problems.append(f"{label}: tabs point at missing panels: {dangling}")
        if len(ids) != len(set(ids)):
            problems.append(f"{label}: duplicate ids")
    here = dest.parent
    for href in re.findall(r'href="([^"]+)"', page):
        if href.startswith(("#", "http", "mailto:", "data:")):
            continue
        target = here / href.split("#")[0]
        if not target.exists():
            problems.append(f"{label}: broken link {href}")
    return problems, defined - used if css is not None else set()


def main() -> int:
    base, home, page_css, script = (_read("base.css"), _read("home.css"), _read("page.css"), _read("guide.js"))
    DEST.mkdir(parents=True, exist_ok=True)
    # the readiness data must cover exactly the published cases and bench rows
    slugs = {case["slug"] for case in cases.CASES}
    bench = {name for name, *_ in ROADMAP}
    if slugs != set(readiness.READINESS) or slugs != set(readiness.BUILD_ITEMS):
        print("FAIL readiness data does not match the published use cases")
        return 1
    if bench != set(readiness.ROADMAP_POTENTIAL) or bench != set(readiness.ROADMAP_BUILD_ITEMS):
        print("FAIL roadmap data does not match the bench rows")
        return 1
    # the guide home is the site's landing page; /use-cases/ forwards to it so earlier links keep working
    builds: list[tuple[Path, str, str | None]] = [
        (DOCS / "index.html", build_home(base, home, script), base + home),
        (DEST / "index.html", redirect_page(), None),
        (DOCS / "enterprise" / "index.html", build_enterprise(base, page_css, script), base + page_css)]
    builds += [(DEST / f"{case['slug']}/index.html", build_page(i, base, page_css, script), base + page_css)
               for i, case in enumerate(cases.CASES)]
    problems: list[str] = []
    unused: set[str] | None = None
    for dest, page, _ in builds:  # write everything before auditing links between pages
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page, encoding="utf-8")
    for dest, page, css in builds:
        found, never_used = audit(dest, page, css)
        problems += found
        if css is not None:  # the forwarding stub has no classes to compare against
            unused = never_used if unused is None else unused & never_used
        print(f"wrote {dest.relative_to(DOCS).as_posix()}  ({len(page) // 1024} KB)")
    dead = sorted((unused or set()) - _JS_ONLY)
    if dead:
        problems.append(f"all pages: styled but never used: {dead}")
    for problem in problems:
        print("FAIL", problem)
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
