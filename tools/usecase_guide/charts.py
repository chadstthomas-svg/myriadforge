"""Data-driven SVG charts for the guide, drawn from measured JSON in the repo.

Nothing here is hand-plotted: thermal_panel() reads the drift probe's
measurement file, latency_meter() draws the numbers the use-case pages quote.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

MONO = "'IBM Plex Mono', ui-monospace, monospace"
SANS = "'Instrument Sans', Arial, sans-serif"
INK, RED, BLUE, GREY, MUTED = "#171717", "#f53003", "#2563eb", "#a3a3a3", "#525252"


def _text(x, y, content, size, fill, family=MONO, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-family="{family}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{extra}>{content}</text>')


def thermal_panel(path: Path, condition: str = "ncs1-dense") -> str:
    """Per-minute p50 / p95 for one drift-probe condition, as a dark panel.

    Reads tools/ncs1/measurements/thermal-drift.json (schema
    myriadforge.thermal-drift/1) and draws every full minute it recorded.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cond = data["conditions"][condition]
    minutes = [m for m in cond["per_minute"] if m["n"] > 100]
    lo, hi = 8.0, 24.0
    width, height = 1280, 540
    left, right, top, bottom = 104, 72, 150, 150
    plot_w, plot_h = width - left - right, height - top - bottom
    n = len(minutes)

    def x(i: int) -> float:
        return left + plot_w * i / (n - 1)

    def y(ms: float) -> float:
        return top + plot_h * (1 - (ms - lo) / (hi - lo))

    first = minutes[0]["minute"]
    onset = next((m["minute"] for m in minutes if m["p95_ms"] > 1.6 * m["p50_ms"]), None)
    total = cond["total_inferences"]
    out = [_text(left, 74, f"NCS1 · max-dense load", 22, "#fff", SANS, weight=500),
           _text(left, 100, f"per-minute p50 / p95 · {cond['minutes']} minutes · {total:,} inferences", 13, GREY)]

    # legend
    lx = width - right - 132
    out.append(f'<line x1="{lx}" y1="70" x2="{lx + 26}" y2="70" stroke="#fff" stroke-width="2.5"/>')
    out.append(_text(lx + 34, 74, "p50", 13, GREY))
    out.append(f'<line x1="{lx + 72}" y1="70" x2="{lx + 98}" y2="70" stroke="{RED}" stroke-width="2.5"/>')
    out.append(_text(lx + 106, 74, "p95", 13, GREY))

    for tick in (10, 15, 20):
        out.append(f'<line x1="{left}" y1="{y(tick):.1f}" x2="{width - right}" y2="{y(tick):.1f}" stroke="#fff" stroke-opacity=".1"/>')
        out.append(_text(left - 16, y(tick) + 4.5, f"{tick} ms", 13, GREY, anchor="end"))
    out.append(f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#fff" stroke-opacity=".22"/>')
    for tick in range(first, first + n, 5):
        out.append(_text(x(tick - first), height - bottom + 28, f"{tick}", 13, GREY, anchor="middle"))
    out.append(_text(width - right + 14, height - bottom + 28, "min", 13, GREY))

    # throughput bars (inferences per minute), then the latency series
    peak = max(m["n"] for m in minutes)
    for i, m in enumerate(minutes):
        h = plot_h * 0.72 * m["n"] / peak
        hot = onset is not None and m["minute"] >= onset
        fill = RED if hot else "#ffffff"
        opacity = ".26" if hot else ".10"
        out.append(f'<rect x="{x(i) - 11:.1f}" y="{height - bottom - h:.1f}" width="22" height="{h:.1f}" rx="4" fill="{fill}" fill-opacity="{opacity}"/>')

    p50 = [(x(i), y(m["p50_ms"])) for i, m in enumerate(minutes)]
    p95 = [(x(i), y(m["p95_ms"])) for i, m in enumerate(minutes)]
    area = " ".join(f"{px:.1f},{py:.1f}" for px, py in p95 + [(p95[-1][0], height - bottom), (p95[0][0], height - bottom)])
    out.append(f'<polygon points="{area}" fill="{RED}" fill-opacity=".10"/>')
    for series, color in ((p50, "#fff"), (p95, RED)):
        pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in series)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        out.append("".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{color}" stroke="#1b1b1b" stroke-width="1.5"/>' for px, py in series))

    if onset is not None:
        ox = x(onset - first)
        out.append(f'<line x1="{ox:.1f}" y1="{top - 62}" x2="{ox:.1f}" y2="{height - bottom}" stroke="{RED}" stroke-width="1.4" stroke-dasharray="4 6"/>')
        out.append(_text(ox + 16, top - 52, f"minute {onset} · duty cycle engages", 14, "#fff"))
        out.append(_text(ox + 16, top - 30, "p95 doubles · p50 flat · throughput drops", 13, GREY))
        # the published figure: final full minute against the first
        drop = 100 * (1 - minutes[-1]["n"] / minutes[0]["n"])
        out.append(_text(ox + 16, top - 8, f"throughput {drop:.0f}% by the final minute", 13, RED))
    return (f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid slice" '
            f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">' + "".join(out) + "</svg>")


def thermal_facts(path: Path, condition: str = "ncs1-dense") -> dict:
    """The headline numbers the research panel quotes, read from the same file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cond = data["conditions"][condition]
    minutes = [m for m in cond["per_minute"] if m["n"] > 100]
    onset = next(m["minute"] for m in minutes if m["p95_ms"] > 1.6 * m["p50_ms"])
    return {"onset": onset, "minutes": cond["minutes"],
            "ratio": minutes[-1]["p95_ms"] / minutes[0]["p95_ms"],
            "drop": 100 * (1 - minutes[-1]["n"] / minutes[0]["n"])}


def latency_meter(rows: list[tuple[str, float, str]], color: str) -> str:
    """Horizontal bars, one per workload: (label, value, value label)."""
    peak = max(value for _, value, _ in rows)
    items = "".join(
        f'<div class="meter-row"><span class="meter-label">{escape(label)}</span>'
        f'<span class="meter-track"><span class="meter-bar" style="width:{100 * value / peak:.1f}%"></span></span>'
        f'<span class="meter-value">{escape(text)}</span></div>'
        for label, value, text in rows)
    return (f'<div class="meter" style="--bar:{color}" role="img" '
            f'aria-label="Latency per workload in milliseconds">{items}</div>')
