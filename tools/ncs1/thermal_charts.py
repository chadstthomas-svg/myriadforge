"""Render the thermal drift study as a self-contained SVG chart page.

Reads results/thermal_drift_probe.json and emits docs/thermal-drift.html in
the MyriadForge Pages style (soft palette, glass cards) with hand-computed
inline SVG — no chart libraries, no JS dependencies, crisp at any DPI.
Partial data renders gracefully: conditions that have not landed yet show a
"soaking" placeholder, so the generator can be re-run as the probe progresses.

Usage (any python with the JSON available):
  python thermal_charts.py            # reads ../results, writes docs/thermal-drift.html
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "thermal_drift_probe.json"
DEST = HERE.parents[1] / "docs" / "thermal-drift.html"

ACCENT = "#8b7cf6"      # p50 line (lavender)
ACCENT2 = "#2bbd8e"     # gap floor (mint)
ACCENT3 = "#f472b6"     # p95 line (pink)
INK = "#37324f"
MUTED = "#6c6685"
FAINT = "#9a93b3"
GRID = "rgba(140,120,200,.14)"

COND_TITLES = {
    "ncs1-dense": ("NCS1 · Myriad 2 (MA2450) — max-dense graph", "36.7 GFLOPS sustained, all-SHAVE utilization; 20-minute soak"),
    "ncs1-mobilenet": ("NCS1 · Myriad 2 (MA2450) — MobileNetV2-7", "14.4 GFLOPS mixed depthwise/1×1 structure; 15-minute soak"),
    "ncs2-dense": ("NCS2 · Myriad X (MA2480) — max-dense graph", "same d2-dense-small graph on the second generation; 20-minute soak"),
}

MIN_N = 100  # per-minute buckets below this are partial tails — dropped from lines


def derived(cond: dict) -> dict:
    mins = [m for m in cond.get("per_minute", []) if m["n"] >= MIN_N]
    if not mins:
        return {}
    steady = statistics.median(m["p50_ms"] for m in mins[:9])
    onset = next((m["minute"] for m in mins if m["p95_ms"] > 1.3 * steady), None)
    late_rows = [m["p95_ms"] for m in mins if onset is not None and m["minute"] >= onset]
    late_p95 = statistics.median(late_rows) if late_rows else None
    first_n, last_n = mins[0]["n"], mins[-1]["n"]
    return {
        "steady_p50": steady,
        "late_p95": late_p95,
        "onset": onset,
        "throughput_delta": (last_n - first_n) / first_n,
        "late_fraction": round((first_n / last_n - 1) * steady / max(late_p95 - steady, 1e-9), 2)
                         if late_p95 is not None and last_n < first_n else 0.0,
    }


def svg_lat_chart(cond: dict, W=980, H=340) -> str:
    mins = [m for m in cond.get("per_minute", []) if m["n"] >= MIN_N]
    gaps = cond.get("gap_checkpoints", [])
    if not mins:
        return ""
    L, R, T, B = 58, 20, 16, 44
    pw, ph = W - L - R, H - T - B
    ymax = max(max(m["p95_ms"] for m in mins), max((g["gap_p50_ms"] for g in gaps), default=0)) * 1.12
    xmax = max(m["minute"] for m in mins)
    xs = lambda t: L + (t / xmax) * pw
    ys = lambda v: T + ph - (v / ymax) * ph

    def grid() -> str:
        step = 5 if ymax <= 30 else 10
        out = []
        v = 0
        while v <= ymax:
            y = ys(v)
            out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
                       f'<text x="{L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{v:g}</text>')
            v += step
        return "".join(out)

    def line(points, color, dash="", width=2.4) -> str:  # retained for future overlays
        return ""

    # p50 polyline
    width = 2.4
    p50_pts = " ".join(f"{xs(m['minute']):.1f},{ys(m['p50_ms']):.1f}" for m in mins)
    p95_pts = " ".join(f"{xs(m['minute']):.1f},{ys(m['p95_ms']):.1f}" for m in mins)
    band_pts = " ".join(f"{xs(m['minute']):.1f},{ys(m['p95_ms']):.1f}" for m in mins) + " " + \
               " ".join(f"{xs(m['minute']):.1f},{ys(m['p50_ms']):.1f}" for m in reversed(mins))
    gap_pts = " ".join(f"{xs(g['t_min']):.1f},{ys(g['gap_p50_ms']):.1f}" for g in gaps)
    gap_dots = "".join(
        f'<circle cx="{xs(g["t_min"]):.1f}" cy="{ys(g["gap_p50_ms"]):.1f}" r="4.5" fill="{ACCENT2}" stroke="#fff" stroke-width="1.6">'
        f'<title>gap floor {g["gap_p50_ms"]} ms @ t+{g["t_min"]} min</title></circle>'
        for g in gaps)
    p50_dots = "".join(
        f'<circle cx="{xs(m["minute"]):.1f}" cy="{ys(m["p50_ms"]):.1f}" r="2.6" fill="{ACCENT}">'
        f'<title>min {m["minute"]}: p50 {m["p50_ms"]} ms (n={m["n"]})</title></circle>'
        for m in mins)
    p95_dots = "".join(
        f'<circle cx="{xs(m["minute"]):.1f}" cy="{ys(m["p95_ms"]):.1f}" r="2.6" fill="{ACCENT3}">'
        f'<title>min {m["minute"]}: p95 {m["p95_ms"]} ms</title></circle>'
        for m in mins)
    xticks = "".join(
        f'<text x="{xs(m):.1f}" y="{H-B+18}" text-anchor="middle" font-size="11" fill="{MUTED}">{m}</text>'
        for m in range(0, xmax + 1, max(2, xmax // 10)))

    d = derived(cond)
    onset_note = ""
    if d.get("onset") is not None:
        ox = xs(d["onset"])
        onset_note = (f'<line x1="{ox:.1f}" y1="{T}" x2="{ox:.1f}" y2="{T+ph}" stroke="{ACCENT3}" '
                      f'stroke-width="1.2" stroke-dasharray="5 4" opacity=".7"/>'
                      f'<text x="{ox+6:.1f}" y="{T+14}" font-size="11.5" fill="{ACCENT3}" font-weight="600">'
                      f'duty-cycle onset ≈ min {d["onset"]}</text>')

    return f'''<svg viewBox="0 0 {W} {H}" role="img" font-family="Inter,sans-serif">
  {grid()}
  <polygon points="{band_pts}" fill="{ACCENT}" opacity=".10"/>
  <polyline points="{p95_pts}" fill="none" stroke="{ACCENT3}" stroke-width="{width}" stroke-linejoin="round"/>
  <polyline points="{p50_pts}" fill="none" stroke="{ACCENT}" stroke-width="{width}" stroke-linejoin="round"/>
  {gap_dots}{p50_dots}{p95_dots}{onset_note}
  <text x="{L-8}" y="{T-3}" text-anchor="end" font-size="11" fill="{MUTED}">ms</text>
  {xticks}
  <text x="{(L+W-R)/2:.0f}" y="{H-6}" text-anchor="middle" font-size="11.5" fill="{MUTED}">soak minute</text>
</svg>'''


def svg_tput_chart(cond: dict, W=980, H=250) -> str:
    mins = [m for m in cond.get("per_minute", []) if m["n"] >= MIN_N]
    if not mins:
        return ""
    L, R, T, B = 58, 20, 16, 44
    pw, ph = W - L - R, H - T - B
    ymax = max(m["n"] for m in mins) * 1.12
    xmax = max(m["minute"] for m in mins)
    xs = lambda t: L + (t / xmax) * pw
    ys = lambda v: T + ph - (v / ymax) * ph
    pts = " ".join(f"{xs(m['minute']):.1f},{ys(m['n']):.1f}" for m in mins)
    area = pts + f" {xs(mins[-1]['minute']):.1f},{ys(0):.1f} {xs(mins[0]['minute']):.1f},{ys(0):.1f}"
    dots = "".join(
        f'<circle cx="{xs(m["minute"]):.1f}" cy="{ys(m["n"]):.1f}" r="2.6" fill="{ACCENT2}">'
        f'<title>min {m["minute"]}: {m["n"]} inferences</title></circle>'
        for m in mins)
    grid = "".join(
        f'<line x1="{L}" y1="{ys(v):.1f}" x2="{W-R}" y2="{ys(v):.1f}" stroke="{GRID}"/>'
        f'<text x="{L-8}" y="{ys(v)+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{v:g}</text>'
        for v in range(0, int(ymax), 1000))
    xticks = "".join(
        f'<text x="{xs(m):.1f}" y="{H-B+18}" text-anchor="middle" font-size="11" fill="{MUTED}">{m}</text>'
        for m in range(0, xmax + 1, max(2, xmax // 10)))
    d = derived(cond)
    tput_label = f'throughput {d["throughput_delta"]*100:+.0f}% at onset' if d.get("onset") is not None \
        else f'first→last minute {d["throughput_delta"]*100:+.0f}%'
    note = f'<text x="{W-R-4}" y="{T+14}" text-anchor="end" font-size="12" fill="{ACCENT3}" font-weight="600">{tput_label}</text>'
    return f'''<svg viewBox="0 0 {W} {H}" role="img" font-family="Inter,sans-serif">
  {grid}
  <polygon points="{area}" fill="{ACCENT2}" opacity=".16"/>
  <polyline points="{pts}" fill="none" stroke="{ACCENT2}" stroke-width="2.4"/>
  {dots}{note}
  <text x="{(L+W-R)/2:.0f}" y="{H-6}" text-anchor="middle" font-size="11.5" fill="{MUTED}">soak minute</text>
</svg>'''


def tile(label, value, sub="", color=ACCENT) -> str:
    return f'''<div class="tile"><div class="tl">{label}</div><div class="tv" style="color:{color}">{value}</div><div class="ts">{sub}</div></div>'''


def cond_card(name: str, cond: dict | None) -> str:
    title, sub = COND_TITLES[name]
    if cond is None or not cond.get("per_minute"):
        return f'''<section class="card pending"><h2>{title}</h2><p class="msub">{sub}</p>
        <div class="soaking"><span class="pulse"></span> soak in progress — this card fills in when the condition lands</div></section>'''
    d = derived(cond)
    onset = f'min {d["onset"]}' if d.get("onset") is not None else "none observed"
    tput = f'{d["throughput_delta"]*100:+.0f}%'
    lat = svg_lat_chart(cond)
    tp = svg_tput_chart(cond)
    return f'''<section class="card"><h2>{title}</h2><p class="msub">{sub}</p>
  <div class="tiles">
    {tile("cold net p50", f'{cond["cold_net_p50_ms"]} ms', "batch-1, session start")}
    {tile("steady p50", f'{d["steady_p50"]:.2f} ms', "median, first 9 min")}
    {tile("late p95", f'{d["late_p95"]:.2f} ms' if d.get("late_p95") else "—", "post-onset median", ACCENT3)}
    {tile("duty onset", onset, "first p95 > 1.3× steady", ACCENT3)}
    {tile("throughput", tput, "first → last minute", ACCENT2)}
    {tile("recovery", f'{cond["recovery_net_p50_ms"]} ms', "after 5-min idle")}
  </div>
  <h3>Latency under sustained load — p50 / p95 / gap floor</h3>
  <div class="chartbox">{lat}</div>
  <div class="legend"><span><i style="background:{ACCENT}"></i>p50</span><span><i style="background:{ACCENT3}"></i>p95</span><span><i class="dot" style="background:{ACCENT2}"></i>gap floor (zero-compute control)</span></div>
  <h3>Throughput per minute</h3>
  <div class="chartbox">{tp}</div>
</section>'''


PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MyriadForge — thermal drift under sustained load</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%238b7cf6'/%3E%3Cstop offset='.5' stop-color='%232bbd8e'/%3E%3Cstop offset='1' stop-color='%23f472b6'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='9' fill='url(%23g)'/%3E%3C/svg%3E" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
<style>
  :root{
    --bg:#f6f4ff; --bg2:#eefbf4;
    --ink:#37324f; --muted:#6c6685; --faint:#9a93b3;
    --lav:#c4b5fd; --mint:#a7f3d0; --pink:#fbcfe8; --peach:#fde68a; --sky:#bae6fd;
    --accent:#8b7cf6; --accent2:#2bbd8e; --accent3:#f472b6;
    --card:rgba(255,255,255,.62); --card-brd:rgba(255,255,255,.85);
    --shadow:0 20px 60px -20px rgba(90,70,160,.28);
    --r:22px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Inter',system-ui,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6;-webkit-font-smoothing:antialiased;overflow-x:hidden}
  h1,h2,h3{font-family:'Space Grotesk','Inter',sans-serif;line-height:1.15}
  a{color:inherit;text-decoration:none}
  .wrap{max-width:1120px;margin:0 auto;padding:0 24px}
  .blobs{position:fixed;inset:0;z-index:-1;overflow:hidden;background:linear-gradient(160deg,var(--bg) 0%,var(--bg2) 55%,#fdf2f8 100%)}
  .blob{position:absolute;border-radius:50%;filter:blur(70px);opacity:.55}
  .b1{width:520px;height:520px;background:var(--lav);top:-140px;left:-120px}
  .b2{width:460px;height:460px;background:var(--mint);top:18%;right:-140px}
  .b3{width:420px;height:420px;background:var(--pink);bottom:-120px;left:22%}
  header{padding:56px 0 8px}
  header .kicker{display:inline-block;font-size:12.5px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);background:rgba(139,124,246,.12);border:1px solid rgba(139,124,246,.25);padding:6px 14px;border-radius:999px;margin-bottom:16px}
  header h1{font-size:clamp(30px,4.6vw,44px);letter-spacing:-.02em;max-width:900px}
  header p.lead{color:var(--muted);max-width:820px;margin-top:12px;font-size:16.5px}
  .card{background:var(--card);border:1px solid var(--card-brd);border-radius:var(--r);box-shadow:var(--shadow);backdrop-filter:blur(12px);padding:26px 28px;margin:22px 0}
  .card h2{font-size:21px;letter-spacing:-.01em}
  .card h3{font-size:14px;color:var(--muted);margin:18px 0 8px;font-weight:600}
  .msub{color:var(--muted);font-size:14px;margin-top:2px}
  .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:16px}
  .tile{background:rgba(255,255,255,.55);border:1px solid var(--card-brd);border-radius:16px;padding:12px 14px}
  .tl{font-size:11px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--faint)}
  .tv{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;margin-top:2px}
  .ts{font-size:11.5px;color:var(--muted)}
  .chartbox{background:rgba(255,255,255,.5);border:1px solid var(--card-brd);border-radius:16px;padding:10px}
  .chartbox svg{width:100%;height:auto;display:block}
  .legend{display:flex;gap:18px;margin-top:8px;font-size:12.5px;color:var(--muted);flex-wrap:wrap}
  .legend i{display:inline-block;width:14px;height:4px;border-radius:2px;margin-right:6px;vertical-align:middle}
  .legend i.dot{width:9px;height:9px;border-radius:50%}
  .pending .soaking{display:flex;align-items:center;gap:10px;color:var(--muted);font-size:14.5px;padding:34px 0 10px}
  .pulse{width:11px;height:11px;border-radius:50%;background:var(--accent2);animation:pulse 1.6s ease-in-out infinite}
  @keyframes pulse{0%,100%{opacity:.35;transform:scale(.85)}50%{opacity:1;transform:scale(1.15)}}
  .note{background:rgba(253,230,138,.25);border:1px solid rgba(253,230,138,.5);border-radius:16px;padding:14px 18px;font-size:14px;color:var(--ink)}
  footer{padding:34px 0 46px;color:var(--faint);font-size:13px;text-align:center}
</style>
</head>
<body>
<div class="blobs"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>
<div class="wrap">
  <header>
    <span class="kicker">thermal behavior · sustained load</span>
    <h1>Does the Myriad firmware throttle under sustained all-SHAVE load?</h1>
    <p class="lead">The runtime exposes no thermal sensor (<code>MYRIAD_DEVICE_THERMAL_LEVEL</code> is NOT_IMPLEMENTED),
    so we measured the observable signature: per-minute latency and throughput drift under a sustained
    max-compute soak, with a zero-compute <strong>gap-floor control</strong> that cancels transfer and dispatch.
    If latency climbs while the gap floor stays flat, SHAVE/memory clocks are being thermal-managed; if the
    gap floor drifts too, the transport side is affected.</p>
  </header>
  {body}
  <div class="note"><strong>Reading the charts.</strong> A thermal duty cycle shows as the p95 line separating
  from a flat p50 — the device alternates between full speed and a reduced mode, so the median is untouched
  while the tail doubles and per-minute throughput drops. Single run at room temperature, no watt-meter:
  this is the firmware-behavior baseline, not a bonnet-enclosure characterization.</div>
  <footer>MyriadForge · thermal drift study · {date} · <a href="index.html" style="text-decoration:underline">myriadforge.dev</a></footer>
</div>
</body>
</html>'''


def main() -> int:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    conds = data.get("conditions", {})
    body = [cond_card(name, conds.get(name)) for name in COND_TITLES]
    page = PAGE.replace("{body}", "\n".join(body)).replace("{date}", data.get("date", ""))
    DEST.write_text(page, encoding="utf-8")
    print(f"wrote {DEST} with conditions: {[n for n in COND_TITLES if n in conds]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
