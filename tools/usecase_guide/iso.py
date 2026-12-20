"""Isometric artwork for the use-case guide: the hero stack and the brand mark.

Projection: x runs toward the lower-right, y toward the lower-left, z is up —
a 30-degree isometric grid with unit U. The hero draws everything (slabs,
cubes, routing lines, ground labels) in world units so the parts stay aligned.
The stick is drawn as the clean stack it has become: silicon, runtime, the
forge, and the models resident on top.
"""
from __future__ import annotations

import math
from html import escape

COS30 = math.cos(math.radians(30))
SIN30 = 0.5
U = 46.0

INK, RED, BLUE = "#171717", "#f53003", "#2563eb"
MONO = "'IBM Plex Mono', ui-monospace, monospace"
SANS = "'Instrument Sans', Arial, sans-serif"

# Transform bases. GROUND_* lay a shape flat on the floor; FACE_RISE puts text
# on a box's wide (x = x1) face, reading upward to the right.
GROUND_RISE = f"{COS30:.6f} -0.5 {COS30:.6f} 0.5"
GROUND_FALL = f"{COS30:.6f} 0.5 {-COS30:.6f} 0.5"
FACE_RISE = f"{COS30:.6f} -0.5 0 1"


def pt(x: float, y: float, z: float = 0.0, ox: float = 0.0, oy: float = 0.0, u: float = U) -> tuple[float, float]:
    """World point (x, y, z in units of u) -> screen (sx, sy)."""
    return (ox + u * COS30 * (x - y), oy + u * SIN30 * (x + y) - u * z)


def tint(color: str, amount: float) -> str:
    """Mix a #rrggbb colour toward white by `amount` (0..1)."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))

    def mix(c: int) -> int:
        return round(c + (255 - c) * amount)

    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


def _pts(points) -> str:
    return " ".join(f"{px:.2f},{py:.2f}" for px, py in points)


def _stroke(color: str, width: float) -> str:
    return (f'fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"')


def poly(points, fill: str, extra: str = "") -> str:
    return f'<polygon points="{_pts(points)}" fill="{fill}"{(" " + extra) if extra else ""}/>'


def box(x, y, z, dx, dy, dz, base, ox, oy, top=None, side=None, extra=""):
    """The three visible faces of an axis-aligned box. `base` colours the wide
    (x = x1) face; the top and the narrow left face default to lighter tints."""
    x1, y1, z1 = x + dx, y + dy, z + dz
    top = top or tint(base, 0.62)
    side = side or tint(base, 0.55)

    def p(a, b, c):
        return pt(a, b, c, ox, oy)

    return "".join((
        poly([p(x, y, z1), p(x1, y, z1), p(x1, y1, z1), p(x, y1, z1)], top, extra),
        poly([p(x, y1, z1), p(x1, y1, z1), p(x1, y1, z), p(x, y1, z)], side, extra),
        poly([p(x1, y, z1), p(x1, y1, z1), p(x1, y1, z), p(x1, y, z)], base, extra),
    ))


def outline(x, y, z, dx, dy, dz, ox, oy, u, color, width):
    """X-ray outline of a box: the silhouette hexagon plus the three front edges."""
    x1, y1, z1 = x + dx, y + dy, z + dz

    def p(a, b, c):
        return pt(a, b, c, ox, oy, u)

    front = p(x1, y1, z1)
    silhouette = [p(x, y, z1), p(x1, y, z1), p(x1, y, z), p(x1, y1, z), p(x, y1, z), p(x, y1, z1)]
    inner = ([front, p(x1, y1, z)], [front, p(x1, y, z1)], [front, p(x, y1, z1)])
    style = _stroke(color, width)
    return (f'<polygon points="{_pts(silhouette)}" {style}/>'
            + "".join(f'<polyline points="{_pts(seg)}" {style}/>' for seg in inner))


def face_text(text, x_face, y_start, z_base, ox, oy, size=14, fill="#fff", weight=500, mono=True):
    """Text lying on a box's wide face, starting `y_start` from the left end."""
    tx, ty = pt(x_face, y_start, z_base, ox, oy)
    family = MONO if mono else SANS
    return (f'<text transform="matrix({FACE_RISE} {tx:.2f} {ty:.2f})" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" font-family="{family}">{escape(text)}</text>')


def ground_pill(text, x, y, color, ox, oy, rise=True, offset=7.0):
    """A labelled pill lying on the floor beside its line (offset below it)."""
    cx, cy = pt(x, y, 0, ox, oy)
    w = len(text) * 7.9 + 30
    basis = GROUND_RISE if rise else GROUND_FALL
    return (f'<g transform="matrix({basis} {cx:.2f} {cy:.2f})" filter="url(#pill-shadow)">'
            f'<rect x="{-w / 2:.1f}" y="{offset:.1f}" width="{w:.1f}" height="28" rx="14" fill="#fff" '
            f'stroke="{color}" stroke-width="1.2"/>'
            f'<text x="0" y="{offset + 14:.1f}" text-anchor="middle" dominant-baseline="central" '
            f'font-size="13" fill="{INK}" font-family="{MONO}">{escape(text)}</text></g>')


def ground_node(x, y, color, ox, oy, r=9.0, fill="#fff"):
    cx, cy = pt(x, y, 0, ox, oy)
    return (f'<circle r="{r}" transform="matrix({GROUND_FALL} {cx:.2f} {cy:.2f})" fill="{fill}" '
            f'stroke="{color}" stroke-width="1.3"/>')


def route(points, color, ox, oy, width=2.4):
    """A routing line on the floor through world points."""
    d = _pts(pt(x, y, 0, ox, oy) for x, y in points)
    return f'<polyline points="{d}" {_stroke(color, width)}/>'


def hero_svg() -> str:
    """The hero illustration: the stick as a stack, with work routed into it."""
    ox, oy = 1105.0, 415.0
    dx, dy, dz, gap = 2.2, 6.6, 1.55, 0.1

    def p(a, b, c=0.0):
        return pt(a, b, c, ox, oy)

    # slabs, bottom up: silicon / runtime / the forge
    slabs = [
        (BLUE, "MYRIAD X · NCE", None, None),
        (INK, "OPENVINO 2022.3 LTS", "#3f3f3f", "#5c5c5c"),
        (RED, "MyriadForge", tint(RED, 0.5), tint(RED, 0.72)),
    ]
    layers = []
    for index, (color, label, top, side) in enumerate(slabs):
        z0 = index * (dz + gap)
        mono = label != "MyriadForge"
        layer = box(0, 0, z0, dx, dy, dz, color, ox, oy, top=top, side=side)
        layer += face_text(label, dx, dy - 0.4, z0 + (0.65 if mono else 0.44), ox, oy,
                           size=16 if mono else 44, mono=mono)
        layers.append(f'<g class="stack-layer" style="--index:{index}">{layer}</g>')

    # models resident on top
    top_z = len(slabs) * (dz + gap)
    for index, (name, color) in enumerate([("whisper", BLUE), ("pollen", "#0d9488"), ("yolox", "#d97757")]):
        y0 = 0.25 + index * 2.1
        layer = box(0.35, y0, top_z, 1.5, 1.9, 1.0, color, ox, oy)
        layer += face_text(name, 1.85, y0 + 1.7, top_z + 0.38, ox, oy, size=15)
        layers.append(f'<g class="stack-layer" style="--index:{len(slabs) + index}">{layer}</g>')

    shadow_cx, shadow_cy = p(dx / 2, dy / 2)
    shadow = (f'<ellipse rx="1" ry="1" transform="matrix({GROUND_FALL} {shadow_cx:.2f} {shadow_cy + 8:.2f}) '
              f'scale(110 250)" fill="{INK}" filter="url(#shadow-blur)" opacity=".16"/>')

    # work routed in along the floor and plugged into the front of the base:
    # text (black), audio (blue), frames (red) — then events routed out to the host.
    # The three ports share x - y, so they stack vertically just in front of the base.
    ports = [(2.2 + i * 1.2, dy + 0.8 + i * 1.2) for i in range(3)]
    branches = "".join((
        route([(ports[0][0], ports[0][1] + 9.5), ports[0]], INK, ox, oy, width=2.0),
        route([(ports[1][0], ports[1][1] + 11.0), ports[1]], BLUE, ox, oy),
        route([(ports[2][0], ports[2][1] + 14.0), ports[2]], RED, ox, oy),
        ground_node(*ports[0], INK, ox, oy),
        ground_node(*ports[1], BLUE, ox, oy),
        ground_node(*ports[2], RED, ox, oy),
        ground_node(ports[0][0], ports[0][1] + 3.6, INK, ox, oy, r=4.5, fill=INK),
        ground_node(ports[1][0], ports[1][1] + 6.0, BLUE, ox, oy, r=5.5, fill=BLUE),
        ground_node(ports[2][0], ports[2][1] + 4.6, RED, ox, oy, r=5.5, fill=RED),
        ground_pill("mel · 15 s", ports[1][0], ports[1][1] + 4.4, BLUE, ox, oy, offset=-35),
        ground_pill("frames · 416²", ports[2][0], ports[2][1] + 2.7, RED, ox, oy),
        route([(dx, 0.2), (dx + 2.2, 0.2)], INK, ox, oy, width=2.0),
        ground_node(dx + 2.2, 0.2, INK, ox, oy, r=6),
        ground_pill("events → host", dx + 1.3, 0.9, INK, ox, oy, rise=False),
    ))

    gx, gy = p(dx / 2, dy / 2)
    grid = (
        '<defs><pattern id="iso-dots" width="1" height="1" patternUnits="userSpaceOnUse">'
        '<circle cx="0.5" cy="0.5" r="0.024" fill="#171717" opacity=".2"/></pattern>'
        '<radialGradient id="grid-fade" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="15">'
        '<stop offset="0" stop-color="#fff"/><stop offset=".5" stop-color="#fff" stop-opacity=".7"/>'
        '<stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>'
        '<mask id="grid-mask" maskUnits="userSpaceOnUse" x="-16" y="-16" width="32" height="32">'
        '<rect x="-16" y="-16" width="32" height="32" fill="url(#grid-fade)"/></mask>'
        '<filter id="shadow-blur" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="16"/></filter>'
        '<filter id="pill-shadow" x="-20%" y="-40%" width="140%" height="200%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#000" flood-opacity=".16"/></filter></defs>'
        f'<g transform="translate({gx:.2f} {gy:.2f}) scale({U:g}) matrix({COS30:.6f} 0.5 {-COS30:.6f} 0.5 0 0)">'
        '<rect x="-16" y="-16" width="32" height="32" fill="url(#iso-dots)" mask="url(#grid-mask)"/></g>'
    )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" class="hero-svg" viewBox="0 0 1512 896" fill="none" '
        'aria-hidden="true" focusable="false">'
        + grid
        + f'<g class="ground-shadow">{shadow}</g>'
        + f'<g class="branches">{branches}</g>'
        + f'<g class="float-stack">{"".join(layers)}</g>'
        + "</svg>"
    )


def mark_svg() -> str:
    """Brand mark: an isometric USB stick in outline (currentColor on transparent)."""
    u, ox, oy = 11.0, 31.4, 11.3
    body = outline(0, 0.7, 0, 0.6, 2.4, 0.6, ox, oy, u, "currentColor", 1.6)
    plug = outline(0.14, 0, 0.1, 0.32, 0.7, 0.4, ox, oy, u, "currentColor", 1.6)
    return (f'<svg viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" '
            f'aria-hidden="true" focusable="false">{body}{plug}</svg>')
