"""HTML components for the MyriadForge use-case guide.

Pure string builders. Each component mirrors one block of the laravel.com
capture (its stylesheet block names the source section), so the guide keeps
the reference's structure rather than only its colours.
"""
from __future__ import annotations

import html
import json
import re
from collections.abc import Iterable

import iso

GH = "https://github.com/chadstthomas-svg/myriadforge"
FONTS = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500"
         "&family=Instrument+Sans:wght@400..700&display=swap")

# Geometric icon paths (20x20, stroke or fill as noted by the caller's CSS).
ICONS = {
    "check": '<path fill="currentColor" d="M16.704 4.153a.75.75 0 0 1 .143 1.052l-8 10.5a.75.75 0 0 1-1.127.075l-4.5-4.5a.75.75 0 0 1 1.06-1.06l3.894 3.893 7.48-9.817a.75.75 0 0 1 1.05-.143Z"/>',
    "arrow": '<path fill="currentColor" d="M2 10a.75.75 0 0 1 .75-.75h12.59l-2.1-1.95a.75.75 0 1 1 1.02-1.1l3.5 3.25a.75.75 0 0 1 0 1.1l-3.5 3.25a.75.75 0 1 1-1.02-1.1l2.1-1.95H2.75A.75.75 0 0 1 2 10Z"/>',
    "diagonal": '<path fill="currentColor" fill-rule="evenodd" clip-rule="evenodd" d="M5.22 14.78a.75.75 0 0 0 1.06 0l7.22-7.22v5.69a.75.75 0 0 0 1.5 0v-7.5a.75.75 0 0 0-.75-.75h-7.5a.75.75 0 0 0 0 1.5h5.69l-7.22 7.22a.75.75 0 0 0 0 1.06Z"/>',
    "left": '<path fill="currentColor" d="M18 10a.75.75 0 0 0-.75-.75H4.66l2.1-1.95a.75.75 0 1 0-1.02-1.1l-3.5 3.25a.75.75 0 0 0 0 1.1l3.5 3.25a.75.75 0 1 0 1.02-1.1l-2.1-1.95h12.59A.75.75 0 0 0 18 10Z"/>',
    "search": '<g fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8.7" cy="8.7" r="5.8"/><path d="m13 13 4 4"/></g>',
    "menu": '<path fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" d="M3.75 9h16.5m-16.5 6.75h16.5"/>',
    "close": '<path fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" d="M6 18 18 6M6 6l12 12"/>',
    "github": '<path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/>',
}
GLYPHS = {  # line icons for the use-case cards (stroke set by the caller's CSS)
    "eye": '<path d="M1.8 10s3.2-5.5 8.2-5.5S18.2 10 18.2 10s-3.2 5.5-8.2 5.5S1.8 10 1.8 10Z"/><circle cx="10" cy="10" r="2.6"/>',
    "bars": '<path d="M3 8.2v3.6M6.3 5.4v9.2M10 2.8v14.4M13.7 6v8M17 8.2v3.6"/>',
    "dots": '<circle cx="5" cy="5" r="1.7"/><circle cx="15" cy="6.2" r="1.7"/><circle cx="7" cy="15" r="1.7"/><circle cx="14.4" cy="13.6" r="1.7"/><path d="m6.3 6.1 6.8 6.2M6.2 6.7l.6 6.6M15.5 7.9l-.8 4"/>',
    "mic": '<rect x="7.2" y="2.5" width="5.6" height="9" rx="2.8"/><path d="M4.5 9.8a5.5 5.5 0 0 0 11 0M10 15.3v2.4"/>',
    "speaker": '<path d="M3.5 7.5h3l4-3.2v11.4l-4-3.2h-3z"/><path d="M13.5 7a4.2 4.2 0 0 1 0 6M15.8 4.8a7.4 7.4 0 0 1 0 10.4"/>',
    "branch": '<path d="M10 4.5v4.5M10 9l-4.6 5M10 9l4.6 5"/><circle cx="10" cy="3.4" r="1.4"/><circle cx="4.6" cy="15.6" r="1.4"/><circle cx="15.4" cy="15.6" r="1.4"/>',
    "plug": '<path d="M6.5 2.8v4M13.5 2.8v4M4.5 6.8h11v2.4a5.5 5.5 0 0 1-11 0zM10 14.7v2.5"/>',
    "sine": '<path d="M2 10c1.6-6.4 3.6-6.4 5.2 0s3.6 6.4 5.2 0 3-5 5.6-2.2"/>',
    "layers": '<path d="m10 2.8 7 3.6-7 3.6-7-3.6z"/><path d="m3 10.2 7 3.6 7-3.6M3 13.8l7 3.6 7-3.6"/>',
    "target": '<circle cx="10" cy="10" r="6"/><path d="M10 2.2v3M10 14.8v3M2.2 10h3M14.8 10h3"/><circle cx="10" cy="10" r="1.4"/>',
    "thermo": '<path d="M8.2 11.2V4a1.8 1.8 0 0 1 3.6 0v7.2a3.5 3.5 0 1 1-3.6 0Z"/><path d="M10 9.4v4.8"/>',
    "pulse": '<path d="M1.8 10.2h3.2l1.8-5 3 9.6 2.2-6.4 1.3 1.8h4.9"/>',
}


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def svg(name: str, viewBox: str = "0 0 20 20") -> str:
    return f'<svg viewBox="{viewBox}" aria-hidden="true">{ICONS[name]}</svg>'


def glyph(name: str) -> str:
    return (f'<svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{GLYPHS[name]}</svg>')


def bracket(text: str, title: str | None = None) -> str:
    attr = f' title="{html.escape(title, quote=True)}"' if title else ""
    return (f'<span class="badge-bracket"{attr}><span class="bracket">[&nbsp;</span>'
            f'<span>{esc(text)}</span><span class="bracket">&nbsp;]</span></span>')


def pill(kind: str, text: str) -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def corners() -> str:
    return "".join(f'<i class="corner {pos}" aria-hidden="true"></i>'
                   for pos in ("top-left", "top-right", "bottom-left", "bottom-right"))


def button(label: str, href: str, kind: str = "primary", size: str = "", icon: str = "arrow",
           external: bool = False) -> str:
    classes = f"button {kind}{(' ' + size) if size else ''}"
    rel = ' target="_blank" rel="noreferrer"' if external else ""
    return f'<a class="{classes}" href="{href}"{rel}>{esc(label)}{svg(icon) if icon else ""}</a>'


def explore(label: str, href: str, external: bool = False, title: str | None = None) -> str:
    rel = ' target="_blank" rel="noreferrer"' if external else ""
    attr = f' title="{html.escape(title, quote=True)}"' if title else ""
    return f'<a class="explore" href="{href}"{rel}{attr}>{esc(label)}{svg("diagonal")}</a>'


def num(text: str) -> str:
    return f'<span class="num">{text}</span>'


def keep(text: str) -> str:
    """A value with its unit that must not break across lines in a narrow table column."""
    return f'<span class="keep">{text}</span>'


# ---------------------------------------------------------------- code ------
_TOKEN = re.compile(
    r"(?P<space>[ \t]+)"
    r"|(?P<comment>(?<!\S)#.*)"
    r"|(?P<key>\"[^\"#]*\"(?=\s*:))"
    r"|(?P<string>'[^']*'|\"[^\"]*\")"
    r"|(?P<var>\$[\w:]+|<[^<>\s]+>)"
    r"|(?P<lit>\b(?:true|false|null|True|False|None)\b)"
    r"|(?P<flag>(?<![\w-])--?[A-Za-z_][\w-]*)"
    r"|(?P<num>(?<![\w.])\d+(?:\.\d+)*)"
    r"|(?P<word>[^\s\[\]{}(),:=\"'#]+)"
    r"|(?P<other>.)",
)
_DOTTED = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")
_SUBCOMMAND_PARENTS = {"uv", "python", "pip", "git", "hf", "myriadforge", "torch"}


def wrap_command(line: str, lang: str = "ps", width: int = 76) -> list[str]:
    """Break a long shell line with PowerShell backtick continuations.

    Only plain command lines are wrapped (not comments, JSON or here-string
    bodies) and only at token boundaries, so the result still runs as pasted.
    """
    body = line.strip()
    unbalanced = line.count('"') % 2
    if lang != "ps" or len(line) <= width or not body or body.startswith(("#", "{", '"', "'")) or unbalanced:
        return [line]
    parts = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", line)
    out: list[str] = []
    current = parts[0]
    for part in parts[1:]:
        if len(current) + 1 + len(part) > width:
            out.append(current + " `")
            current = "  " + part
        else:
            current = f"{current} {part}"
    out.append(current)
    return out


def highlight(code: str, lang: str = "ps") -> str:
    """Light syntax colouring for command lines and JSON (VS Code Light palette)."""
    lines = []
    source = [wrapped for line in code.split("\n") for wrapped in wrap_command(line, lang)]
    for line in source:
        if lang == "text":
            lines.append(esc(line))
            continue
        words, prev, out = 0, "", []
        for m in _TOKEN.finditer(line):
            kind, text = m.lastgroup, m.group()
            if kind in ("space", "other"):
                out.append(esc(text))
                continue
            if kind == "comment":
                cls = "c"
            elif kind == "key":
                cls = "t"
            elif kind == "string":
                cls = "s"
            elif kind == "var":
                cls = "v"
            elif kind == "lit":
                cls = "ctl"
            elif kind == "flag":
                cls = "k"
            elif kind == "num":
                cls = "n"
            else:  # word: command head -> type teal, dotted names / subcommands -> brown
                words += 1
                cls = "fn" if _DOTTED.match(text) or (words == 2 and prev in _SUBCOMMAND_PARENTS) else ("t" if words == 1 else "")
                prev = text
            out.append(esc(text) if not cls else f'<span class="tk-{cls}">{esc(text)}</span>')
        lines.append("".join(out))
    return "\n".join(f'<span class="line">{line}</span>' if line else '<span class="line"></span>' for line in lines)


def _tabs_and_panels(pid: str, items: list[tuple[str, str, str]], label: str, nested: bool = False):
    """One tablist + one panel per (name, lang, code)."""
    tabs, panels = [], []
    for i, (name, lang, code) in enumerate(items):
        on = i == 0
        tabs.append(
            f'<button type="button" role="tab" id="{pid}-t{i}" data-panel="{pid}-p{i}" aria-selected="{str(on).lower()}" '
            f'aria-controls="{pid}-p{i}" tabindex="{0 if on else -1}">{iso.mark_svg()}<span>{esc(name)}</span></button>')
        panels.append(
            f'<div id="{pid}-p{i}" role="tabpanel" aria-labelledby="{pid}-t{i}" class="code-panel"{"" if on else " hidden"}>'
            f'<pre tabindex="0"><code>{highlight(code, lang)}</code></pre></div>')
    tabs_html = (f'<div class="file-tabs" role="tablist" aria-label="{esc(label)}" data-tabs>'
                 + "".join(tabs) + '<div class="tab-fill"></div></div>')
    return tabs_html, "".join(panels)


def editor(files: list[tuple[str, str, str]], pid: str, label: str = "Commands") -> str:
    """The file-tabbed editor (reference section 05)."""
    tabs, panels = _tabs_and_panels(pid, files, label)
    return (f'<div class="editor-frame"><div class="editor"><button type="button" class="copy-button" data-copy>Copy</button>'
            f'{tabs}{panels}</div></div>')


def tabbed_editor(categories: list[tuple[str, list[tuple[str, str, str]]]], pid: str, label: str) -> str:
    """Pill nav above the editor: each pill swaps in its own file tabs + code."""
    nav = [f'<div class="feature-nav" role="tablist" aria-label="{esc(label)}" data-tabs><div class="selection"></div>']
    panes = []
    for i, (name, files) in enumerate(categories):
        on = i == 0
        nav.append(
            f'<button type="button" role="tab" id="{pid}-c{i}" data-panel="{pid}-pane{i}" aria-selected="{str(on).lower()}" '
            f'aria-controls="{pid}-pane{i}" tabindex="{0 if on else -1}">{esc(name)}</button>')
        tabs, panels = _tabs_and_panels(f"{pid}-{i}", files, f"{name} commands")
        panes.append(f'<div class="tabpane" id="{pid}-pane{i}" role="tabpanel" aria-labelledby="{pid}-c{i}"'
                     f'{"" if on else " hidden"}>{tabs}{panels}</div>')
    nav.append("</div>")
    return "".join(nav) + (f'<div class="editor-frame"><div class="editor"><button type="button" class="copy-button" data-copy>'
                           f'Copy</button>{"".join(panes)}</div></div>')


def table_panel(name: str, headers: list[str], rows: list[list[str]], note: str | None = None) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    foot = f"<p>{note}</p>" if note else ""
    return (f'<div class="panel-frame"><div class="panel"><div class="panel-bar">{iso.mark_svg()}{esc(name)}</div>'
            f'<div class="table-scroll"><table class="table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{foot}</div></div>')


def callout(label: str, *paragraphs: str) -> str:
    return (f'<div class="callout">{bracket(label)}'
            + "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs) + "</div>")


# ----------------------------------------------------------------- rows -----
def row(tag: str, title: str, text, showcase: str, bullets: Iterable = (), explore_links: Iterable = (),
        anchor: str | None = None, extra: str = "", calm: bool = False, wide: bool = False) -> str:
    """Intro + showcase (reference section 05). `text` is HTML; one str or many.

    `wide` stacks the intro above a showcase that spans the whole row — for data tables
    that would otherwise squeeze into the right-hand column."""
    paragraphs = text if isinstance(text, (list, tuple)) else [text]
    intro = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
    list_html = "".join(f"<li>{svg('check')}<span>{item}</span></li>" for item in bullets)
    links = "".join(explore(label_, href, external) for label_, href, external in explore_links)
    ident = f' id="{anchor}"' if anchor else ""
    return (
        f'<section class="feature{" wide" if wide else ""}"{ident}><div class="row">{corners()}<div class="intro"><div class="intro-content">'
        f'{bracket(tag)}<h3>{esc(title)}</h3>{intro}'
        + (f'<ul class="benefits">{list_html}</ul>' if list_html else "")
        + (f'<div class="explore-row">{links}</div>' if links else "")
        + f'</div></div><div class="showcase{" calm" if calm else ""}">{showcase}</div></div>{extra}</section>'
    )


def evidence_row(items: list[tuple[str, str]]) -> str:
    """Closing row: where every number on the page comes from."""
    listing = "\n".join(f"{label}  <{href}>" for label, href in items)
    return row("Evidence", "Every number traces to a file",
               "The files behind every number on this page — verdict JSONs, suite records, measurement reports "
               "or the linked research note — are listed here. Nothing is projected.",
               f'<div class="panel-frame"><div class="panel"><div class="panel-bar">{iso.mark_svg()}evidence</div>'
               f'<div class="code-panel"><pre tabindex="0"><code>{highlight(listing, "text")}</code></pre></div></div></div>',
               explore_links=[(label, href, True) for label, href in items], anchor="evidence", calm=True)


# ---------------------------------------------------------------- chrome ----
def nav(site: str, current: str, search_index: list[dict]) -> str:
    """`site` is the path to the site root from this page: '' on the landing, '../../' on a use-case page."""
    def href(target: str) -> str:
        return {"home": f"{site}index.html", "guide": f"{site}index.html#use-cases",
                "enterprise": f"{site}enterprise/index.html",
                "break-room": f"{site}break-room/index.html", "hardware": f"{site}hardware/index.html",
                "thermal": f"{site}thermal-drift.html"}[target]

    links = [("Use cases", "guide"), ("Readiness", "enterprise"), ("Break Room", "break-room"),
             ("Hardware", "hardware"), ("Thermal study", "thermal")]
    desktop = "".join(
        f'<a href="{href(target)}"{" aria-current=\"page\"" if target == current else ""}>{esc(label)}</a>'
        for label, target in links)
    mobile = "".join(f'<a href="{href(target)}">{esc(label)}</a>' for label, target in links)
    payload = json.dumps(search_index, ensure_ascii=False).replace("</", "<\\/")
    github = f'<a class="github" href="{GH}" target="_blank" rel="noreferrer">{svg("github", "0 0 16 16")}GitHub</a>'
    return (
        f'<nav class="navigation" aria-label="Main"><div class="bar"><div class="container">'
        f'<div class="left"><a class="logo" href="{href("home")}" aria-label="MyriadForge">MyriadForge</a>'
        f'<div class="desktop-links">{desktop}</div></div>'
        f'<div class="right">{github}'
        f'<button type="button" class="search-button" data-search-open>{svg("search")}<span>Search use cases</span><kbd>⌘K</kbd></button>'
        f'<button type="button" class="icon-button" data-search-open aria-label="Search use cases">{svg("search", "0 0 24 24")}</button>'
        f'<button type="button" class="icon-button" data-menu-open aria-label="Open menu">{svg("menu", "0 0 24 24")}</button>'
        f"</div></div></nav>"
        f'<div class="mobile-menu" data-menu aria-hidden="true"><div class="mobile-head">'
        f'<a class="logo" href="{href("home")}" aria-label="MyriadForge">MyriadForge</a>'
        f'<button type="button" data-menu-close aria-label="Close menu">{svg("close", "0 0 24 24")}</button></div>'
        f'<div class="mobile-list">{mobile}<a href="{GH}" target="_blank" rel="noreferrer">GitHub</a></div></div>'
        f'<div class="search-overlay" data-search hidden><div class="search-modal" role="dialog" aria-modal="true" aria-label="Search use cases">'
        f'<div class="search-bar">{svg("search")}<input type="text" placeholder="Search use cases" aria-label="Search use cases" autocomplete="off">'
        f'<button type="button" class="close" data-search-close aria-label="Close search">×</button></div>'
        f'<div class="search-results" data-search-results></div>'
        f'<div class="search-foot"><span><kbd>↑</kbd> <kbd>↓</kbd> to navigate</span><span><kbd>↵</kbd> to open</span>'
        f'<span><kbd>esc</kbd> to close</span></div></div></div>'
        f'<script type="application/json" id="search-index" data-search-index>{payload}</script>'
    )


def footer(site: str, use_cases: list[tuple[str, str]]) -> str:
    """`site` is the path to the site root from this page (see nav)."""
    repo = lambda doc: f"{GH}/blob/main/{doc}"  # noqa: E731
    short = {  # footer columns are narrow: the page titles that would wrap get a shorter label
        "decisions": "Typed decisions", "object-detection": "Object detection",
        "podcast-vad": "Speech gating (VAD)", "tts": "Speech synthesis",
        "thermal-reliability": "Thermal & reliability", "mcp-integration": "MCP integration",
        "voice-to-tool": "Voice-to-tool", "form-localization": "Form controls",
        "browser-grounding": "Browser ranking",
    }
    research = [("Shave notes", repo("docs/shave/README.md")), ("Failure catalog", repo("docs/shave/FAILURES.md")),
                ("Device quirks", repo("docs/shave/DEVICE_QUIRKS.md")),
                ("Verify-2026 campaign", repo("docs/shave/VERIFY_2026_CAMPAIGN.md")),
                ("Thermal study", f"{site}thermal-drift.html"),
                ("Models on the sticks", repo("docs/shave/2026_MODELS_ON_THE_STICKS.md"))]
    project = [("GitHub", GH), ("README", repo("README.md")), ("Break Room", f"{site}break-room/index.html"),
               ("Stick benchmarks", f"{site}hardware/benchmarks/index.html"), ("MIT License", repo("LICENSE"))]
    scheme, _, host_path = GH.partition("://")  # the clone URL breaks after the host so it never splits mid-word
    host, _, path = host_path.partition("/")

    def group(title: str, items) -> str:
        out = []
        for label, href_ in items:
            rel = ' target="_blank" rel="noreferrer"' if href_.startswith("http") else ""
            out.append(f'<li><a href="{href_}"{rel}>{esc(label)}</a></li>')
        return f'<div class="link-group"><h2>{esc(title)}</h2><ul>{"".join(out)}</ul></div>'

    links = [(short.get(slug, title), f"{site}use-cases/{slug}/") for title, slug in use_cases]
    half = (len(links) + 1) // 2
    cases = group("Use cases", links[:half]) + group("More use cases", links[half:])
    return (
        f'<footer class="footer-section"><div class="footer-container"><div class="footer-content">'
        f'<div class="project"><div class="brand">{iso.mark_svg()}</div>'
        f'<p class="intro-text">Measured use cases for Intel&rsquo;s discontinued Neural Compute Sticks.</p>'
        f'<div class="clone"><div class="clone-head"><span>Clone the repository</span>'
        f'<button type="button" data-copy-clone>Copy</button></div>'
        f'<pre>git clone {scheme}://{host}/<br>{path}.git</pre></div>'
        f'<ul class="socials"><li><a href="{GH}" target="_blank" rel="noreferrer">{svg("github")}chadstthomas-svg/myriadforge</a></li></ul>'
        f'<ul class="legal"><li>© 2026 Chad St. Thomas</li><li><a href="{GH}/blob/main/LICENSE" target="_blank" rel="noreferrer">MIT License</a></li></ul></div>'
        f'<nav class="link-groups" aria-label="Footer">{cases}{group("Research", research)}{group("Project", project)}</nav>'
        f"</div></div></footer>"
        f'<section class="wordmark-section"><div class="wordmark-shell">'
        f'<svg class="wordmark" viewBox="0 0 1280 232" role="img" aria-label="MyriadForge" xmlns="http://www.w3.org/2000/svg">'
        f'<text x="0" y="172" font-size="219" textLength="1280" lengthAdjust="spacingAndGlyphs">MyriadForge</text></svg></div></section>'
    )


def document(title: str, description: str, body: str, nav: str, footer: str, styles: list[str], script: str) -> str:
    css = "\n".join(styles)
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f'<title>{esc(title)}</title>\n<meta name="description" content="{html.escape(description, quote=True)}">\n'
        '<meta name="theme-color" content="#ffffff">\n'
        '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 32 32\'%3E'
        '%3Crect width=\'32\' height=\'32\' rx=\'8\' fill=\'%23f53003\'/%3E'
        '%3Cpath d=\'M16 5.4l9.4 5.4v10.4L16 26.6l-9.4-5.4V10.8z\' fill=\'none\' stroke=\'white\' stroke-width=\'2\' stroke-linejoin=\'round\'/%3E'
        '%3Cpath d=\'M6.6 10.8 16 16.2l9.4-5.4M16 16.2v10.4\' fill=\'none\' stroke=\'white\' stroke-width=\'2\' stroke-linejoin=\'round\'/%3E%3C/svg%3E">\n'
        f'<link rel="preconnect" href="https://fonts.googleapis.com">\n<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        f'<link href="{FONTS}" rel="stylesheet">\n<style>{css}</style>\n</head>\n<body>\n{nav}\n<main>{body}</main>\n'
        f"{footer}\n<script>{script}</script>\n</body>\n</html>\n"
    )
