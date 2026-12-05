"""Graphiques SVG interactifs (survol = infobulle), dans l'identité visuelle de l'interface.

Pas de dépendance : du SVG pur, affiché avec st.markdown. Chaque point survolable
contient une balise <title> (infobulle native du navigateur) et grossit au survol.
"""
from __future__ import annotations

import math

from style import FOREST, GREY, INK, PAPER, SAGE, STAMP, euros, fr_num

SERIES_COLORS = [FOREST, "#C08A2B", "#5B7FA6", "#8A5A9E", STAMP, GREY]

CHART_CSS = f"""
<style>
.chart {{ margin: 4px 0 18px; }}
.chart svg {{ width: 100%; height: auto; display: block; overflow: visible; }}
.chart .t {{ font-family: 'IBM Plex Sans', sans-serif; font-size: 11px; fill: #4A5D52; }}
.chart .axis-title {{ font-size: 11.5px; fill: {INK}; }}
.chart .ttl {{ font-family: 'Archivo', sans-serif; font-stretch: 112%; font-weight: 650; font-size: 14px; fill: {INK}; }}
.chart .grid {{ stroke: #CFDCCB; stroke-width: 1; }}
.chart .pt {{ cursor: crosshair; }}
.chart .pt circle, .chart .pt rect {{ transition: r .15s, opacity .15s; }}
.chart .pt:hover circle {{ r: 7; }}
.chart .pt:hover rect {{ opacity: .75; }}
.chart .draw {{ stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw .9s ease-out forwards; }}
@keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
.chart .legend {{ font-size: 12px; fill: {INK}; }}
.chart .halo {{ paint-order: stroke; stroke: {PAPER}; stroke-width: 4px; stroke-linejoin: round; }}
@media (prefers-reduced-motion: reduce) {{ .chart .draw {{ animation: none; stroke-dashoffset: 0; }} }}
</style>
"""


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            ticks.append(round(v, 10))
        v += step
    return ticks


def _wrap(svg: str, title: str, legend: list[tuple[str, str]] | None, w: int, h: int) -> str:
    leg = ""
    if legend:
        x = 0
        parts = []
        for name, color in legend:
            parts.append(f'<rect x="{x}" y="-9" width="14" height="4" fill="{color}" rx="1"/>'
                         f'<text class="legend" x="{x + 20}" y="-3">{_esc(name)}</text>')
            x += 28 + 7.2 * len(name)
        leg = f'<g transform="translate(56,{h - 4})">{"".join(parts)}</g>'
    head = f'<text class="ttl" x="0" y="16">{_esc(title)}</text>' if title else ""
    return (f'<div class="chart"><svg viewBox="0 0 {w} {h + (14 if legend else 0)}" role="img" '
            f'aria-label="{_esc(title)}">{head}{svg}{leg}</svg></div>')


def line_chart(x: list, series: dict, *, title: str = "", x_label: str = "", y_label: str = "",
               y_fmt=lambda v: fr_num(v, 2), x_fmt=lambda v: fr_num(v), highlight: tuple | None = None,
               y_min: float | None = None, y_max: float | None = None, ref: tuple | None = None,
               diagonal: bool = False, errors: dict | None = None, w: int = 620, h: int = 300) -> str:
    """series = {nom: (valeurs, couleur)} ; highlight = (x, y, texte) ; ref = (y, texte) ligne horizontale ;
    errors = {nom: (bas, haut)} barres d'erreur ; diagonal = droite y = x (calibration parfaite)."""
    L, R, T, B = 56, 16, 30, 46
    all_y = [v for vals, _ in series.values() for v in vals if v is not None and not math.isnan(v)]
    if errors:
        all_y += [v for lo, hi in errors.values() for v in list(lo) + list(hi)]
    if ref:
        all_y.append(ref[0])
    lo_y = min(all_y) if y_min is None else y_min
    hi_y = max(all_y) if y_max is None else y_max
    pad = (hi_y - lo_y) * 0.08 or 1
    if y_min is None:
        lo_y -= pad
    if y_max is None:
        hi_y += pad
    lo_x, hi_x = min(x), max(x)
    if diagonal:
        lo_x = lo_y = min(lo_x, lo_y, 0)
        hi_x = hi_y = max(hi_x, hi_y)
    X = lambda v: L + (v - lo_x) / (hi_x - lo_x or 1) * (w - L - R)
    Y = lambda v: h - B - (v - lo_y) / (hi_y - lo_y or 1) * (h - T - B)
    g = []
    for t in _nice_ticks(lo_y, hi_y):
        g.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text class="t" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{_esc(y_fmt(t))}</text>')
    for t in _nice_ticks(lo_x, hi_x, 6):
        g.append(f'<text class="t" x="{X(t):.1f}" y="{h - B + 18}" text-anchor="middle">{_esc(x_fmt(t))}</text>')
    g.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="{INK}" stroke-width="1.2"/>')
    g.append(f'<text class="t axis-title" x="{(L + w - R) / 2}" y="{h - 8}" text-anchor="middle">{_esc(x_label)}</text>')
    g.append(f'<text class="t axis-title" transform="translate(13,{(T + h - B) / 2}) rotate(-90)" '
             f'text-anchor="middle">{_esc(y_label)}</text>')
    if diagonal:
        g.append(f'<line x1="{X(lo_x):.1f}" y1="{Y(lo_x):.1f}" x2="{X(hi_x):.1f}" y2="{Y(hi_x):.1f}" '
                 f'stroke="{GREY}" stroke-dasharray="5 4"/>')
    if ref:
        g.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(ref[0]):.1f}" y2="{Y(ref[0]):.1f}" stroke="{INK}" '
                 f'stroke-dasharray="4 4" stroke-width="1"/><text class="t halo" x="{w - R}" y="{Y(ref[0]) - 6:.1f}" '
                 f'text-anchor="end">{_esc(ref[1])}</text>')
    for name, (vals, color) in series.items():
        pts = [(X(a), Y(b)) for a, b in zip(x, vals) if b is not None and not math.isnan(b)]
        d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        g.append(f'<path class="draw" pathLength="1" d="{d}" fill="none" stroke="{color}" stroke-width="2.4" '
                 f'stroke-linejoin="round"/>')
        if errors and name in errors:
            elo, ehi = errors[name]
            for a, l_, u_ in zip(x, elo, ehi):
                g.append(f'<line x1="{X(a):.1f}" x2="{X(a):.1f}" y1="{Y(l_):.1f}" y2="{Y(u_):.1f}" '
                         f'stroke="{color}" stroke-width="1.2" opacity=".7"/>')
        for a, b in zip(x, vals):
            if b is None or math.isnan(b):
                continue
            g.append(f'<g class="pt"><circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3.6" fill="{color}" '
                     f'stroke="{PAPER}" stroke-width="1.2"/><title>{_esc(name)} — {_esc(x_fmt(a))} : '
                     f'{_esc(y_fmt(b))}</title></g>')
    if highlight:
        hx, hy, txt = highlight
        anchor = "end" if X(hx) > w * 0.7 else "start"
        dx = -12 if anchor == "end" else 12
        g.append(f'<line x1="{X(hx):.1f}" x2="{X(hx):.1f}" y1="{T}" y2="{h - B}" stroke="{STAMP}" '
                 f'stroke-width="1" stroke-dasharray="3 3"/>'
                 f'<circle cx="{X(hx):.1f}" cy="{Y(hy):.1f}" r="7" fill="{STAMP}" stroke="{PAPER}" stroke-width="2.5"/>'
                 f'<text class="t halo" x="{X(hx) + dx:.1f}" y="{Y(hy) - 12:.1f}" text-anchor="{anchor}" '
                 f'style="fill:{STAMP};font-weight:600">{_esc(txt)}</text>')
    legend = [(n, c) for n, (_, c) in series.items()] if len(series) > 1 else None
    return _wrap("".join(g), title, legend, w, h)


def grouped_bars(categories: list[str], series: dict, *, title: str = "", y_label: str = "",
                 target: tuple | None = None, y_min: float = 0, y_max: float | None = None,
                 fmt=lambda v: fr_num(v, 1), counts: list | None = None, w: int = 620, h: int = 300) -> str:
    """series = {nom: (valeurs, couleur)} ; target = (y, texte) ; counts = effectif par catégorie (infobulle)."""
    L, R, T, B = 56, 16, 30, 46
    vals_all = [v for vals, _ in series.values() for v in vals if v is not None and not math.isnan(v)]
    hi = y_max if y_max is not None else max(vals_all + [target[0] if target else 0]) * 1.08
    Y = lambda v: h - B - (v - y_min) / (hi - y_min) * (h - T - B)
    n_cat, n_ser = len(categories), len(series)
    slot = (w - L - R) / n_cat
    bw = slot * 0.78 / n_ser
    g = []
    for t in _nice_ticks(y_min, hi):
        g.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text class="t" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{_esc(fmt(t))}</text>')
    for i, cat in enumerate(categories):
        cx = L + slot * (i + 0.5)
        g.append(f'<text class="t" x="{cx:.1f}" y="{h - B + 18}" text-anchor="middle">{_esc(cat)}</text>')
        for j, (name, (vals, color)) in enumerate(series.items()):
            v = vals[i]
            if v is None or math.isnan(v):
                continue
            x0 = cx - slot * 0.39 + j * bw
            y0 = Y(max(v, y_min))
            n_txt = f" ({counts[i]} sinistres)" if counts else ""
            g.append(f'<g class="pt"><rect x="{x0:.1f}" y="{y0:.1f}" width="{bw * 0.92:.1f}" '
                     f'height="{h - B - y0:.1f}" fill="{color}" rx="1.5"/><title>{_esc(name)} — {_esc(cat)} : '
                     f'{_esc(fmt(v))}{_esc(n_txt)}</title></g>')
    g.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="{INK}" stroke-width="1.2"/>')
    if target:
        g.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(target[0]):.1f}" y2="{Y(target[0]):.1f}" stroke="{STAMP}" '
                 f'stroke-width="1.6" stroke-dasharray="6 4"/><text class="t halo" x="{L + 6}" '
                 f'y="{Y(target[0]) - 6:.1f}" text-anchor="start" style="fill:{STAMP};font-weight:600">'
                 f'{_esc(target[1])}</text>')
    g.append(f'<text class="t axis-title" transform="translate(13,{(T + h - B) / 2}) rotate(-90)" '
             f'text-anchor="middle">{_esc(y_label)}</text>')
    legend = [(n, c) for n, (_, c) in series.items()] if n_ser > 1 else None
    return _wrap("".join(g), title, legend, w, h)
