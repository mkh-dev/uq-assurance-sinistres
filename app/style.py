"""Identité visuelle de l'interface : univers des documents d'assurance auto
(carte verte, impression guillochée, tampon de garantie).

Tout le HTML est produit ici ; app.py ne fait qu'assembler.
"""
from __future__ import annotations

import math

PAPER, PAPER_2, INK, FOREST, SAGE, GREY, STAMP = (
    "#EEF3EA", "#E1EADB", "#1C2B24", "#2E6B4E", "#8FB59A", "#9AA79F", "#B23A2E")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stMarkdown {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
/* les icônes de Streamlit gardent leur police d'icônes */
[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"] {{
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}}
.stApp {{ background: {PAPER}; color: {INK}; }}
h1, h2, h3, h4 {{ font-family: 'Archivo', sans-serif !important; font-stretch: 118%; color: {INK}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: {PAPER_2}; border-right: 1px solid {SAGE}; }}
[data-testid="stSidebar"] h2 {{ font-size: 1.15rem; font-stretch: 125%; }}
.block-container {{ padding-top: 2rem; max-width: 1180px; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* onglets : comme des intercalaires de classeur (anciennes et nouvelles versions de Streamlit) */
[data-baseweb="tab-list"], [role="tablist"] {{ gap: 4px; border-bottom: 1.5px solid {FOREST}; }}
[data-baseweb="tab"], [role="tab"] {{
  background: {PAPER_2}; border: 1px solid {SAGE}; border-bottom: none;
  border-radius: 6px 6px 0 0; padding: 8px 18px !important; color: {INK}; margin-bottom: 0;
}}
[role="tab"] p, [data-baseweb="tab"] p {{ font-family: 'Archivo', sans-serif; font-stretch: 112%; font-weight: 600; }}
[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] {{ background: {FOREST}; border-color: {FOREST}; }}
[role="tab"][aria-selected="true"] p, [data-baseweb="tab"][aria-selected="true"] p {{ color: {PAPER}; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display: none; }}

.num {{ font-family: 'Archivo', sans-serif; font-variant-numeric: tabular-nums; font-stretch: 112%; }}

/* attestation (en-tête) */
.cert {{
  position: relative; overflow: hidden; background: #F7FAF4;
  border: 1.5px solid {FOREST}; outline: 1px solid {FOREST}; outline-offset: 4px;
  border-radius: 3px; padding: 28px 34px; margin: 6px 4px 30px;
  display: grid; grid-template-columns: 1.35fr 1fr; gap: 28px; align-items: center;
}}
.cert .guilloche {{ position: absolute; right: -90px; top: -120px; width: 560px; height: 560px; opacity: .8; pointer-events: none; }}
.cert h1 {{ font-size: 2.15rem; line-height: 1.08; margin: 0 0 10px; font-stretch: 125%; font-weight: 750; }}
.cert .who {{ font-size: 1.02rem; line-height: 1.55; max-width: 46ch; color: #33463C; }}
.cert .who b {{ color: {INK}; font-weight: 600; }}
.cert .ref {{ margin-top: 14px; font-size: .82rem; color: #5B6E63; }}
.risk {{ position: relative; z-index: 1; background: radial-gradient(closest-side, rgba(247,250,244,.95) 70%, rgba(247,250,244,0)); padding: 10px 8px; }}
.risk .big {{ font-size: 4.4rem; line-height: 1; font-weight: 800; color: {FOREST}; }}
.risk .lbl {{ font-size: .95rem; margin: 6px 0 14px; color: #33463C; }}
.gauge {{ position: relative; height: 10px; background: linear-gradient(90deg, {PAPER_2}, {SAGE}); border-radius: 5px; margin: 26px 0 8px; }}
.gauge .avg {{ position: absolute; top: -7px; width: 2px; height: 24px; background: {INK}; }}
.gauge .avg span {{ position: absolute; top: -21px; left: -60px; width: 120px; text-align: center; font-size: .75rem; color: {INK}; white-space: nowrap; }}
.gauge .me {{ position: absolute; top: -5px; width: 20px; height: 20px; margin-left: -10px; border-radius: 50%;
  background: {FOREST}; border: 3px solid #F7FAF4; box-shadow: 0 0 0 1.5px {FOREST};
  animation: slide .9s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes slide {{ from {{ left: 0; }} }}
.gauge-scale {{ display: flex; justify-content: space-between; font-size: .75rem; color: #5B6E63; }}

/* rubriques de l'attestation */
.fields {{ display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1.5px solid {FOREST}; border-bottom: 1px solid {SAGE}; margin: 0 4px 34px; }}
.field {{ padding: 16px 22px 18px; }}
.field + .field {{ border-left: 1px solid {SAGE}; }}
.field .k {{ font-size: .88rem; color: #4A5D52; display: flex; align-items: center; gap: 8px; }}
.field .k svg {{ width: 24px; height: 24px; flex: none; }}
.cert .title {{ display: flex; align-items: center; gap: 14px; margin-bottom: 10px; }}
.cert .title svg {{ width: 64px; height: 34px; flex: none; }}
.cert .title h1 {{ margin: 0; }}
.field .v {{ font-size: 2.05rem; font-weight: 700; margin: 2px 0 2px; color: {INK}; }}
.field .d {{ font-size: .84rem; }}
.up {{ color: {STAMP}; }} .down {{ color: {FOREST}; }}

/* réglette des coûts */
.ruler-wrap {{ margin: 4px 4px 8px; }}
.ruler-wrap h2 {{ font-size: 1.55rem; margin-bottom: 2px; }}
.ruler-wrap .sub {{ color: #4A5D52; margin-bottom: 18px; max-width: 72ch; }}
.ruler {{ position: relative; margin-left: 240px; margin-right: 160px; }}
.row {{ position: relative; height: 58px; }}
.row .name {{ position: absolute; left: -240px; width: 226px; top: 14px; font-size: .92rem; line-height: 1.2; }}
.row .name small {{ display: block; color: #5B6E63; font-size: .78rem; }}
.band {{ position: absolute; top: 18px; height: 16px; border-radius: 2px; transform-origin: left center;
  animation: grow .7s cubic-bezier(.2,.8,.2,1) both; }}
.row:nth-child(3) .band {{ animation-delay: .12s; }}
.row:nth-child(4) .band {{ animation-delay: .24s; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.band.raw {{ background: repeating-linear-gradient(135deg, {GREY} 0 6px, #B9C3BC 6px 12px); }}
.band.conf {{ background: {FOREST}; }}
.band.mond {{ background: {SAGE}; border: 1.5px solid {FOREST}; }}
.band .lo, .band .hi {{ position: absolute; top: 19px; font-size: .78rem; white-space: nowrap; color: {INK}; }}
.band .lo {{ left: 0; }} .band .hi {{ right: 0; }}
.axis {{ position: relative; height: 34px; border-top: 1.5px solid {INK}; margin-top: 10px; }}
.tick {{ position: absolute; top: -1px; height: 7px; border-left: 1px solid {INK}; }}
.tick span {{ position: absolute; top: 9px; left: -30px; width: 60px; text-align: center; font-size: .76rem; color: #4A5D52; }}
.tick.minor {{ height: 4px; border-color: #7D8C84; }}
.mean {{ position: absolute; top: -6px; bottom: 30px; border-left: 1.5px dashed {INK}; }}
.mean span {{ position: absolute; top: -18px; left: 6px; font-size: .76rem; white-space: nowrap; }}
.stamp {{
  position: absolute; top: 4px; padding: 3px 10px 2px; transform: rotate(-7deg);
  border: 2.5px double {STAMP}; color: {STAMP}; border-radius: 4px; background: rgba(238,243,234,.7);
  font-family: 'Archivo', sans-serif; font-stretch: 125%; font-weight: 800; font-size: .92rem; white-space: nowrap;
  animation: thump .45s cubic-bezier(.2,.9,.3,1.3) .75s both;
}}
@keyframes thump {{ from {{ transform: rotate(-7deg) scale(1.6); opacity: 0; }} to {{ transform: rotate(-7deg) scale(1); opacity: 1; }} }}
@media (prefers-reduced-motion: reduce) {{ .stamp, .band, .gauge .me {{ animation: none; }} }}

.note {{ border-left: 3px solid {FOREST}; padding: 10px 16px; background: #F7FAF4; margin: 22px 4px 8px; max-width: 78ch; line-height: 1.6; }}
.foot {{ color: #5B6E63; font-size: .82rem; margin: 10px 4px 0; max-width: 90ch; }}

@media (max-width: 900px) {{
  .cert {{ grid-template-columns: 1fr; }}
  .fields {{ grid-template-columns: 1fr; }}
  .field + .field {{ border-left: none; border-top: 1px solid {SAGE}; }}
  .ruler {{ margin-left: 0; margin-right: 8px; }}
  .row {{ height: 92px; }}
  .row .name {{ position: static; width: auto; padding-top: 6px; }}
  .band {{ top: 50px; }}
  .stamp {{ top: 2px; left: auto !important; right: 0; }}
  .tick.five span {{ display: none; }}
  .cert .guilloche {{ opacity: .3; }}
}}
</style>
"""


def _one_line(s: str) -> str:
    """Streamlit interprète le Markdown : une ligne indentée deviendrait un bloc de code."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def fr_num(x: float, dec: int = 0) -> str:
    s = f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")
    return s


def euros(x: float) -> str:
    return f"{fr_num(x)} €"


def pct(x: float, dec: int = 1) -> str:
    return f"{fr_num(100 * x, dec)} %"


def guilloche_svg() -> str:
    """Rosace guillochée (hypotrochoïdes superposées), comme sur une carte verte."""
    paths = []
    for i, d in enumerate([52, 60, 68, 76, 84, 92]):
        R, r = 150, 41 + (i % 2)
        pts = []
        for k in range(0, 2400):
            t = k / 2400 * 2 * math.pi * 41
            x = (R - r) * math.cos(t) + d * math.cos((R - r) / r * t)
            y = (R - r) * math.sin(t) - d * math.sin((R - r) / r * t)
            pts.append(f"{280 + x * 1.05:.1f},{280 + y * 1.05:.1f}")
        paths.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{SAGE if i % 2 else FOREST}" '
                     f'stroke-width="0.45" stroke-opacity="{0.55 if i % 2 else 0.35}"/>')
    return f'<svg class="guilloche" viewBox="0 0 560 560" aria-hidden="true">{"".join(paths)}</svg>'


GUILLOCHE = guilloche_svg()

_S = f'fill="none" stroke="{FOREST}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
ICON_CAR = (f'<svg viewBox="0 0 64 34" aria-hidden="true"><path {_S} d="M4 24 V19 Q4 16 8 15 L16 13 '
            f'L24 6 Q26 4 30 4 H42 Q45 4 47 6 L54 13 Q60 14 60 19 V24 H54"/><path {_S} d="M24 24 H40"/>'
            f'<path {_S} d="M18 13 H52 M33 5 V13"/><circle {_S} cx="17" cy="25" r="5"/><circle {_S} cx="47" cy="25" r="5"/>'
            f'<path {_S} d="M4 30 H60" stroke-dasharray="3 4" opacity=".6"/></svg>')
ICON_SINISTRE = (f'<svg viewBox="0 0 24 24" aria-hidden="true"><path {_S} d="M12 3 L22 20 H2 Z"/>'
                 f'<path {_S} d="M12 9 V14"/><circle cx="12" cy="17" r="1" fill="{FOREST}"/></svg>')
ICON_PRIME = (f'<svg viewBox="0 0 24 24" aria-hidden="true"><circle {_S} cx="12" cy="12" r="9.5"/>'
              f'<path {_S} d="M15.5 8.2 A4.5 4.5 0 1 0 15.5 15.8 M7 10.5 H13 M7 13.5 H13"/></svg>')
ICON_CALENDRIER = (f'<svg viewBox="0 0 24 24" aria-hidden="true"><rect {_S} x="3" y="5" width="18" height="16" rx="2"/>'
                   f'<path {_S} d="M3 10 H21 M8 3 V7 M16 3 V7"/><path {_S} d="M8 15 L11 17.5 L16 13"/></svg>')


def certificate(profile: dict, out: dict, ref: dict) -> str:
    p = profile
    who = (f"Conducteur de <b>{p['DrivAge']} ans</b>, bonus-malus <b>{p['BonusMalus']}</b>, "
           f"véhicule de <b>{p['VehAge']} an{'s' if p['VehAge'] > 1 else ''}</b> (puissance {p['VehPower']}, "
           f"{'diesel' if p['VehGas'] == 'Diesel' else 'essence'}, marque {p['VehBrand']}), "
           f"commune de <b>{fr_num(p['Density'])} hab/km²</b>, zone {p['Area']}, région {p['Region']}.")
    # jauge : échelle de 0 à 3x le risque moyen
    top = 3 * ref["p_moyen"]
    pos_me = min(out["p_claim"] / top, 1) * 100
    pos_avg = 100 / 3
    return _one_line(f"""
<div class="cert">
  {GUILLOCHE}
  <div style="position:relative;z-index:1">
    <div class="title">{ICON_CAR}<h1>Attestation de risque</h1></div>
    <div class="who">{who}</div>
    <div class="ref">Estimation d'un GLM fréquence × sévérité entraîné sur {fr_num(ref['n_train'])} contrats français (freMTPL2).
    Profil simulé pour une année complète d'assurance.</div>
  </div>
  <div class="risk">
    <div class="big num">{pct(out['p_claim'])}</div>
    <div class="lbl">de risque d'avoir au moins un sinistre dans l'année</div>
    <div class="gauge">
      <div class="avg" style="left:{pos_avg:.1f}%"><span>moyenne {pct(ref['p_moyen'])}</span></div>
      <div class="me" style="left:{pos_me:.1f}%"></div>
    </div>
    <div class="gauge-scale"><span>0 %</span><span>{pct(top, 0)} et plus</span></div>
  </div>
</div>
""")


def fields(out: dict, ref: dict) -> str:
    def delta(v, m):
        r = v / m - 1
        cls = "up" if r > 0 else "down"
        return f'<span class="{cls}">{"+" if r > 0 else "−"}{fr_num(abs(100 * r))} % par rapport à la moyenne</span>'

    items = [(ICON_SINISTRE, "Coût moyen d'un sinistre", euros(out["mu_sev"]), delta(out["mu_sev"], ref["cout_moyen"])),
             (ICON_PRIME, "Prime pure annuelle (coût attendu sur un an)", euros(out["prime_pure"]),
              delta(out["prime_pure"], ref["prime_moyenne"])),
             (ICON_CALENDRIER, "Nombre de sinistres attendu par an", fr_num(out["freq_annuelle"], 3),
              delta(out["freq_annuelle"], ref["freq_moyenne"]))]
    cells = "".join(f'<div class="field"><div class="k">{i}<span>{k}</span></div><div class="v num">{v}</div>'
                    f'<div class="d">{d}</div></div>' for i, k, v, d in items)
    return f'<div class="fields">{cells}</div>'


def ruler(out: dict, couverture: int) -> str:
    iv = out["intervals"]
    lo_all = min(lo for lo, _ in iv.values())
    hi_all = max(hi for _, hi in iv.values())
    x_min = 10 ** math.floor(math.log10(max(lo_all, 5)))
    x_max = 10 ** math.ceil(math.log10(hi_all * 1.05))

    def x(v):
        v = min(max(v, x_min), x_max)
        return 100 * (math.log10(v) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min))

    names = [("raw", "Modèle seul", "aucune garantie"),
             ("conf", "Prédiction conforme", f"garantie {couverture} % en moyenne"),
             ("mond", "Conforme par tranche d'âge", f"garantie {couverture} % chez les {out['age_bin']} ans")]
    rows = []
    for (cls, name, small), (lo, hi) in zip(names, iv.values()):
        stamp = (f'<div class="stamp" style="left:calc({x(hi):.1f}% + 14px)">Garanti à {couverture} %</div>'
                 if cls == "conf" else "")
        rows.append(f'<div class="row"><div class="name">{name}<small>{small}</small></div>'
                    f'<div class="band {cls}" style="left:{x(lo):.2f}%;width:{max(x(hi) - x(lo), 0.6):.2f}%">'
                    f'<span class="lo num">{euros(lo)}</span><span class="hi num">{euros(hi)}</span></div>{stamp}</div>')

    ticks = []
    e = int(math.log10(x_min))
    while 10 ** e <= x_max:
        for m in (1, 2, 5):
            v = m * 10 ** e
            if x_min <= v <= x_max:
                label = f"<span>{euros(v)}</span>" if m in (1, 5) else ""
                cls = {1: "", 2: " minor", 5: " five"}[m]
                ticks.append(f'<div class="tick{cls}" style="left:{x(v):.2f}%">{label}</div>')
        e += 1
    mean = (f'<div class="mean" style="left:{x(out["mu_sev"]):.2f}%">'
            f'<span>coût moyen prédit {euros(out["mu_sev"])}</span></div>')
    return _one_line(f"""
<div class="ruler-wrap">
  <h2>Si un sinistre survient, combien coûtera-t-il ?</h2>
  <div class="sub">Fourchettes de coût d'un sinistre pour ce profil, sur une échelle logarithmique.
  Seules les fourchettes conformes ont une garantie de couverture, établie sur des sinistres réels mis de côté.</div>
  <div class="ruler">{mean}{''.join(rows)}<div class="axis">{''.join(ticks)}</div></div>
</div>
""")


def note(text: str) -> str:
    return f'<div class="note">{text}</div>'
