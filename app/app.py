"""Interface du projet : simulateur d'assuré + résultats (calibration, conforme, shift).

Lancer depuis la racine du projet :
    streamlit run app/app.py
(sous Windows : double-cliquer sur lancer_interface.bat)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config, data, demo  # noqa: E402

st.set_page_config(page_title="Coût de sinistre et incertitude", page_icon="🚗", layout="wide")
COLORS = ["#a0aec0", "#2b6cb0", "#2f855a"]


@st.cache_resource(show_spinner="Chargement des données et entraînement du modèle (environ 1 minute)...")
def load():
    df = data.build_dataframe()
    sim = demo.Simulator(df)
    freq = df["ClaimNb"].sum() / df["Exposure"].sum()
    return sim, {"p_moyen": 1 - np.exp(-freq), "cout_moyen": df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"].mean(),
                 "prime_moyenne": df["ClaimAmount"].sum() / df["Exposure"].sum()}


def euros(x: float) -> str:
    return f"{x:,.0f} €".replace(",", " ")


def show_figure(name: str, caption: str = ""):
    path = config.FIGURES_DIR / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"Figure {name} absente : lance d'abord `lancer_ma_partie.bat` (ou les notebooks).")


def show_table(name: str, **kwargs):
    path = config.RESULTS_DIR / f"{name}.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path, **kwargs).round(4))
    else:
        st.info(f"Tableau {name}.csv absent : lance d'abord `lancer_ma_partie.bat`.")


st.title("🚗 Prédiction du coût de sinistre avec quantification de l'incertitude")
st.caption("Projet PML & UQ (MSc2 AI, ECE) — jeu de données French MTPL (freMTPL2, 678 013 contrats)")

tab_sim, tab_cal, tab_conf, tab_shift, tab_about = st.tabs(
    ["🧮 Simulateur", "🎯 Calibration", "📏 Prédiction conforme", "🌍 Distribution shift", "ℹ️ Méthode"])

# =========================================================================== simulateur
with tab_sim:
    sim, ref = load()

    st.sidebar.header("Profil de l'assuré")
    r = sim.ranges
    profile = {
        "DrivAge": st.sidebar.slider("Âge du conducteur", 18, min(r["DrivAge"][1], 90), 40),
        "BonusMalus": st.sidebar.slider("Bonus-malus (50 = meilleur)", 50, min(r["BonusMalus"][1], 150), 50),
        "VehAge": st.sidebar.slider("Âge du véhicule (années)", 0, min(r["VehAge"][1], 25), 5),
        "VehPower": st.sidebar.slider("Puissance du véhicule", 4, min(r["VehPower"][1], 15), 6),
        "Density": st.sidebar.select_slider("Densité de la commune (hab/km²)",
                                            options=[10, 50, 100, 300, 500, 1000, 3000, 10000, 27000], value=500),
        "Area": st.sidebar.selectbox("Zone (A = rurale … F = très urbaine)", sim.choices["Area"],
                                     index=sim.choices["Area"].index("C") if "C" in sim.choices["Area"] else 0),
        "Region": st.sidebar.selectbox("Région", sim.choices["Region"],
                                       index=sim.choices["Region"].index("R24") if "R24" in sim.choices["Region"] else 0),
        "VehBrand": st.sidebar.selectbox("Marque du véhicule", sim.choices["VehBrand"],
                                         index=sim.choices["VehBrand"].index("B12") if "B12" in sim.choices["VehBrand"] else 0),
        "VehGas": st.sidebar.radio("Carburant", sim.choices["VehGas"], horizontal=True),
        "Exposure": 1.0,
    }
    couverture = st.sidebar.select_slider("Couverture demandée pour la fourchette", options=[80, 85, 90, 95], value=90)
    alpha = 1 - couverture / 100

    out = sim.predict(profile, alpha)

    c1, c2, c3 = st.columns(3)
    def vs_moyenne(v, m):
        return f"{100 * (v / m - 1):+.0f} % par rapport à la moyenne"

    c1.metric("Risque d'au moins un sinistre dans l'année", f"{100 * out['p_claim']:.1f} %",
              vs_moyenne(out["p_claim"], ref["p_moyen"]), delta_color="inverse")
    c2.metric("Coût moyen d'un sinistre", euros(out["mu_sev"]),
              vs_moyenne(out["mu_sev"], ref["cout_moyen"]), delta_color="inverse")
    c3.metric("Prime pure annuelle (coût attendu)", euros(out["prime_pure"]),
              vs_moyenne(out["prime_pure"], ref["prime_moyenne"]), delta_color="inverse")

    st.subheader(f"Si un sinistre arrive : combien coûtera-t-il ? (fourchette à {couverture} %)")
    iv = out["intervals"]
    rows = pd.DataFrame([{"Méthode": k, "Bas": euros(lo), "Haut": euros(hi), "Largeur": euros(hi - lo)}
                         for k, (lo, hi) in iv.items()])
    st.dataframe(rows, hide_index=True)

    x_max = max(hi for _, hi in iv.values()) * 1.15
    x, dens = sim.density_curve(out["mu_sev"], x_max)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(x, dens, color="#e2e8f0", label="loi prédite du coût (Gamma)")
    ymax = dens[5:].max() * 1.1 if len(dens) > 5 else dens.max()
    for i, (lab, (lo, hi)) in enumerate(iv.items()):
        y = ymax * (0.85 - 0.18 * i)
        ax.plot([lo, hi], [y, y], lw=5, color=COLORS[i], solid_capstyle="butt", label=lab)
    ax.axvline(out["mu_sev"], color="k", ls="--", lw=1, label=f"coût moyen prédit ({euros(out['mu_sev'])})")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, x_max)
    ax.set_yticks([])
    ax.set_xlabel("Coût d'un sinistre (€)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    st.pyplot(fig)

    st.markdown(f"""
**Comment lire** : la barre grise montre la fourchette donnée directement par le modèle. Elle n'a **aucune garantie** :
elle peut être trop large ou trop étroite (voir l'onglet Calibration).
La barre bleue est corrigée par **prédiction conforme** : on l'a ajustée sur des milliers de sinistres réels mis de côté,
pour qu'elle contienne le vrai coût dans **{couverture} % des cas**. La barre verte applique la même correction,
mais **tranche d'âge par tranche d'âge** (ici les {out['age_bin']} ans). La garantie vaut alors aussi pour les jeunes conducteurs,
pas seulement en moyenne.
""")
    st.caption("Modèle : GLM fréquence (Poisson) × sévérité (Gamma), entraîné sur 60 % des contrats ; marges conformes "
               "calculées sur 20 % (jeu de calibration). Le coût total annuel n'a pas de fourchette : 96 % des contrats "
               "coûtent 0 €, une fourchette dessus serait trompeuse (voir l'onglet Prédiction conforme).")

# =========================================================================== calibration
with tab_cal:
    st.header("Le modèle dit-il vrai ?")
    st.markdown("Quand le modèle annonce **5 % de risque**, observe-t-on bien **5 % de sinistres** ? "
                "Points sur la diagonale = modèle bien calibré.")
    col1, col2 = st.columns(2)
    with col1:
        show_figure("08_fiabilite_test", "Diagramme de fiabilité sur le jeu de test")
    with col2:
        show_figure("09_fiabilite_recalibration", "Avant / après temperature scaling et Platt scaling")
    st.subheader("Scores de calibration (plus petit = meilleur)")
    show_table("calibration_recalibration", index_col=[0, 1])
    st.subheader("Sévérité : les quantiles du coût sont-ils justes ?")
    show_table("calibration_severite", index_col=0)
    show_figure("10_pit_severite", "Histogramme PIT : le pic central correspond aux sinistres forfaitaires (~1 172 €)")

# =========================================================================== conforme
with tab_conf:
    st.header("Fourchettes garanties par prédiction conforme")
    st.markdown("Objectif : une fourchette qui contient le vrai coût d'un sinistre dans **90 %** des cas, "
                "**quel que soit le modèle**.")
    show_table("conformal_comparaison", index_col=0)
    col1, col2 = st.columns(2)
    with col1:
        show_figure("12_courbe_couverture", "Couverture obtenue vs demandée")
    with col2:
        show_figure("13_couverture_tirages", "200 découpages calibration/test au hasard")
    show_figure("11_exemples_fourchettes", "Fourchettes sur quelques sinistres du test")
    st.subheader("Limite : la garantie est vraie en moyenne, pas par groupe")
    show_figure("14_couverture_par_age", "Couverture par tranche d'âge (Mondrian = une marge par tranche)")

# =========================================================================== shift
with tab_shift:
    st.header("Et si les nouveaux assurés sont différents ?")
    st.markdown("Modèles entraînés **sans l'Île-de-France** ou **sans les moins de 25 ans**, puis testés sur ces populations.")
    show_table("shift_couverture", index_col=[0, 1])
    col1, col2 = st.columns(2)
    with col1:
        show_figure("17a_couverture_shift_region", "Île-de-France")
        show_figure("15a_fiabilite_shift_region", "Calibration : Île-de-France")
    with col2:
        show_figure("17b_couverture_shift_age", "Jeunes conducteurs")
        show_figure("15b_fiabilite_shift_age", "Calibration : jeunes conducteurs")
    st.subheader("Calibration de la fréquence sous shift")
    show_table("shift_calibration", index_col=[0, 1, 2])

# =========================================================================== méthode
with tab_about:
    st.header("Méthode en bref")
    st.markdown("""
1. **Données** : 678 013 contrats d'assurance auto (freMTPL2freq) et leurs sinistres (freMTPL2sev). 96 % des contrats n'ont aucun sinistre, et les coûts ont une queue lourde.
2. **Modèles** : fréquence avec une loi de Poisson (avec l'exposition) et sévérité avec une loi Gamma. On compare un GLM classique et des modèles bayésiens (PyMC, MCMC vs inférence variationnelle).
3. **Calibration** : diagramme de fiabilité, ECE, Brier, NLL, temperature et Platt scaling, PIT.
4. **Prédiction conforme** : split conformal, conformal relatif, CQR, CQR log, Mondrian. Garantie de couverture sous l'hypothèse d'échangeabilité.
5. **Distribution shift** : nouvelle région et jeunes conducteurs, puis correction par prédiction conforme pondérée.

Code et reproduction : voir le `README.md` du dépôt.
""")
