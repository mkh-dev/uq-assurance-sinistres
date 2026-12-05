"""Interface du projet : simulateur d'assuré + résultats (calibration, conforme, shift).

Lancer depuis la racine du projet :
    streamlit run app/app.py
(sous Windows : double-cliquer sur lancer_interface.bat)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import style  # noqa: E402
from src import config, data, demo  # noqa: E402

st.set_page_config(page_title="Attestation de risque — coût de sinistre", page_icon="🛡️", layout="wide")
st.markdown(style.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement des 678 013 contrats et entraînement du modèle (environ 1 minute)…")
def load():
    df = data.build_dataframe()
    sim = demo.Simulator(df)
    freq = df["ClaimNb"].sum() / df["Exposure"].sum()
    ref = {"p_moyen": 1 - np.exp(-freq), "freq_moyenne": freq,
           "cout_moyen": df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"].mean(),
           "prime_moyenne": df["ClaimAmount"].sum() / df["Exposure"].sum(),
           "n_train": len(data.split_data(df)["train"])}
    return sim, ref


def show_figure(name: str, caption: str = ""):
    path = config.FIGURES_DIR / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"La figure {name} n'existe pas encore. Lancez lancer_ma_partie.bat pour la produire.")


# Intitulés lisibles pour les tableaux produits par les notebooks
LABELS = {
    "ECE": "ECE", "Brier": "Brier", "NLL": "NLL", "p_moyen": "Risque moyen prédit",
    "freq_observee": "Fréquence observée", "ratio_predit/observe": "Prédit / observé",
    "couverture_%": "Couverture (%)", "largeur_moyenne": "Largeur moyenne (€)",
    "largeur_mediane": "Largeur médiane (€)", "winkler": "Score de Winkler (plus petit = mieux)",
    "n": "Sinistres testés", "marge": "Marge conforme", "largeur_moyenne_eur": "Largeur moyenne (€)",
    "glm_provisoire": "GLM (provisoire)", "glm": "GLM", "bayes_nuts": "Bayésien (MCMC)",
    "bayes_advi": "Bayésien (VI)", "region": "Île-de-France", "age": "Jeunes conducteurs",
    "test_id": "Test ID", "test_ood": "Test OOD", "brut": "Brut",
}


def show_table(name: str, **kwargs):
    path = config.RESULTS_DIR / f"{name}.csv"
    if not path.exists():
        st.info(f"Le tableau {name}.csv n'existe pas encore. Lancez lancer_ma_partie.bat pour le produire.")
        return
    df = pd.read_csv(path, **kwargs)
    df = df.rename(columns=LABELS, index=lambda i: LABELS.get(i, i) if isinstance(i, str) else i)
    if isinstance(df.index, pd.MultiIndex):
        df.index = df.index.set_levels([[LABELS.get(v, v) for v in lvl] for lvl in df.index.levels])
        df.index.names = [None] * df.index.nlevels
    else:
        df.index.name = None
    num = df.select_dtypes("number").columns
    # arrondi case par case : euros sans décimales, proportions et scores avec 4 décimales
    df[num] = df[num].apply(lambda col: col.map(lambda v: v if pd.isna(v) else (round(v) if abs(v) >= 100 else round(v, 4))))
    st.dataframe(df)


sim, ref = load()

# --------------------------------------------------------------------------- profil (barre latérale)
with st.sidebar:
    st.header("Profil de l'assuré")
    r, ch = sim.ranges, sim.choices

    def idx(options, value):
        return options.index(value) if value in options else 0

    profile = {
        "DrivAge": st.slider("Âge du conducteur", 18, min(r["DrivAge"][1], 90), 40),
        "BonusMalus": st.slider("Bonus-malus (50 = meilleur, 100 = neutre)", 50, min(r["BonusMalus"][1], 150), 50),
        "VehAge": st.slider("Âge du véhicule (années)", 0, min(r["VehAge"][1], 25), 5),
        "VehPower": st.slider("Puissance fiscale du véhicule", 4, min(r["VehPower"][1], 15), 6),
        "Density": st.select_slider("Densité de la commune (hab/km²)",
                                    options=[10, 50, 100, 300, 500, 1000, 3000, 10000, 27000], value=500),
        "Area": st.selectbox("Zone (A rurale … F très urbaine)", ch["Area"], index=idx(ch["Area"], "C")),
        "Region": st.selectbox("Région", ch["Region"], index=idx(ch["Region"], "R24")),
        "VehBrand": st.selectbox("Marque du véhicule", ch["VehBrand"], index=idx(ch["VehBrand"], "B12")),
        "VehGas": st.radio("Carburant", ch["VehGas"], horizontal=True, index=idx(ch["VehGas"], "Regular"),
                           format_func=lambda g: "Diesel" if g == "Diesel" else "Essence"),
        "Exposure": 1.0,
    }
    st.divider()
    couverture = st.select_slider("Couverture garantie des fourchettes", options=[80, 85, 90, 95], value=90,
                                  format_func=lambda c: f"{c} %")
    st.caption("Essayez un conducteur de 19 ans avec un bonus-malus de 100 : le risque grimpe "
               "et la fourchette garantie s'élargit.")

out = sim.predict(profile, 1 - couverture / 100)

tab_sim, tab_cal, tab_conf, tab_shift, tab_about = st.tabs(
    ["Simulateur", "Calibration", "Prédiction conforme", "Distribution shift", "Méthode"])

# --------------------------------------------------------------------------- simulateur
with tab_sim:
    st.markdown(style.certificate(profile, out, ref), unsafe_allow_html=True)
    st.markdown(style.fields(out, ref), unsafe_allow_html=True)
    st.markdown(style.ruler(out, couverture), unsafe_allow_html=True)
    raw_lo, raw_hi = out["intervals"]["Quantiles du modèle (sans correction)"]
    c_lo, c_hi = out["intervals"]["Prédiction conforme (CQR log)"]
    tendance = "rétrécit" if (c_hi - c_lo) < (raw_hi - raw_lo) else "élargit"
    st.markdown(style.note(
        f"La fourchette hachurée vient directement de la loi Gamma du modèle : rien ne garantit qu'elle contienne "
        f"le vrai coût {couverture} fois sur 100. La prédiction conforme la recale sur des milliers de sinistres "
        f"réels mis de côté : ici elle la <b>{tendance}</b>, pour atteindre exactement la couverture visée. "
        f"La version par tranche d'âge fait le même calage chez les {out['age_bin']} ans uniquement, pour que "
        f"la garantie tienne aussi pour les profils rares comme les jeunes conducteurs."), unsafe_allow_html=True)
    st.markdown('<div class="foot">Le coût total annuel n\'a pas de fourchette : 96 % des contrats coûtent 0 €, '
                'une fourchette à 90 % serait atteinte sans jamais contenir le coût des assurés sinistrés '
                '(voir l\'onglet Prédiction conforme).</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- calibration
with tab_cal:
    st.subheader("Le modèle annonce-t-il les bonnes probabilités ?")
    st.markdown("Quand il prédit 5 % de risque, observe-t-on 5 % de sinistres ? Les points sur la diagonale "
                "indiquent un modèle bien calibré.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("08_fiabilite_test", "Diagramme de fiabilité sur le jeu de test")
    with c2:
        show_figure("09_fiabilite_recalibration", "Avant et après temperature scaling et Platt scaling")
    st.markdown("#### Scores de calibration (plus petit = meilleur)")
    show_table("calibration_recalibration", index_col=[0, 1])
    st.markdown("#### Les quantiles du coût d'un sinistre sont-ils justes ?")
    show_table("calibration_severite", index_col=0)
    show_figure("10_pit_severite", "Histogramme PIT : le pic central correspond aux sinistres forfaitaires (~1 172 €)")

# --------------------------------------------------------------------------- conforme
with tab_conf:
    st.subheader("Des fourchettes avec une garantie de couverture")
    st.markdown("Objectif : contenir le vrai coût d'un sinistre dans 90 % des cas, quel que soit le modèle.")
    show_table("conformal_comparaison", index_col=0)
    c1, c2 = st.columns(2)
    with c1:
        show_figure("12_courbe_couverture", "Couverture obtenue selon la couverture demandée")
    with c2:
        show_figure("13_couverture_tirages", "200 découpages calibration / test tirés au hasard")
    show_figure("11_exemples_fourchettes", "Fourchettes sur des sinistres du jeu de test")
    st.markdown("#### La garantie vaut en moyenne, pas forcément pour chaque groupe")
    show_figure("14_couverture_par_age", "Couverture par tranche d'âge ; Mondrian calcule une marge par tranche")

# --------------------------------------------------------------------------- shift
with tab_shift:
    st.subheader("Et si les nouveaux assurés ne ressemblent pas aux anciens ?")
    st.markdown("Modèles entraînés sans l'Île-de-France ou sans les moins de 25 ans, puis testés sur ces populations.")
    show_table("shift_couverture", index_col=[0, 1])
    c1, c2 = st.columns(2)
    with c1:
        show_figure("17a_couverture_shift_region", "Île-de-France")
        show_figure("15a_fiabilite_shift_region", "Calibration en Île-de-France")
    with c2:
        show_figure("17b_couverture_shift_age", "Jeunes conducteurs")
        show_figure("15b_fiabilite_shift_age", "Calibration chez les jeunes conducteurs")
    st.markdown("#### Calibration de la fréquence sous distribution shift")
    show_table("shift_calibration", index_col=[0, 1, 2])

# --------------------------------------------------------------------------- méthode
with tab_about:
    st.subheader("Méthode")
    st.markdown("""
- **Données** : 678 013 contrats d'assurance auto (freMTPL2freq) et leurs sinistres (freMTPL2sev). 96 % des contrats n'ont aucun sinistre et les coûts ont une queue lourde.
- **Modèles** : fréquence avec une loi de Poisson (avec l'exposition) et sévérité avec une loi Gamma ; comparaison d'un GLM classique et de modèles bayésiens (PyMC, MCMC et inférence variationnelle).
- **Calibration** : diagramme de fiabilité, ECE, Brier, NLL, temperature scaling, Platt scaling, PIT.
- **Prédiction conforme** : split conformal, conformal relatif, CQR, CQR en échelle log, Mondrian. Couverture garantie sous l'hypothèse d'échangeabilité.
- **Distribution shift** : nouvelle région et jeunes conducteurs ; correction par prédiction conforme pondérée.

Le simulateur utilise le GLM (entraîné sur 60 % des contrats) et des marges conformes calculées sur 20 % des contrats, jamais sur le jeu de test.
Code et reproduction : `README.md` du dépôt.
""")
