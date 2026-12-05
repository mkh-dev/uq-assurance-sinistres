"""Interface du projet : simulateur d'assuré + résultats interactifs
(calibration, prédiction conforme, distribution shift).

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

import analytics  # noqa: E402
import charts  # noqa: E402
import style  # noqa: E402
from src import config, data, demo, models_baseline, predictions  # noqa: E402

st.set_page_config(page_title="Attestation de risque — coût de sinistre", page_icon="🛡️", layout="wide")
st.markdown(style.CSS + charts.CHART_CSS, unsafe_allow_html=True)
C = charts.SERIES_COLORS


# --------------------------------------------------------------------------- données (en cache)
@st.cache_resource(show_spinner="Chargement des 678 013 contrats et entraînement du modèle (environ 1 minute)…")
def load():
    df = data.build_dataframe()
    if not predictions.path("glm_provisoire", "test_ood_age").exists():
        models_baseline.run_all(df, verbose=False)
    sim = demo.Simulator(df)
    freq = df["ClaimNb"].sum() / df["Exposure"].sum()
    ref = {"p_moyen": 1 - np.exp(-freq), "freq_moyenne": freq,
           "cout_moyen": df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"].mean(),
           "prime_moyenne": df["ClaimAmount"].sum() / df["Exposure"].sum(),
           "n_train": len(data.split_data(df)["train"])}
    return df, sim, ref


@st.cache_data(show_spinner=False)
def cached_reliability(model, recal, n_bins):
    return analytics.reliability(model, DF, recal, n_bins)


@st.cache_data(show_spinner=False)
def cached_conformal(model, alpha, methods):
    return analytics.conformal_live(model, DF, alpha, list(methods))


@st.cache_data(show_spinner="Estimation du décalage entre populations…")
def cached_shift(model, scenario):
    return analytics.shift_live(model, DF, scenario)


@st.cache_data(show_spinner=False)
def cached_sensitivity(profile_items, var, values):
    return analytics.sensitivity(SIM, dict(profile_items), var, values)


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def show_figure(name: str, caption: str = ""):
    path = config.FIGURES_DIR / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"La figure {name} n'existe pas encore. Lancez lancer_ma_partie.bat pour la produire.")


def metric_row(items: list[tuple[str, str, str]]):
    """Rangée de rubriques (même style que l'attestation) : (titre, valeur, commentaire)."""
    cells = "".join(f'<div class="field"><div class="k"><span>{k}</span></div><div class="v num">{v}</div>'
                    f'<div class="d">{d}</div></div>' for k, v, d in items)
    html(f'<div class="fields" style="grid-template-columns:repeat({len(items)},1fr)">{cells}</div>')


DF, SIM, REF = load()
MODELS = predictions.available_models("test") or ["glm_provisoire"]

# --------------------------------------------------------------------------- profil (barre latérale)
with st.sidebar:
    st.header("Profil de l'assuré")
    r, ch = SIM.ranges, SIM.choices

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

out = SIM.predict(profile, 1 - couverture / 100)

tab_sim, tab_cal, tab_conf, tab_shift, tab_about = st.tabs(
    ["Simulateur", "Calibration", "Prédiction conforme", "Distribution shift", "Méthode"])

# =========================================================================== simulateur
with tab_sim:
    html(style.certificate(profile, out, REF))
    html(style.fields(out, REF))
    html(style.ruler(out, couverture))
    raw_lo, raw_hi = out["intervals"]["Quantiles du modèle (sans correction)"]
    c_lo, c_hi = out["intervals"]["Prédiction conforme (CQR log)"]
    tendance = "rétrécit" if (c_hi - c_lo) < (raw_hi - raw_lo) else "élargit"
    html(style.note(
        f"La fourchette hachurée vient directement de la loi Gamma du modèle : rien ne garantit qu'elle contienne "
        f"le vrai coût {couverture} fois sur 100. La prédiction conforme la recale sur des milliers de sinistres "
        f"réels mis de côté : ici elle la <b>{tendance}</b>, pour atteindre exactement la couverture visée. "
        f"La version par tranche d'âge fait le même calage chez les {out['age_bin']} ans uniquement, pour que "
        f"la garantie tienne aussi pour les profils rares comme les jeunes conducteurs."))

    st.markdown("### Et si le profil changeait ?")
    st.caption("Tout le reste du profil est fixé. Survolez les points pour lire les valeurs.")
    items = tuple(sorted((k, v) for k, v in profile.items()))
    ages = tuple(range(18, 86, 3))
    bms = tuple(range(50, 151, 5))
    sa = cached_sensitivity(items, "DrivAge", ages)
    sb = cached_sensitivity(items, "BonusMalus", bms)
    c1, c2 = st.columns(2)
    with c1:
        html(charts.line_chart(list(ages), {"Risque d'au moins un sinistre": (list(100 * sa["p_claim"]), C[0])},
                               title="Selon l'âge du conducteur", x_label="Âge (ans)", y_label="Risque (%)",
                               y_fmt=lambda v: f"{style.fr_num(v, 1)} %", y_min=0,
                               highlight=(profile["DrivAge"], 100 * out["p_claim"], f"{style.pct(out['p_claim'])}"),
                               ref=(100 * REF["p_moyen"], "moyenne")))
    with c2:
        html(charts.line_chart(list(bms), {"Prime pure annuelle": (list(sb["prime_pure"]), C[1])},
                               title="Selon le bonus-malus", x_label="Bonus-malus", y_label="Prime pure (€)",
                               y_fmt=lambda v: style.euros(v), y_min=0,
                               highlight=(profile["BonusMalus"], out["prime_pure"], style.euros(out["prime_pure"])),
                               ref=(REF["prime_moyenne"], "moyenne")))
    html('<div class="foot">Le coût total annuel n\'a pas de fourchette : 96 % des contrats coûtent 0 €, '
         'une fourchette à 90 % serait atteinte sans jamais contenir le coût des assurés sinistrés '
         '(voir l\'onglet Prédiction conforme).</div>')

# =========================================================================== calibration
with tab_cal:
    st.subheader("Le modèle annonce-t-il les bonnes probabilités ?")
    st.markdown("Quand il prédit 5 % de risque, observe-t-on 5 % de sinistres ? Les points sur la diagonale "
                "indiquent un modèle bien calibré.")
    k1, k2, k3 = st.columns([1.2, 1.4, 1])
    model_c = k1.selectbox("Modèle", MODELS, format_func=analytics.model_label, key="cal_model")
    recal = k2.radio("Recalibration (ajustée sur le jeu de calibration)", ["brut", "temperature", "platt"],
                     horizontal=True, format_func=lambda x: {"brut": "Aucune", "temperature": "Temperature",
                                                             "platt": "Platt"}[x])
    n_bins = k3.slider("Nombre de groupes", 6, 20, 12)
    tab_b, info_b = cached_reliability(model_c, "brut", n_bins)
    tab_r, info_r = cached_reliability(model_c, recal, n_bins)
    metric_row([
        ("ECE (écart moyen prédit / observé)", style.fr_num(100 * info_r["ECE"], 2) + " pts",
         "plus petit = mieux" if recal == "brut" else f"sans recalibration : {style.fr_num(100 * info_b['ECE'], 2)} pts"),
        ("Score de Brier", style.fr_num(info_r["Brier"], 4), f"sans recalibration : {style.fr_num(info_b['Brier'], 4)}"),
        ("NLL (log-loss)", style.fr_num(info_r["NLL"], 4), f"sans recalibration : {style.fr_num(info_b['NLL'], 4)}"),
        ("Risque moyen prédit / observé", f"{style.pct(info_r['p_moyen'], 2)} / {style.pct(info_r['freq_observee'], 2)}",
         f"température T = {style.fr_num(info_r['T'], 3)}" if "T" in info_r else "jeu de test"),
    ])
    pct_fmt = lambda v: f"{style.fr_num(v, 1)} %"

    def reliability_chart(tab, name, color, title):
        return charts.line_chart(list(100 * tab["p_moyen"]), {name: (list(100 * tab["freq_observee"]), color)},
                                 errors={name: (list(100 * tab["ic_bas"]), list(100 * tab["ic_haut"]))},
                                 diagonal=True, title=title, x_label="Risque prédit (%)",
                                 y_label="Fréquence observée (%)", y_fmt=pct_fmt, x_fmt=pct_fmt, w=760, h=380)

    if recal == "brut":
        html(reliability_chart(tab_b, "Sans recalibration", C[2], "Diagramme de fiabilité (jeu de test)"))
    else:
        nom = {"temperature": "temperature scaling", "platt": "Platt scaling"}[recal]
        c1, c2 = st.columns(2)
        with c1:
            html(reliability_chart(tab_b, "Sans recalibration", C[2], "Sans recalibration"))
        with c2:
            html(reliability_chart(tab_r, f"Après {nom}", C[0], f"Après {nom}"))
    st.caption("Barres verticales : incertitude due au nombre de contrats dans chaque groupe (intervalle à 95 %). "
               "Un point dont la barre touche la diagonale n'est pas significativement mal calibré.")
    st.markdown("#### Les quantiles du coût d'un sinistre sont-ils justes ?")
    show_figure("10_pit_severite", "Histogramme PIT : le pic central correspond aux sinistres forfaitaires (~1 172 €)")

# =========================================================================== conforme
with tab_conf:
    st.subheader("Des fourchettes avec une garantie de couverture")
    st.markdown("Choisissez la couverture visée : la prédiction conforme recalcule les marges en direct "
                "sur le jeu de calibration, puis on mesure ce qui se passe sur le jeu de test.")
    k1, k2, k3 = st.columns([1, 1.2, 2])
    model_k = k1.selectbox("Modèle", MODELS, format_func=analytics.model_label, key="conf_model")
    cov_target = k2.slider("Couverture visée (%)", 50, 95, 90, 5)
    methods = k3.multiselect("Méthodes", ["absolu", "relatif", "cqr", "cqr_log", "mondrian"],
                             default=["absolu", "cqr_log", "mondrian"],
                             format_func=lambda m: {**analytics.METHOD_LABELS, "mondrian": "CQR log + Mondrian"}[m])
    if not methods:
        st.info("Choisissez au moins une méthode.")
    else:
        res = cached_conformal(model_k, round(1 - cov_target / 100, 2), tuple(methods))
        glob = res["global"]
        metric_row([(name, f"{style.fr_num(v['couverture_%'], 1)} %",
                     f"largeur médiane {style.euros(v['largeur_mediane'])}") for name, v in glob.items()])
        ages = list(next(iter(res["par_age"].values())).index)
        counts = list(next(iter(res["par_age"].values()))["n"])
        series = {name: (list(tab["couverture_pct"]), C[i % len(C)]) for i, (name, tab) in enumerate(res["par_age"].items())}
        html(charts.grouped_bars(ages, series, title="Couverture par tranche d'âge du conducteur",
                                 y_label="Couverture (%)", target=(cov_target, f"cible {cov_target} %"),
                                 y_min=max(0, min(cov_target - 40, 40)), y_max=100, counts=counts,
                                 fmt=lambda v: f"{style.fr_num(v, 1)} %", w=900, h=340))
        st.caption(f"{res['n_test']} sinistres de test. La garantie conforme porte sur la moyenne de tous les sinistres : "
                   "une tranche peut rester sous la cible. Mondrian calcule une marge par tranche pour corriger ça. "
                   f"Pour comparaison, les quantiles bruts du modèle à 90 % couvrent "
                   f"{style.fr_num(res['brut_90']['couverture_%'], 1)} % des sinistres.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("12_courbe_couverture", "Couverture obtenue selon la couverture demandée")
    with c2:
        show_figure("13_couverture_tirages", "200 découpages calibration / test tirés au hasard")
    show_figure("11_exemples_fourchettes", "Fourchettes sur des sinistres du jeu de test")

# =========================================================================== shift
with tab_shift:
    st.subheader("Et si les nouveaux assurés ne ressemblent pas aux anciens ?")
    st.markdown("Le modèle est entraîné et calibré **sans** une population, puis testé dessus.")
    k1, k2 = st.columns([1.4, 1])
    scen = k1.radio("Population jamais vue à l'entraînement", ["age", "region"], horizontal=True,
                    format_func=lambda s: {"age": "Jeunes conducteurs (< 25 ans)", "region": "Île-de-France"}[s])
    model_s = k2.selectbox("Modèle", MODELS, format_func=analytics.model_label, key="shift_model")
    sh = cached_shift(model_s, scen)
    f = sh["freq"]
    r_id = f.loc[("test_id", "brut"), "ratio_predit/observe"]
    r_ood = f.loc[("test_ood", "brut"), "ratio_predit/observe"]
    cq = sh["couverture"].loc["CQR (échelle log)"]
    metric_row([
        ("Risque prédit / observé, population connue", style.fr_num(r_id, 2), "1 = juste en moyenne"),
        ("Risque prédit / observé, nouvelle population", style.fr_num(r_ood, 2),
         "le modèle sous-estime le risque" if r_ood < 0.95 else
         ("le modèle surestime le risque" if r_ood > 1.05 else "proche de 1")),
        ("Couverture CQR log, nouvelle population", f"{style.fr_num(cq['test OOD'], 1)} %",
         f"{style.fr_num(cq['test OOD + pondération'], 1)} % avec pondération"),
        ("Écart entre les populations (AUC)", style.fr_num(sh["auc"], 2),
         "0,5 = identiques, 1 = totalement différentes"),
    ])
    cov = sh["couverture"].drop(index="Quantiles du modèle sans correction")
    cats = [c.replace(" (marge en €)", "").replace(" (marge en %)", "").replace("Conformal", "Conforme")
            for c in cov.index]
    series = {"Population connue": (list(cov["test ID"]), C[2]),
              "Nouvelle population": (list(cov["test OOD"]), C[1]),
              "Nouvelle population + pondération": (list(cov["test OOD + pondération"]), C[0])}
    html(charts.grouped_bars(cats, series, title="Couverture des fourchettes à 90 %", y_label="Couverture (%)",
                             target=(90, "cible 90 %"), y_min=70, y_max=100,
                             fmt=lambda v: f"{style.fr_num(v, 1)} %", w=900, h=330))
    st.caption("La garantie conforme suppose que les nouveaux assurés ressemblent à ceux de la calibration. "
               "La pondération redonne plus de poids aux sinistres de calibration qui ressemblent à la nouvelle "
               "population ; elle ne peut rien quand cette population est totalement absente des données.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("15b_fiabilite_shift_age", "Calibration chez les jeunes conducteurs")
    with c2:
        show_figure("15a_fiabilite_shift_region", "Calibration en Île-de-France")

# =========================================================================== méthode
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
    c1, c2 = st.columns(2)
    with c1:
        show_figure("03_severite", "Coût d'un sinistre : queue lourde et pic des forfaits")
    with c2:
        show_figure("04_concentration", "1 % des sinistres pèse 29 % du coût total")
