"""Analyse d'un scénario de distribution shift (notebook 06).

Pour un modèle et un scénario ("region" ou "age") :
  1. ampleur du décalage (AUC d'un classifieur "ID ou OOD ?") ;
  2. calibration de la fréquence sur ID vs OOD, avant/après temperature scaling ;
  3. couverture des fourchettes conformes sur ID vs OOD, et correction par
     prédiction conforme pondérée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import calibration as cal
from src import conformal as cp
from src import predictions

# variables qui définissent le scénario : on les retire du classifieur de poids
DEFINING = {"region": ("Region",), "age": ()}
LABELS = {"region": "Île-de-France (R11)", "age": "jeunes conducteurs (< 25 ans)"}


def load_scenario(model: str, scenario: str, data: pd.DataFrame) -> dict:
    names = predictions.SCENARIOS[scenario]
    return {k: predictions.load(model, v, data) for k, v in names.items()}


def frequency_table(s: dict) -> pd.DataFrame:
    """Calibration de P(sinistre) sur ID et OOD, brute puis recalibrée sur calib (ID)."""
    ts = cal.TemperatureScaling().fit(s["calib"]["p_claim"], s["calib"]["HasClaim"])
    pl = cal.PlattScaling().fit(s["calib"]["p_claim"], s["calib"]["HasClaim"])
    rows = {}
    for pop in ["test_id", "test_ood"]:
        p, y = s[pop]["p_claim"], s[pop]["HasClaim"]
        rows[(pop, "brut")] = cal.classification_metrics(p, y)
        rows[(pop, f"temperature (T={ts.T_:.2f})")] = cal.classification_metrics(ts.transform(p), y)
        rows[(pop, "Platt")] = cal.classification_metrics(pl.transform(p), y)
    tab = pd.DataFrame(rows).T
    tab["ratio_predit/observe"] = tab["p_moyen"] / tab["freq_observee"]
    return tab


def conformal_table(s: dict, scenario: str, alpha: float = 0.1):
    """Couverture des méthodes conformes sur ID, OOD, et OOD avec pondération."""
    cal_ = cp.single_claims(s["calib"])
    te_id = cp.single_claims(s["test_id"])
    te_ood = cp.single_claims(s["test_ood"])
    X_cal, X_ood = cp.shift_features(cal_, te_ood, exclude=DEFINING[scenario])
    w_cal, w_ood, auc = cp.fit_density_ratio(X_cal, X_ood)

    y_id, y_ood = te_id["AvgClaimAmount"], te_ood["AvgClaimAmount"]
    rows = {"Quantiles du modèle sans correction": {
        "test ID": cp.evaluate(y_id, te_id["sev_q05"], te_id["sev_q95"], alpha)["couverture_%"],
        "test OOD": cp.evaluate(y_ood, te_ood["sev_q05"], te_ood["sev_q95"], alpha)["couverture_%"],
        "test OOD + pondération": np.nan}}
    widths = {}
    for m in cp.METHODS:
        lo, hi, _ = cp.fit_predict(m, cal_, te_id, alpha)
        c_id = cp.evaluate(y_id, lo, hi, alpha)
        lo, hi, _ = cp.fit_predict(m, cal_, te_ood, alpha)
        c_ood = cp.evaluate(y_ood, lo, hi, alpha)
        lo, hi, _ = cp.fit_predict_weighted(m, cal_, te_ood, w_cal, w_ood, alpha)
        c_w = cp.evaluate(y_ood, lo, hi, alpha)
        rows[cp.METHOD_LABELS[m]] = {"test ID": c_id["couverture_%"], "test OOD": c_ood["couverture_%"],
                                     "test OOD + pondération": c_w["couverture_%"]}
        widths[cp.METHOD_LABELS[m]] = {"test ID": c_id["largeur_mediane"],
                                       "test OOD": c_ood["largeur_mediane"],
                                       "test OOD + pondération": c_w["largeur_mediane"]}
    return pd.DataFrame(rows).T, pd.DataFrame(widths).T, {"auc": auc, "w_cal": w_cal, "w_ood": w_ood,
                                                          "n_calib": len(cal_), "n_ood": len(te_ood)}


def epistemic_table(s: dict) -> pd.DataFrame | None:
    """Modèles bayésiens : l'incertitude sur p_claim augmente-t-elle hors distribution ?"""
    if "p_claim_sd" not in s["test_id"].columns:
        return None
    return pd.DataFrame({pop: {"sd_moyen_p_claim": s[pop]["p_claim_sd"].mean(),
                               "sd_relatif_moyen": (s[pop]["p_claim_sd"] / s[pop]["p_claim"]).mean()}
                         for pop in ["test_id", "test_ood"]}).T
