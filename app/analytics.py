"""Calculs des onglets interactifs (sans Streamlit, donc testables)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import calibration as cal
from src import conformal as cp
from src import predictions, shift

MODEL_LABELS = {"glm_provisoire": "GLM (provisoire)", "glm": "GLM", "bayes_nuts": "Bayésien (MCMC)",
                "bayes_advi": "Bayésien (VI)"}
METHOD_LABELS = {"absolu": "Marge en euros", "relatif": "Marge relative",
                 "cqr": "CQR", "cqr_log": "CQR échelle log"}
AGE_ORDER = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]


def model_label(m: str) -> str:
    return MODEL_LABELS.get(m, m)


def load_split(model: str, split: str, df: pd.DataFrame) -> pd.DataFrame:
    return predictions.load(model, split, df)


def reliability(model: str, df: pd.DataFrame, recal: str = "brut", n_bins: int = 12) -> tuple[pd.DataFrame, dict]:
    """Table de fiabilité sur le test, après recalibration éventuelle ajustée sur calib."""
    c, t = load_split(model, "calib", df), load_split(model, "test", df)
    p = t["p_claim"].to_numpy()
    info = {}
    if recal == "temperature":
        ts = cal.TemperatureScaling().fit(c["p_claim"], c["HasClaim"])
        p, info["T"] = ts.transform(p), ts.T_
    elif recal == "platt":
        p = cal.PlattScaling().fit(c["p_claim"], c["HasClaim"]).transform(p)
    tab = cal.reliability_table(p, t["HasClaim"], n_bins)
    info.update(cal.classification_metrics(p, t["HasClaim"], n_bins))
    return tab, info


def conformal_live(model: str, df: pd.DataFrame, alpha: float, methods: list[str]) -> dict:
    """Couverture globale et par tranche d'âge pour chaque méthode, au niveau alpha."""
    c = cp.single_claims(load_split(model, "calib", df))
    t = cp.single_claims(load_split(model, "test", df))
    y = t["AvgClaimAmount"].to_numpy()
    out = {"global": {}, "par_age": {}, "n_test": len(t)}
    for m in methods:
        if m == "mondrian":
            lo, hi, _ = cp.fit_predict_mondrian("cqr_log", c, t, "DrivAgeBin", alpha)
            label = "CQR log + Mondrian"
        else:
            lo, hi, _ = cp.fit_predict(m, c, t, alpha)
            label = METHOD_LABELS[m]
        out["global"][label] = cp.evaluate(y, lo, hi, alpha)
        g = cp.coverage_by_group(y, lo, hi, t["DrivAgeBin"].astype(str))
        out["par_age"][label] = g.reindex([a for a in AGE_ORDER if a in g.index])
    raw = cp.evaluate(y, t["sev_q05"], t["sev_q95"], 0.1)
    out["brut_90"] = raw
    return out


def shift_live(model: str, df: pd.DataFrame, scenario: str, alpha: float = 0.1) -> dict:
    s = shift.load_scenario(model, scenario, df)
    cov, width, info = shift.conformal_table(s, scenario, alpha)
    freq = shift.frequency_table(s)
    return {"couverture": cov, "largeur": width, "auc": info["auc"], "n_ood": info["n_ood"],
            "freq": freq}


def sensitivity(sim, profile: dict, var: str, values) -> pd.DataFrame:
    """Courbe "et si..." : un paramètre du profil varie, les autres restent fixes."""
    rows = pd.concat([sim.profile_frame({**profile, var: v}) for v in values])
    rows.index = pd.Index(range(len(rows)), name="IDpol")
    pred = sim.model.predict(rows)
    return pd.DataFrame({var: list(values), "p_claim": pred["p_claim"].to_numpy(),
                         "mu_sev": pred["mu_sev"].to_numpy(), "prime_pure": pred["mu_pp"].to_numpy()})
