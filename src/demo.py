"""Calculs du simulateur de l'interface (app/app.py), séparés de l'affichage
pour pouvoir être testés.

Pour un profil d'assuré, on renvoie :
  - la probabilité d'avoir au moins un sinistre dans l'année,
  - le coût moyen attendu d'un sinistre et la prime pure annuelle,
  - trois fourchettes à (1 - alpha) pour le coût d'un sinistre :
      * quantiles bruts de la loi Gamma du modèle,
      * CQR en échelle log (prédiction conforme, garantie marginale),
      * CQR log + Mondrian (une marge par tranche d'âge).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import conformal as cp
from src import data as d
from src.models_baseline import FreqSevGLM

DEFAULT_PROFILE = {"DrivAge": 40, "BonusMalus": 50, "VehAge": 5, "VehPower": 6,
                   "Density": 500, "Area": "C", "Region": "R24", "VehBrand": "B12",
                   "VehGas": "Regular", "Exposure": 1.0}


class Simulator:
    """GLM fréquence x sévérité entraîné sur le jeu train + marges conformes
    calculées sur le jeu de calibration (aucune donnée de test utilisée)."""

    def __init__(self, df: pd.DataFrame):
        s = d.split_data(df)
        self.model = FreqSevGLM().fit(s["train"])
        self.shape = 1.0 / self.model.dispersion_
        calib = self.model.predict(s["calib"]).set_index("IDpol")
        calib = calib.join(s["calib"][["ClaimNb", "AvgClaimAmount", "DrivAgeBin"]])
        self.calib = cp.single_claims(calib)
        self.choices = {c: sorted(df[c].astype(str).unique()) for c in
                        ["Area", "Region", "VehBrand", "VehGas"]}
        self.ranges = {c: (int(df[c].min()), int(df[c].quantile(0.999))) for c in
                       ["DrivAge", "BonusMalus", "VehAge", "VehPower", "Density"]}
        self._cache = {}

    # ---------------------------------------------------------------- marges
    def _scores(self, alpha: float) -> np.ndarray:
        """Scores CQR-log sur la calibration, avec les quantiles du modèle au niveau alpha."""
        if alpha not in self._cache:
            k, mu = self.shape, self.calib["mu_sev"].to_numpy()
            lo = stats.gamma.ppf(alpha / 2, a=k, scale=mu / k)
            hi = stats.gamma.ppf(1 - alpha / 2, a=k, scale=mu / k)
            self._cache[alpha] = cp.scores("cqr_log", self.calib["AvgClaimAmount"], mu, lo, hi)
        return self._cache[alpha]

    def margin(self, alpha: float, age_bin: str | None = None, min_size: int = 50) -> float:
        """Marge conforme CQR-log ; avec age_bin : marge Mondrian de cette tranche d'âge
        (marge globale si la tranche a moins de min_size sinistres de calibration)."""
        s = self._scores(alpha)
        if age_bin is not None:
            mask = (self.calib["DrivAgeBin"].astype(str) == str(age_bin)).to_numpy()
            if mask.sum() >= min_size:
                s = s[mask]
        return cp.conformal_quantile(s, alpha)

    # ---------------------------------------------------------------- prédiction
    def profile_frame(self, profile: dict) -> pd.DataFrame:
        p = {**DEFAULT_PROFILE, **profile}
        row = pd.DataFrame([p], index=pd.Index([0], name="IDpol"))
        return d.add_features(row)

    def predict(self, profile: dict, alpha: float = 0.1) -> dict:
        row = self.profile_frame(profile)
        pred = self.model.predict(row).iloc[0]
        mu, k = float(pred["mu_sev"]), self.shape
        g = stats.gamma(a=k, scale=mu / k)
        lo, hi = float(g.ppf(alpha / 2)), float(g.ppf(1 - alpha / 2))
        age_bin = str(row["DrivAgeBin"].iloc[0])
        q_all, q_age = self.margin(alpha), self.margin(alpha, age_bin)
        return {
            "p_claim": float(pred["p_claim"]),
            "freq_annuelle": float(pred["mu_freq"] / row["Exposure"].iloc[0]),
            "mu_sev": mu, "prime_pure": float(pred["mu_pp"]), "age_bin": age_bin,
            "marges": {"globale": q_all, "tranche_age": q_age},
            "intervals": {
                "Quantiles du modèle (sans correction)": (lo, hi),
                "Prédiction conforme (CQR log)": (lo * np.exp(-q_all), hi * np.exp(q_all)),
                "Conforme par tranche d'âge (Mondrian)": (lo * np.exp(-q_age), hi * np.exp(q_age)),
            },
        }

    def density_curve(self, mu: float, x_max: float, n: int = 400):
        x = np.linspace(1, x_max, n)
        return x, stats.gamma.pdf(x, a=self.shape, scale=mu / self.shape)


# ---------------------------------------------------------------------------
# Courbes "et si..." : un paramètre du profil varie, les autres restent fixes
# ---------------------------------------------------------------------------
def sensitivity(sim: Simulator, profile: dict, var: str, values) -> pd.DataFrame:
    rows = pd.concat([sim.profile_frame({**profile, var: v}) for v in values])
    rows.index = pd.Index(range(len(rows)), name="IDpol")
    pred = sim.model.predict(rows)
    return pd.DataFrame({var: list(values), "p_claim": pred["p_claim"].to_numpy(),
                         "mu_sev": pred["mu_sev"].to_numpy(), "prime_pure": pred["mu_pp"].to_numpy()})
