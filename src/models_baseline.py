"""GLM PROVISOIRE (fréquence Poisson × sévérité Gamma) pour avancer la partie
calibration / intervalles conformes sans attendre les modèles du Membre 2.

Il écrit ses prédictions sous le nom de modèle "glm_provisoire", au format
commun (voir src/predictions.py). Quand les vrais modèles arrivent
(glm, bayes_nuts, bayes_advi), les notebooks 04 à 06 les prennent
automatiquement en plus de celui-ci.

Lancer :  python -m src.models_baseline
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.pipeline import make_pipeline

from src import data as d
from src import predictions

MODEL_NAME = "glm_provisoire"


def gamma_shape_mle(ratios) -> float:
    """Forme k de la loi Gamma(k, moyenne 1) qui maximise la vraisemblance des ratios y / mu."""
    r = np.asarray(ratios, float)
    r = r[r > 0]
    mean_log, mean_r = np.mean(np.log(r)), np.mean(r)

    def nll(log_k):
        k = np.exp(log_k)
        return -(k * np.log(k) + (k - 1) * mean_log - k * mean_r - special.gammaln(k))

    res = optimize.minimize_scalar(nll, bounds=(-6, 6), method="bounded")
    return float(np.exp(res.x))


class FreqSevGLM:
    """Fréquence : Poisson avec exposition ; sévérité : Gamma (lien log)."""

    def __init__(self, alpha_freq: float = 1e-4, alpha_sev: float = 1e-2):
        self.freq = make_pipeline(d.get_preprocessor(),
                                  PoissonRegressor(alpha=alpha_freq, max_iter=1000))
        self.sev = make_pipeline(d.get_preprocessor(),
                                 GammaRegressor(alpha=alpha_sev, max_iter=1000))
        self.dispersion_ = None

    def fit(self, train: pd.DataFrame) -> "FreqSevGLM":
        t0 = time.perf_counter()
        # Poisson sur le taux annuel, pondéré par l'exposition
        # (équivalent à un offset log(Exposure))
        self.freq.fit(train, train["Frequency"],
                      poissonregressor__sample_weight=train["Exposure"])
        sev = d.severity_subset(train)
        # Gamma sur le coût moyen, pondéré par le nombre de sinistres
        self.sev.fit(sev, sev["AvgClaimAmount"], gammaregressor__sample_weight=sev["ClaimNb"])
        # Forme de la Gamma (= 1 / dispersion), estimée par MAXIMUM DE VRAISEMBLANCE sur
        # les ratios y / mu. L'estimateur classique de Pearson est très sensible aux
        # sinistres extrêmes (queue lourde) : sur ces données il donne une dispersion
        # ~10x trop grande et des quantiles absurdes. On garde les deux pour le rapport.
        mu = self.sev.predict(sev)
        y = sev["AvgClaimAmount"].to_numpy()
        w = sev["ClaimNb"].to_numpy()
        n_params = self.sev[-1].coef_.size + 1
        self.dispersion_pearson_ = float(np.sum(w * (y - mu) ** 2 / mu ** 2) / (len(sev) - n_params))
        self.shape_ = gamma_shape_mle(y / mu)
        self.dispersion_ = 1.0 / self.shape_
        self.fit_time_ = time.perf_counter() - t0
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        rate = self.freq.predict(df)                # sinistres / an
        mu_freq = rate * df["Exposure"].to_numpy()  # sur la période du contrat
        mu_sev = self.sev.predict(df)
        shape = 1.0 / self.dispersion_
        gamma = stats.gamma(a=shape, scale=mu_sev / shape)
        return pd.DataFrame({
            "IDpol": df.index.to_numpy(),
            "p_claim": 1.0 - np.exp(-mu_freq),
            "mu_freq": mu_freq,
            "mu_sev": mu_sev,
            "sev_q05": gamma.ppf(0.05),
            "sev_q50": gamma.ppf(0.50),
            "sev_q95": gamma.ppf(0.95),
            "mu_pp": rate * mu_sev,
            "sev_shape": shape,
        })


def run_all(data: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    """Entraîne le GLM provisoire pour chaque scénario et écrit les CSV."""
    if data is None:
        data = d.build_dataframe()
    info = {}

    # 1) Découpage principal
    s = d.split_data(data)
    m = FreqSevGLM().fit(s["train"])
    for split in ["calib", "test"]:
        predictions.save(m.predict(s[split]), MODEL_NAME, split)
    info["principal"] = {"temps_s": m.fit_time_, "forme_gamma_MLE": m.shape_,
                         "dispersion_MLE": m.dispersion_, "dispersion_Pearson": m.dispersion_pearson_}

    # 2) Scénarios de distribution shift
    for kind, names in [("region", ("calib_shift", "test_id", "test_ood")),
                        ("age", ("calib_shift_age", "test_id_age", "test_ood_age"))]:
        s = d.make_shift_split(data, kind=kind)
        m = FreqSevGLM().fit(s["train"])
        for split, out in zip(["calib", "test_id", "test_ood"], names):
            predictions.save(m.predict(s[split]), MODEL_NAME, out)
        info[kind] = {"temps_s": m.fit_time_, "forme_gamma_MLE": m.shape_,
                      "dispersion_MLE": m.dispersion_, "dispersion_Pearson": m.dispersion_pearson_}

    if verbose:
        print(pd.DataFrame(info).T.round(3).to_string())
        print(f"Prédictions écrites dans {predictions.PRED_DIR}")
    return info


if __name__ == "__main__":
    run_all()
