"""Calibration des probabilités et des quantiles prédits.

Deux questions :
1. Partie FRÉQUENCE (classification "au moins un sinistre ?") :
   quand le modèle annonce p = 5 %, observe-t-on bien ~5 % de sinistres ?
   -> diagramme de fiabilité, ECE, Brier, NLL, temperature scaling.
2. Partie SÉVÉRITÉ (régression du coût d'un sinistre) :
   le quantile à 95 % est-il dépassé dans ~5 % des cas ?
   -> calibration des quantiles, histogramme PIT.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

EPS = 1e-12


# ---------------------------------------------------------------------------
# Métriques pour une probabilité (classification binaire)
# ---------------------------------------------------------------------------
def reliability_table(p, y, n_bins: int = 15, strategy: str = "quantile") -> pd.DataFrame:
    """Regroupe les contrats par niveau de probabilité prédite.

    strategy="quantile" : chaque groupe contient le même nombre de contrats.
    C'est indispensable ici : presque toutes les probabilités sont < 15 %,
    des groupes de largeur fixe (0-10 %, 10-20 %...) seraient presque tous vides.
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": idx, "p": p, "y": y})
    tab = df.groupby("bin").agg(p_moyen=("p", "mean"), freq_observee=("y", "mean"),
                                n=("y", "size"))
    # intervalle de confiance à 95 % de la fréquence observée (approximation normale)
    se = np.sqrt(tab["freq_observee"] * (1 - tab["freq_observee"]) / tab["n"])
    tab["ic_bas"] = (tab["freq_observee"] - 1.96 * se).clip(lower=0)
    tab["ic_haut"] = tab["freq_observee"] + 1.96 * se
    return tab


def ece(p, y, n_bins: int = 15, strategy: str = "quantile") -> float:
    """Expected Calibration Error = écart moyen |prédit - observé|, pondéré par la taille des groupes."""
    tab = reliability_table(p, y, n_bins, strategy)
    return float(np.sum(tab["n"] * np.abs(tab["p_moyen"] - tab["freq_observee"])) / tab["n"].sum())


def brier(p, y) -> float:
    """Score de Brier = moyenne de (p - y)². Plus petit = mieux."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def nll_bernoulli(p, y) -> float:
    """Log-loss (NLL) : pénalise fortement une confiance excessive. Plus petit = mieux."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nll_poisson(mu, k) -> float:
    """NLL du nombre de sinistres sous une loi de Poisson de moyenne mu."""
    mu = np.clip(np.asarray(mu, float), EPS, None)
    return float(-np.mean(stats.poisson.logpmf(np.asarray(k), mu)))


def classification_metrics(p, y, n_bins: int = 15) -> dict:
    return {"ECE": ece(p, y, n_bins), "Brier": brier(p, y), "NLL": nll_bernoulli(p, y),
            "p_moyen": float(np.mean(p)), "freq_observee": float(np.mean(y))}


# ---------------------------------------------------------------------------
# Recalibration
# ---------------------------------------------------------------------------
class TemperatureScaling:
    """p_calibré = sigmoïde(logit(p) / T).

    T > 1 : le modèle était trop sûr de lui, on rapproche les probabilités
    les unes des autres. T < 1 : l'inverse. T est choisi pour minimiser
    la NLL sur le jeu de CALIBRATION (jamais sur le test).
    Limite : T ne corrige pas un biais global (toutes les probabilités
    trop hautes ou trop basses), d'où la variante PlattScaling ci-dessous.
    """

    def fit(self, p, y):
        z = special.logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
        y = np.asarray(y, float)

        def loss(log_t):
            return nll_bernoulli(special.expit(z / np.exp(log_t)), y)

        res = optimize.minimize_scalar(loss, bounds=(-3, 3), method="bounded")
        self.T_ = float(np.exp(res.x))
        return self

    def transform(self, p):
        z = special.logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
        return special.expit(z / self.T_)


class PlattScaling:
    """p_calibré = sigmoïde(a * logit(p) + b) : corrige aussi un biais global (b)."""

    def fit(self, p, y):
        z = special.logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
        y = np.asarray(y, float)

        def loss(theta):
            return nll_bernoulli(special.expit(theta[0] * z + theta[1]), y)

        res = optimize.minimize(loss, x0=[1.0, 0.0], method="L-BFGS-B")
        self.a_, self.b_ = map(float, res.x)
        return self

    def transform(self, p):
        z = special.logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
        return special.expit(self.a_ * z + self.b_)


# ---------------------------------------------------------------------------
# Calibration de la sévérité (régression)
# ---------------------------------------------------------------------------
def quantile_calibration(df: pd.DataFrame, y_col: str = "AvgClaimAmount") -> pd.Series:
    """Proportion de coûts réels sous chaque quantile prédit.

    Modèle bien calibré : ~5 % sous q05, ~50 % sous q50, ~95 % sous q95,
    et ~90 % dans l'intervalle [q05, q95].
    """
    y = df[y_col].to_numpy()
    return pd.Series({
        "sous_q05 (cible 5 %)": 100 * np.mean(y <= df["sev_q05"]),
        "sous_q50 (cible 50 %)": 100 * np.mean(y <= df["sev_q50"]),
        "sous_q95 (cible 95 %)": 100 * np.mean(y <= df["sev_q95"]),
        "dans [q05, q95] (cible 90 %)": 100 * np.mean((y >= df["sev_q05"]) & (y <= df["sev_q95"])),
        "largeur_moyenne_eur": float(np.mean(df["sev_q95"] - df["sev_q05"])),
    })


def pit_gamma(y, mu, shape) -> np.ndarray:
    """PIT = F(y) : position du vrai coût dans la loi prédite.
    Si la loi prédite est juste, les PIT sont uniformes entre 0 et 1."""
    shape = np.broadcast_to(np.asarray(shape, float), np.shape(mu))
    return stats.gamma.cdf(np.asarray(y, float), a=shape, scale=np.asarray(mu, float) / shape)


def pit_from_quantiles(df: pd.DataFrame, y_col: str = "AvgClaimAmount") -> np.ndarray:
    """PIT de secours quand le modèle ne fournit que q05/q50/q95 :
    on ajuste une loi log-normale passant par q05 et q95."""
    lo, hi = np.log(df["sev_q05"].to_numpy()), np.log(df["sev_q95"].to_numpy())
    z = stats.norm.ppf(0.95)
    mu, sigma = (lo + hi) / 2, (hi - lo) / (2 * z)
    return stats.norm.cdf((np.log(df[y_col].to_numpy()) - mu) / sigma)
