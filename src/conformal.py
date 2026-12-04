"""Prédiction conforme (split conformal) pour le coût d'un sinistre.

Idée (sans maths) :
  1. sur le jeu de CALIBRATION, on mesure l'erreur du modèle pour chaque sinistre
     (le "score de non-conformité") ;
  2. on prend l'erreur qui couvre (1 - alpha) = 90 % des cas ;
  3. on élargit chaque prédiction de cette marge.
Garantie : si les nouveaux contrats "ressemblent" à ceux de la calibration
(échangeabilité), la fourchette contient le vrai coût dans au moins 90 % des cas,
QUEL QUE SOIT le modèle utilisé.

Méthodes :
  - "absolu"      : prédiction ± marge fixe en euros (même largeur pour tout le monde)
  - "relatif"     : prédiction × (1 ± marge) -> plus large pour les gros risques
  - "cqr"         : quantiles prédits [q05, q95] élargis (Conformalized Quantile Regression)
  - "cqr_log"     : idem mais en échelle log (adapté aux montants positifs très asymétriques)
  + variantes "Mondrian" (une marge par groupe) et "pondérée" (sous décalage de distribution)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

METHODS = ["absolu", "relatif", "cqr", "cqr_log"]
METHOD_LABELS = {"absolu": "Split conformal (marge en €)",
                 "relatif": "Conformal relatif (marge en %)",
                 "cqr": "CQR",
                 "cqr_log": "CQR (échelle log)",
                 "brut": "Quantiles du modèle sans correction"}


# ---------------------------------------------------------------------------
# Brique de base
# ---------------------------------------------------------------------------
def conformal_quantile(scores, alpha: float = 0.1) -> float:
    """Quantile conforme avec correction pour échantillon fini :
    le ceil((n+1)(1-alpha))-ième plus petit score."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))  # -1e-9 : évite 9.0000001 -> 10
    return float("inf") if k > n else float(s[k - 1])


def scores(method: str, y, mu, lo=None, hi=None) -> np.ndarray:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if method == "absolu":
        return np.abs(y - mu)
    if method == "relatif":
        return np.abs(y - mu) / mu
    if method == "cqr":
        return np.maximum(np.asarray(lo) - y, y - np.asarray(hi))
    if method == "cqr_log":
        return np.maximum(np.log(lo) - np.log(y), np.log(y) - np.log(hi))
    raise ValueError(method)


def interval(method: str, q, mu, lo=None, hi=None):
    """Fourchette [bas, haut] pour une marge conforme q (scalaire ou un q par contrat)."""
    mu = np.asarray(mu, float)
    q = np.broadcast_to(np.asarray(q, float), mu.shape)
    if method == "absolu":
        low, high = mu - q, mu + q
    elif method == "relatif":
        low, high = mu * (1 - q), mu * (1 + q)
    elif method == "cqr":
        low, high = np.asarray(lo) - q, np.asarray(hi) + q
    elif method == "cqr_log":
        low, high = np.asarray(lo) * np.exp(-q), np.asarray(hi) * np.exp(q)
    else:
        raise ValueError(method)
    return np.maximum(low, 0.0), high  # un coût n'est jamais négatif


def _cols(df, y_col):
    return (df[y_col].to_numpy(), df["mu_sev"].to_numpy(),
            df["sev_q05"].to_numpy(), df["sev_q95"].to_numpy())


# ---------------------------------------------------------------------------
# Méthodes
# ---------------------------------------------------------------------------
def fit_predict(method: str, calib: pd.DataFrame, test: pd.DataFrame,
                alpha: float = 0.1, y_col: str = "AvgClaimAmount"):
    """Calcule la marge sur calib, renvoie (bas, haut, marge) pour test."""
    y, mu, lo, hi = _cols(calib, y_col)
    q = conformal_quantile(scores(method, y, mu, lo, hi), alpha)
    _, mu_t, lo_t, hi_t = _cols(test, y_col)
    low, high = interval(method, q, mu_t, lo_t, hi_t)
    return low, high, q


def fit_predict_mondrian(method: str, calib: pd.DataFrame, test: pd.DataFrame,
                         group_col: str, alpha: float = 0.1,
                         y_col: str = "AvgClaimAmount", min_size: int = 50):
    """Une marge PAR GROUPE (ex. par tranche d'âge) : garantit ~90 % dans chaque
    groupe, pas seulement en moyenne. Groupes trop petits -> marge globale."""
    y, mu, lo, hi = _cols(calib, y_col)
    s = scores(method, y, mu, lo, hi)
    q_global = conformal_quantile(s, alpha)
    g_cal = calib[group_col].astype(str).to_numpy()
    q_by_group = {g: conformal_quantile(s[g_cal == g], alpha)
                  for g in np.unique(g_cal) if (g_cal == g).sum() >= min_size}
    g_test = test[group_col].astype(str).to_numpy()
    q_t = np.array([q_by_group.get(g, q_global) for g in g_test])
    _, mu_t, lo_t, hi_t = _cols(test, y_col)
    low, high = interval(method, q_t, mu_t, lo_t, hi_t)
    return low, high, q_by_group


def weighted_quantiles(scores_cal, w_cal, w_test, alpha: float = 0.1) -> np.ndarray:
    """Quantile conforme PONDÉRÉ (Tibshirani et al., 2019), un par contrat test.

    Les points de calibration qui ressemblent aux contrats test (poids élevé)
    comptent plus. Le contrat test lui-même reçoit une masse en +infini.
    """
    order = np.argsort(scores_cal)
    s_sorted = np.asarray(scores_cal)[order]
    cum_w = np.cumsum(np.asarray(w_cal)[order])
    total = cum_w[-1]
    target = (1 - alpha) * (total + np.asarray(w_test))
    idx = np.searchsorted(cum_w, target, side="left")
    q = np.full(len(w_test), np.inf)
    ok = idx < len(s_sorted)
    q[ok] = s_sorted[idx[ok]]
    return q


def fit_density_ratio(X_cal, X_test, clip: tuple = (0.05, 20.0)):
    """Estime w(x) = densité_test(x) / densité_calib(x) avec un classifieur
    "ce contrat vient-il du test ?" (régression logistique).

    Renvoie (w_cal, w_test, auc). AUC ≈ 0.5 : pas de décalage détectable ;
    AUC proche de 1 : populations très différentes.
    """
    X = np.vstack([X_cal, X_test])
    z = np.r_[np.zeros(len(X_cal)), np.ones(len(X_test))]
    clf = LogisticRegression(max_iter=2000, C=1.0)
    proba = cross_val_predict(clf, X, z, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(z, proba)
    clf.fit(X, z)
    ratio_prior = len(X_cal) / len(X_test)

    def w(Xs):
        p = np.clip(clf.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * ratio_prior, *clip)

    return w(X_cal), w(X_test), float(auc)


def fit_predict_weighted(method: str, calib: pd.DataFrame, test: pd.DataFrame,
                         w_cal, w_test, alpha: float = 0.1, y_col: str = "AvgClaimAmount"):
    y, mu, lo, hi = _cols(calib, y_col)
    q_t = weighted_quantiles(scores(method, y, mu, lo, hi), w_cal, w_test, alpha)
    _, mu_t, lo_t, hi_t = _cols(test, y_col)
    low, high = interval(method, q_t, mu_t, lo_t, hi_t)
    return low, high, q_t


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(y, low, high, alpha: float = 0.1) -> dict:
    """Couverture (cible 1 - alpha), largeur, et interval score de Winkler
    (= largeur + pénalité quand le vrai coût sort de la fourchette ; plus petit = mieux)."""
    y, low, high = map(lambda a: np.asarray(a, float), (y, low, high))
    finite = np.isfinite(high)
    width = high - low
    winkler = width + (2 / alpha) * ((low - y) * (y < low) + (y - high) * (y > high))
    return {"couverture_%": 100 * float(np.mean((y >= low) & (y <= high))),
            "largeur_moyenne": float(np.mean(width[finite])) if finite.any() else np.inf,
            "largeur_mediane": float(np.median(width)),
            "winkler": float(np.mean(winkler[finite])) if finite.any() else np.inf,
            "n": int(len(y))}


def coverage_by_group(y, low, high, groups) -> pd.DataFrame:
    df = pd.DataFrame({"g": np.asarray(groups).astype(str), "y": y, "lo": low, "hi": high})
    df["dedans"] = (df["y"] >= df["lo"]) & (df["y"] <= df["hi"])
    df["largeur"] = df["hi"] - df["lo"]
    return df.groupby("g").agg(couverture_pct=("dedans", lambda s: 100 * s.mean()),
                               largeur_moyenne=("largeur", "mean"), n=("y", "size"))


def compare_methods(calib: pd.DataFrame, test: pd.DataFrame, alpha: float = 0.1,
                    y_col: str = "AvgClaimAmount") -> pd.DataFrame:
    """Tableau comparatif : quantiles bruts du modèle + 4 méthodes conformes."""
    rows = {"brut": evaluate(test[y_col], test["sev_q05"], test["sev_q95"], alpha)}
    for m in METHODS:
        low, high, q = fit_predict(m, calib, test, alpha, y_col)
        rows[m] = {**evaluate(test[y_col], low, high, alpha), "marge": q}
    out = pd.DataFrame(rows).T
    out.index = [METHOD_LABELS[i] for i in out.index]
    return out


def coverage_curve(calib, test, method: str, alphas=None, y_col="AvgClaimAmount") -> pd.DataFrame:
    """Couverture observée en fonction de la couverture demandée."""
    alphas = np.linspace(0.05, 0.5, 10) if alphas is None else alphas
    rows = []
    for a in alphas:
        low, high, _ = fit_predict(method, calib, test, a, y_col)
        rows.append({"couverture_cible_%": 100 * (1 - a),
                     "couverture_observee_%": evaluate(test[y_col], low, high, a)["couverture_%"]})
    return pd.DataFrame(rows)


def resampled_coverage(pool: pd.DataFrame, method: str, n_rep: int = 200,
                       alpha: float = 0.1, y_col: str = "AvgClaimAmount",
                       seed: int = 0) -> np.ndarray:
    """Répète "coupe en calib/test au hasard -> calcule la couverture" n_rep fois.
    Montre que la garantie est vraie EN MOYENNE et la variabilité autour de 90 %."""
    rng = np.random.default_rng(seed)
    y, mu, lo, hi = _cols(pool, y_col)
    s = scores(method, y, mu, lo, hi)
    n = len(pool)
    out = np.empty(n_rep)
    for r in range(n_rep):
        perm = rng.permutation(n)
        cal, te = perm[: n // 2], perm[n // 2:]
        q = conformal_quantile(s[cal], alpha)
        out[r] = 100 * np.mean(s[te] <= q)
    return out


# ---------------------------------------------------------------------------
# Variables utilisées pour détecter / corriger le décalage de distribution
# ---------------------------------------------------------------------------
SHIFT_NUM = ["LogDensity", "BonusMalus", "DrivAge", "VehAge", "VehPower"]
SHIFT_CAT = ["Area", "VehGas", "VehBrand", "Region"]


def shift_features(cal_df: pd.DataFrame, test_df: pd.DataFrame, exclude=()):
    """Matrices X (calib, test) pour le classifieur "calib ou test ?".

    `exclude` : variables à retirer. Pour le scénario région, on retire Region
    (sinon le classifieur sépare parfaitement les deux populations : R11 n'existe
    pas dans la calibration, aucun poids ne peut corriger ça)."""
    num = [c for c in SHIFT_NUM if c not in exclude]
    cat = [c for c in SHIFT_CAT if c not in exclude]
    both = pd.concat([cal_df[num + cat], test_df[num + cat]], ignore_index=True)
    for c in cat:
        both[c] = both[c].astype(str)
    X = pd.get_dummies(both, columns=cat, dtype=float)
    X[num] = (X[num] - X[num].mean()) / X[num].std().replace(0, 1)
    X = X.to_numpy()
    return X[: len(cal_df)], X[len(cal_df):]


def single_claims(df: pd.DataFrame) -> pd.DataFrame:
    """Contrats avec exactement UN sinistre : leur coût moyen est le coût d'un
    sinistre, ce que décrivent les quantiles sev_q05 / sev_q95 (~95 % des sinistrés)."""
    return df[df["ClaimNb"] == 1]
