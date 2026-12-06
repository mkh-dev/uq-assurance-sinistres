"""Graphiques des notebooks 04 (calibration), 05 (conforme) et 06 (shift).
Chaque fonction sauvegarde sa figure dans results/figures/ et la renvoie."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import calibration as cal
from src import config
from src.eda import _save  # même style et même dossier que l'EDA

PALETTE = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#c53030", "#718096"]
GREY = "#a0aec0"


def _color(i):
    return PALETTE[i % len(PALETTE)]


# ------------------------------------------------------------------ calibration
def plot_reliability(curves: dict, name: str, title: str = "Diagramme de fiabilité",
                     n_bins: int = 15):
    """curves = {"nom": (p, y)}. Diagonale = calibration parfaite."""
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.5, 6.5), height_ratios=[3, 1], sharex=True)
    pmax = 0
    for i, (lab, (p, y)) in enumerate(curves.items()):
        tab = cal.reliability_table(p, y, n_bins)
        e = cal.ece(p, y, n_bins)
        ax.errorbar(tab["p_moyen"], tab["freq_observee"],
                    yerr=[tab["freq_observee"] - tab["ic_bas"], tab["ic_haut"] - tab["freq_observee"]],
                    fmt="o-", ms=4, capsize=2, color=_color(i), label=f"{lab} (ECE = {e:.4f})")
        axh.hist(p, bins=60, color=_color(i), alpha=0.45, density=True)
        pmax = max(pmax, tab["p_moyen"].max(), tab["freq_observee"].max())
    lim = pmax * 1.1
    ax.plot([0, lim], [0, lim], "--", color=GREY, label="calibration parfaite")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_ylabel("Fréquence observée de sinistres")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    axh.set_xlabel("Probabilité prédite d'au moins un sinistre")
    axh.set_ylabel("Densité")
    axh.set_yticks([])
    return _save(fig, name)


def plot_pit(pits: dict, name: str):
    """Histogramme PIT : plat = bien calibré ; en U = trop sûr ; en cloche = trop prudent."""
    fig, axes = plt.subplots(1, len(pits), figsize=(5 * len(pits), 3.5), squeeze=False)
    for i, (ax, (lab, pit)) in enumerate(zip(axes[0], pits.items())):
        ax.hist(pit, bins=20, range=(0, 1), density=True, color=_color(i))
        ax.axhline(1, ls="--", color="k", lw=1, label="idéal (uniforme)")
        ax.set_title(lab)
        ax.set_xlabel("PIT = position du vrai coût dans la loi prédite")
    axes[0][0].set_ylabel("Densité")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Histogramme PIT de la sévérité")
    return _save(fig, name)


# ------------------------------------------------------------------ conforme
def plot_intervals_examples(y, mu, intervals: dict, name: str, n: int = 60, seed: int = 0):
    """Quelques sinistres du test : vrai coût (point) et fourchettes (barres)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    idx = idx[np.argsort(np.asarray(mu)[idx])]
    x = np.arange(len(idx))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    k = len(intervals)
    for i, (lab, (lo, hi)) in enumerate(intervals.items()):
        off = (i - (k - 1) / 2) * 0.25
        lo_i, hi_i = np.asarray(lo)[idx], np.asarray(hi)[idx]
        ax.vlines(x + off, np.maximum(lo_i, 1), hi_i, color=_color(i), lw=2, alpha=0.7, label=lab)
    yy = np.asarray(y)[idx]
    ax.scatter(x, yy, color="k", s=14, zorder=3, label="vrai coût")
    ax.scatter(x, np.asarray(mu)[idx], marker="_", color="k", s=60, zorder=3, label="prédiction")
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(10, np.nanmin(yy) / 3))
    ax.set_xlabel("Sinistres du jeu de test (triés par coût prédit)")
    ax.set_ylabel("Coût du sinistre (€, échelle log)")
    ax.set_title("Fourchettes à 90 % sur quelques sinistres")
    ax.legend(fontsize=8, ncol=k + 2, loc="lower left", bbox_to_anchor=(0, 1.06))
    return _save(fig, name)


def plot_coverage_curves(curves: dict, name: str):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (lab, df) in enumerate(curves.items()):
        ax.plot(df["couverture_cible_%"], df["couverture_observee_%"], "o-", color=_color(i), label=lab)
    ax.plot([50, 100], [50, 100], "--", color=GREY, label="idéal")
    ax.set_xlabel("Couverture demandée (%)")
    ax.set_ylabel("Couverture observée sur le test (%)")
    ax.set_title("La couverture obtenue suit la couverture demandée")
    ax.legend(fontsize=8)
    return _save(fig, name)


def plot_resampled_coverage(cov: np.ndarray, alpha: float, name: str):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(cov, bins=30, color=_color(0))
    ax.axvline(100 * (1 - alpha), color=_color(1), ls="--", label=f"cible {100*(1-alpha):.0f} %")
    ax.axvline(cov.mean(), color="k", ls=":", label=f"moyenne {cov.mean():.2f} %")
    ax.set_xlabel("Couverture obtenue (%)")
    ax.set_ylabel("Nombre de tirages")
    ax.set_title(f"{len(cov)} découpages calib/test au hasard")
    ax.legend(fontsize=8)
    return _save(fig, name)


def plot_coverage_by_group(tables: dict, name: str, alpha: float = 0.1, xlabel: str = ""):
    """tables = {"méthode": DataFrame de conformal.coverage_by_group}."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    k = len(tables)
    groups = list(next(iter(tables.values())).index)
    x = np.arange(len(groups))
    for i, (lab, tab) in enumerate(tables.items()):
        ax.bar(x + (i - (k - 1) / 2) * 0.8 / k, tab.reindex(groups)["couverture_pct"],
               width=0.8 / k, color=_color(i), label=lab)
    ax.axhline(100 * (1 - alpha), color="k", ls="--", lw=1, label="cible")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    low = min(float(t['couverture_pct'].min()) for t in tables.values())
    ax.set_ylim(max(0, min(50, 10 * int(low // 10) - 10)), 100)
    ax.set_ylabel("Couverture (%)")
    ax.set_xlabel(xlabel)
    ax.set_title("Couverture par groupe : la garantie est vraie en moyenne, pas forcément par groupe",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, name)


# ------------------------------------------------------------------ shift
def plot_shift_summary(df: pd.DataFrame, name: str, alpha: float = 0.1,
                       title: str = "Couverture des fourchettes à 90 % : ID vs OOD"):
    """df : index = méthode, colonnes = populations (ex. 'test ID', 'test OOD', ...)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    k = df.shape[1]
    x = np.arange(len(df))
    for i, col in enumerate(df.columns):
        vals = df[col].astype(float)
        bars = ax.bar(x + (i - (k - 1) / 2) * 0.8 / k, vals.fillna(0), width=0.8 / k,
                      color=_color(i), label=col)
        ax.bar_label(bars, labels=[f"{v:.1f}" if np.isfinite(v) else "" for v in vals],
                     fontsize=7, padding=2)
    ax.axhline(100 * (1 - alpha), color="k", ls="--", lw=1, label="cible")
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(str(i), 16) for i in df.index], fontsize=8)
    ax.set_ylim(max(0, np.nanmin(df.to_numpy(float)) - 15), 102)
    ax.set_ylabel("Couverture (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, name)


def plot_weights(w_cal, w_test, name: str, title: str = ""):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.logspace(np.log10(min(w_cal.min(), w_test.min())),
                       np.log10(max(w_cal.max(), w_test.max())), 40)
    ax.hist(w_cal, bins=bins, alpha=0.6, density=True, color=_color(0), label="calibration (ID)")
    ax.hist(w_test, bins=bins, alpha=0.6, density=True, color=_color(1), label="test (OOD)")
    ax.set_xscale("log")
    ax.set_xlabel("Poids w(x) = ressemblance avec la population OOD")
    ax.set_ylabel("Densité")
    ax.set_title(title or "Poids de la prédiction conforme pondérée")
    ax.legend(fontsize=8)
    return _save(fig, name)
