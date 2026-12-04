"""Graphiques de l'analyse exploratoire (section "Données" du rapport).

Chaque fonction trace UN graphique, le sauvegarde dans results/figures/
et renvoie la figure. Elles sont appelées par notebooks/01_exploration_donnees.ipynb
et par `python -m src.eda` (qui génère toutes les figures d'un coup).
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"


def _save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=150)
    return fig


def observed_frequency_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Fréquence observée = total sinistres / total exposition, par modalité."""
    g = df.groupby(col, observed=True).agg(ClaimNb=("ClaimNb", "sum"),
                                          Exposure=("Exposure", "sum"),
                                          ClaimAmount=("ClaimAmount", "sum"))
    g["Frequency"] = g["ClaimNb"] / g["Exposure"]
    g["AvgCost"] = g["ClaimAmount"] / g["ClaimNb"].replace(0, np.nan)
    g["PurePremium"] = g["ClaimAmount"] / g["Exposure"]
    return g


# 1 -------------------------------------------------------------------------
def plot_claim_counts(df: pd.DataFrame):
    """Combien de contrats ont 0, 1, 2... sinistres ? (montre la masse en zéro)"""
    counts = df["ClaimNb"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(counts.index.astype(str), counts.values, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("Nombre de sinistres dans l'année")
    ax.set_ylabel("Nombre de contrats (échelle log)")
    pct0 = 100 * counts.get(0, 0) / counts.sum()
    ax.set_title(f"{pct0:.1f} % des contrats n'ont aucun sinistre")
    for x, v in zip(counts.index.astype(str), counts.values):
        ax.text(x, v, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=8)
    return _save(fig, "01_nb_sinistres")


# 2 -------------------------------------------------------------------------
def plot_exposure(df: pd.DataFrame):
    """Distribution de l'exposition : beaucoup de contrats ne couvrent pas l'année."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(df["Exposure"], bins=50, color=BLUE)
    ax.set_xlabel("Exposition (années)")
    ax.set_ylabel("Nombre de contrats")
    ax.set_title(f"Exposition : médiane {df['Exposure'].median():.2f} an")
    return _save(fig, "02_exposition")


# 3 -------------------------------------------------------------------------
def plot_severity(df: pd.DataFrame):
    """Coût d'un sinistre : distribution très asymétrique (queue lourde)."""
    sev = df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].hist(sev[sev <= sev.quantile(0.99)], bins=80, color=BLUE)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x:,.0f}".replace(",", " ")))
    axes[0].set_title("Coût moyen par sinistre (99 % des cas)")
    axes[0].set_xlabel("Euros")
    axes[0].axvline(sev.median(), color=ORANGE, ls="--", label=f"médiane {sev.median():,.0f} €")
    axes[0].axvline(sev.mean(), color="k", ls=":", label=f"moyenne {sev.mean():,.0f} €")
    axes[0].legend()
    axes[1].hist(np.log10(sev[sev > 0]), bins=80, color=BLUE)
    axes[1].set_title("Même chose en échelle log10")
    axes[1].set_xlabel("log10(euros)")
    for ax in axes:
        ax.set_ylabel("Nombre de contrats sinistrés")
    return _save(fig, "03_severite")


# 4 -------------------------------------------------------------------------
def plot_concentration(df: pd.DataFrame):
    """Courbe de concentration : quelle part du coût total vient des plus gros sinistres ?"""
    amounts = np.sort(df.loc[df["ClaimAmount"] > 0, "ClaimAmount"].to_numpy())[::-1]
    cum = np.cumsum(amounts) / amounts.sum()
    share = np.arange(1, len(amounts) + 1) / len(amounts)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(100 * share, 100 * cum, color=BLUE)
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", label="coûts tous égaux")
    for p in [0.01, 0.10]:
        k = max(1, int(p * len(amounts)))
        ax.scatter(100 * p, 100 * cum[k - 1], color=ORANGE, zorder=3)
        ax.annotate(f"{100*p:.0f} % des sinistres\n= {100*cum[k-1]:.0f} % du coût",
                    (100 * p, 100 * cum[k - 1]), xytext=(15, -25),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("% des contrats sinistrés (du plus cher au moins cher)")
    ax.set_ylabel("% du coût total")
    ax.set_title("Concentration du coût")
    ax.legend(loc="lower right")
    return _save(fig, "04_concentration")


# 5 -------------------------------------------------------------------------
def plot_frequency_by_feature(df: pd.DataFrame, col: str, name: str | None = None,
                              rotate: bool = False):
    """Fréquence observée par modalité (barres) + exposition (fond gris)."""
    g = observed_frequency_by(df, col)
    fig, ax1 = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(g))
    ax1.bar(x, g["Exposure"], color=GREY, alpha=0.5, label="exposition")
    ax1.set_ylabel("Exposition (années)", color="dimgray")
    ax1.grid(False)
    ax2 = ax1.twinx()
    ax2.plot(x, g["Frequency"], "o-", color=BLUE, label="fréquence")
    ax2.axhline(df["ClaimNb"].sum() / df["Exposure"].sum(), color=ORANGE, ls="--",
                label="moyenne globale")
    ax2.set_ylabel("Sinistres / an", color=BLUE)
    ax2.spines["right"].set_visible(True)
    ax1.set_xticks(x)
    ax1.set_xticklabels(g.index.astype(str), rotation=60 if rotate else 0,
                        ha="right" if rotate else "center")
    ax1.set_xlabel(col)
    ax1.set_title(f"Fréquence de sinistres selon {col}")
    ax2.legend(loc="upper right", fontsize=8)
    return _save(fig, name or f"05_frequence_{col}")


# 6 -------------------------------------------------------------------------
def plot_region_comparison(df: pd.DataFrame):
    """Fréquence et coût moyen par région : justifie le scénario de distribution shift."""
    g = observed_frequency_by(df, "Region").sort_values("Exposure", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = [ORANGE if r == "R11" else BLUE for r in g.index.astype(str)]
    axes[0].bar(g.index.astype(str), g["Frequency"], color=colors)
    axes[0].set_title("Fréquence par région (orange = R11, Île-de-France)")
    axes[0].set_ylabel("Sinistres / an")
    axes[1].bar(g.index.astype(str), g["AvgCost"], color=colors)
    axes[1].set_title("Coût moyen d'un sinistre par région")
    axes[1].set_ylabel("Euros")
    for ax in axes:
        ax.tick_params(axis="x", rotation=60)
    return _save(fig, "06_regions")


# 7 -------------------------------------------------------------------------
def plot_shift_covariates(df: pd.DataFrame, ood_regions=("R11",)):
    """Compare la distribution des variables entre population ID et OOD (région)."""
    is_ood = df["Region"].astype(str).isin(ood_regions)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, col, lab in zip(axes, ["LogDensity", "DrivAge", "BonusMalusClip"],
                            ["log(densité)", "Âge conducteur", "Bonus-malus"]):
        bins = np.linspace(df[col].min(), df[col].max(), 40)
        ax.hist(df.loc[~is_ood, col], bins=bins, density=True, alpha=0.6,
                color=BLUE, label="autres régions (ID)")
        ax.hist(df.loc[is_ood, col], bins=bins, density=True, alpha=0.6,
                color=ORANGE, label=f"{', '.join(ood_regions)} (OOD)")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Densité")
    axes[0].legend(fontsize=8)
    fig.suptitle("Les variables n'ont pas la même distribution : c'est un covariate shift")
    return _save(fig, "07_shift_covariables")


def make_all_figures(df: pd.DataFrame):
    """Génère toutes les figures de l'EDA."""
    plot_claim_counts(df)
    plot_exposure(df)
    plot_severity(df)
    plot_concentration(df)
    plot_frequency_by_feature(df, "DrivAgeBin", "05a_frequence_age")
    plot_frequency_by_feature(df, "BonusMalusBin", "05b_frequence_bonusmalus")
    plot_frequency_by_feature(df, "VehAgeBin", "05c_frequence_age_vehicule")
    plot_frequency_by_feature(df, "Area", "05d_frequence_zone")
    plot_frequency_by_feature(df, "VehBrand", "05e_frequence_marque", rotate=True)
    plot_region_comparison(df)
    plot_shift_covariates(df)
    plt.close("all")


if __name__ == "__main__":
    from src.data import build_dataframe, summarize

    data = build_dataframe()
    make_all_figures(data)
    summary = summarize(data)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.RESULTS_DIR / "resume_donnees.csv", header=["valeur"])
    print(summary.round(3).to_string())
    print(f"\nFigures enregistrées dans {config.FIGURES_DIR}")
