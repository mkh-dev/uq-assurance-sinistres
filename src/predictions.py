"""Format commun des prédictions : le LIEN entre les modèles (Membre 2) et
la calibration / les intervalles conformes (Membre 1).

Chaque modèle écrit un fichier CSV par découpage dans results/predictions/ :

    results/predictions/{modele}_{split}.csv

    modele : glm, bayes_nuts, bayes_advi, glm_provisoire, ...
    split  : calib, test                        (découpage principal)
             calib_shift, test_id, test_ood     (scénario de shift "région")
             calib_shift_age, test_id_age, test_ood_age   (scénario "jeunes conducteurs", optionnel)

Colonnes OBLIGATOIRES :
    IDpol     identifiant du contrat
    p_claim   P(au moins un sinistre sur la période) = 1 - exp(-mu_freq)
    mu_freq   nombre de sinistres attendu sur la période (Exposure déjà inclus)
    mu_sev    coût moyen attendu d'un sinistre (euros)
    sev_q05, sev_q50, sev_q95   quantiles prédits du coût d'UN sinistre
    mu_pp     prime pure annuelle attendue = (mu_freq / Exposure) * mu_sev

Colonnes OPTIONNELLES :
    sev_shape paramètre de forme de la loi Gamma prédite (permet le PIT)
    p_claim_sd  écart-type a posteriori de p_claim (modèles bayésiens : incertitude épistémique)
"""
from __future__ import annotations

import pandas as pd

from src import config

PRED_DIR = config.RESULTS_DIR / "predictions"
REQUIRED_COLS = ["IDpol", "p_claim", "mu_freq", "mu_sev",
                 "sev_q05", "sev_q50", "sev_q95", "mu_pp"]
TRUTH_COLS = ["ClaimNb", "Exposure", "ClaimAmount", "HasClaim", "AvgClaimAmount",
              "PurePremium", "Region", "Area", "DrivAge", "DrivAgeBin", "BonusMalus",
              "VehAge", "VehBrand", "VehGas", "VehPower", "Density", "LogDensity"]

# Découpages disponibles par scénario
SCENARIOS = {
    "principal": {"calib": "calib", "test": "test"},
    "region": {"calib": "calib_shift", "test_id": "test_id", "test_ood": "test_ood"},
    "age": {"calib": "calib_shift_age", "test_id": "test_id_age", "test_ood": "test_ood_age"},
}


def path(model: str, split: str):
    return PRED_DIR / f"{model}_{split}.csv"


def save(df_pred: pd.DataFrame, model: str, split: str) -> None:
    """Vérifie le format puis enregistre."""
    missing = [c for c in REQUIRED_COLS if c not in df_pred.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes pour {model}_{split} : {missing}")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df_pred.to_csv(path(model, split), index=False)


def available_models(split: str = "test") -> list[str]:
    """Liste des modèles qui ont un fichier pour ce découpage (ordre alphabétique,
    le modèle provisoire en dernier)."""
    if not PRED_DIR.exists():
        return []
    suffix = f"_{split}.csv"
    models = [p.name[: -len(suffix)] for p in PRED_DIR.glob(f"*{suffix}")]
    return sorted(models, key=lambda m: (m == "glm_provisoire", m))


def load(model: str, split: str, data: pd.DataFrame) -> pd.DataFrame:
    """Charge les prédictions et ajoute les vraies valeurs (jointure sur IDpol).

    `data` est le tableau complet renvoyé par src.data.build_dataframe()
    (index = IDpol).
    """
    pred = pd.read_csv(path(model, split))
    missing = [c for c in REQUIRED_COLS if c not in pred.columns]
    if missing:
        raise ValueError(f"{path(model, split).name} : colonnes manquantes {missing}")
    truth = data[[c for c in TRUTH_COLS if c in data.columns]]
    out = pred.merge(truth, left_on="IDpol", right_index=True, how="inner")
    if len(out) < len(pred):
        raise ValueError(f"{len(pred) - len(out)} IDpol de {path(model, split).name} "
                         "introuvables dans les données")
    return out
