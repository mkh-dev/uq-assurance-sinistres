"""Chargement, nettoyage et découpage du jeu French Motor Third-Party Liability.

Utilisation la plus simple (depuis un notebook ou un script) :

    from src.data import load_dataset
    splits = load_dataset()
    train, calib, test = splits["train"], splits["calib"], splits["test"]

Chaque élément est un DataFrame pandas avec une ligne par contrat d'assurance.

Colonnes cibles créées (voir `add_targets`) :
    ClaimNb         nombre de sinistres sur la période
    Exposure        durée d'assurance en années (entre 0 et 1)
    ClaimAmount     coût total des sinistres du contrat (en euros)
    HasClaim        1 si au moins un sinistre, sinon 0      -> classification (calibration, ECE)
    Frequency       ClaimNb / Exposure                       -> modèle de fréquence (Poisson)
    AvgClaimAmount  ClaimAmount / ClaimNb (si ClaimNb > 0)   -> modèle de sévérité (Gamma)
    PurePremium     ClaimAmount / Exposure                   -> coût annuel (cible finale)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

# Tranches utilisées pour l'âge du conducteur et l'âge du véhicule.
# Les effets de l'âge ne sont pas linéaires (jeunes ET très âgés plus risqués),
# donc on découpe en classes : c'est la pratique standard en tarification.
DRIV_AGE_BINS = [17, 20, 25, 30, 40, 50, 60, 70, 120]
VEH_AGE_BINS = [-1, 0, 2, 5, 10, 15, 200]
BONUS_MALUS_BINS = [49, 50, 60, 80, 100, 150]  # 50 = bonus maximal (meilleurs conducteurs)


# ---------------------------------------------------------------------------
# 1. Chargement brut
# ---------------------------------------------------------------------------
def _read_local_csv() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Si les CSV ont été téléchargés à la main dans data/raw/, on les utilise."""
    freq_path = config.RAW_DIR / "freMTPL2freq.csv"
    sev_path = config.RAW_DIR / "freMTPL2sev.csv"
    if freq_path.exists() and sev_path.exists():
        return pd.read_csv(freq_path), pd.read_csv(sev_path)
    return None


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie les deux tables brutes (fréquence, sévérité).

    1) Cherche des CSV locaux dans data/raw/ (freMTPL2freq.csv, freMTPL2sev.csv).
    2) Sinon télécharge depuis OpenML (une seule fois : mis en cache dans data/raw/).
    """
    local = _read_local_csv()
    if local is not None:
        return local

    from sklearn.datasets import fetch_openml

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    freq = fetch_openml(data_id=config.OPENML_FREQ_ID, as_frame=True,
                        data_home=str(config.RAW_DIR)).frame
    sev = fetch_openml(data_id=config.OPENML_SEV_ID, as_frame=True,
                       data_home=str(config.RAW_DIR)).frame
    return freq, sev


# ---------------------------------------------------------------------------
# 2. Nettoyage et fusion
# ---------------------------------------------------------------------------
def _strip_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """OpenML entoure certaines modalités d'apostrophes ("'B12'") : on les retire."""
    df = df.copy()
    for col in df.columns:
        # (compatible pandas 2 et 3 : en pandas 3 le texte n'est plus de type "object")
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip("'").str.strip()
    return df


def clean_and_merge(freq: pd.DataFrame, sev: pd.DataFrame,
                    cap_amount: float | None = config.CLAIM_AMOUNT_CAP) -> pd.DataFrame:
    """Fusionne les deux tables et applique les règles de nettoyage.

    Règles (à reprendre dans le rapport) :
      - un contrat = une ligne ; les sinistres sont additionnés par contrat ;
      - les contrats sans sinistre dans la table sévérité ont ClaimAmount = 0 ;
      - ClaimNb est rendu cohérent : si ClaimNb > 0 mais aucun montant connu,
        on ne peut pas modéliser la sévérité -> ClaimNb mis à 0 ;
      - Exposure écrêtée à 1 an, ClaimNb écrêté à 4 ;
      - (option) chaque sinistre est écrêté à `cap_amount` euros pour limiter
        l'effet des sinistres extrêmes ; le montant brut est gardé dans ClaimAmountRaw.
    """
    freq = _strip_quotes(freq)
    sev = _strip_quotes(sev)

    freq["IDpol"] = pd.to_numeric(freq["IDpol"]).astype(np.int64)
    sev["IDpol"] = pd.to_numeric(sev["IDpol"]).astype(np.int64)
    sev["ClaimAmount"] = pd.to_numeric(sev["ClaimAmount"])

    # Numériques
    for col in ["ClaimNb", "Exposure"] + config.NUMERIC_COLS:
        freq[col] = pd.to_numeric(freq[col])

    # Écrêtage sinistre par sinistre (avant de sommer par contrat)
    sev["ClaimAmountCapped"] = (sev["ClaimAmount"] if cap_amount is None
                                else sev["ClaimAmount"].clip(upper=cap_amount))

    # Somme des sinistres par contrat
    sev_by_pol = sev.groupby("IDpol").agg(ClaimAmountRaw=("ClaimAmount", "sum"),
                                         ClaimAmount=("ClaimAmountCapped", "sum"),
                                         NbSevRecords=("ClaimAmount", "size"))
    df = freq.drop_duplicates("IDpol").set_index("IDpol").join(sev_by_pol, how="left")
    df["ClaimAmountRaw"] = df["ClaimAmountRaw"].fillna(0.0)
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)
    df["NbSevRecords"] = df["NbSevRecords"].fillna(0).astype(int)

    # Cohérence nombre / montant
    df.loc[df["ClaimAmountRaw"] <= 0, "ClaimNb"] = 0
    df["ClaimNb"] = df["ClaimNb"].clip(upper=config.MAX_CLAIM_NB).astype(int)
    # contrat avec un montant mais ClaimNb = 0 (rare) : au moins 1 sinistre
    mask = (df["ClaimAmountRaw"] > 0) & (df["ClaimNb"] == 0)
    df.loc[mask, "ClaimNb"] = df.loc[mask, "NbSevRecords"].clip(1, config.MAX_CLAIM_NB)

    df["Exposure"] = df["Exposure"].clip(upper=config.MAX_EXPOSURE)
    df = df[df["Exposure"] > 0]

    # Types catégoriels
    for col in config.CATEGORICAL_COLS:
        df[col] = df[col].astype("category")

    return df.sort_index()


# ---------------------------------------------------------------------------
# 3. Variables cibles et variables explicatives dérivées
# ---------------------------------------------------------------------------
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les cibles (fréquence, sévérité, prime pure)."""
    df = df.copy()
    df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["AvgClaimAmount"] = np.where(df["ClaimNb"] > 0,
                                    df["ClaimAmount"] / df["ClaimNb"].clip(lower=1),
                                    np.nan)
    df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]
    return df


def _bin(values: pd.Series, edges: list) -> pd.Series:
    """Découpe en classes avec des étiquettes lisibles ET dans le bon ordre."""
    labels = [str(hi) if hi == lo + 1 else (f"{lo + 1}-{hi}" if hi < 120 else f"{lo + 1}+")
              for lo, hi in zip(edges[:-1], edges[1:])]
    return pd.cut(values, edges, labels=labels)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables explicatives transformées (classes d'âge, log densité...)."""
    df = df.copy()
    df["DrivAgeBin"] = _bin(df["DrivAge"], DRIV_AGE_BINS)
    df["VehAgeBin"] = _bin(df["VehAge"], VEH_AGE_BINS)
    df["VehPowerCat"] = df["VehPower"].clip(upper=12).astype(int).astype(str).astype("category")
    df["BonusMalusClip"] = df["BonusMalus"].clip(upper=150)
    df["BonusMalusBin"] = _bin(df["BonusMalusClip"], BONUS_MALUS_BINS)
    df["LogDensity"] = np.log(df["Density"].clip(lower=1))
    return df


def build_dataframe(cap_amount: float | None = config.CLAIM_AMOUNT_CAP) -> pd.DataFrame:
    """Tableau complet, propre, avec cibles et variables dérivées."""
    freq, sev = load_raw()
    df = clean_and_merge(freq, sev, cap_amount=cap_amount)
    df = add_targets(df)
    df = add_features(df)
    return df


# ---------------------------------------------------------------------------
# 4. Découpages
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, sizes=config.SPLIT_SIZES,
               seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Découpe aléatoire train / calib / test (60 / 20 / 20 par défaut).

    - train : entraîner les modèles
    - calib : calibrer (temperature scaling) ET calculer les quantiles conformes
    - test  : évaluation finale, jamais utilisé avant la fin
    Le découpage est stratifié sur HasClaim : les sinistres étant rares (~5 %),
    on garde la même proportion dans les trois parties.
    """
    p_train, p_calib, p_test = sizes
    assert abs(p_train + p_calib + p_test - 1) < 1e-9, "les proportions doivent sommer à 1"

    train, rest = train_test_split(df, train_size=p_train, random_state=seed,
                                   stratify=df["HasClaim"])
    calib, test = train_test_split(rest, train_size=p_calib / (p_calib + p_test),
                                   random_state=seed, stratify=rest["HasClaim"])
    return {"train": train, "calib": calib, "test": test}


def make_shift_split(df: pd.DataFrame, kind: str = "region",
                     seed: int = config.SEED, **kwargs) -> dict[str, pd.DataFrame]:
    """Découpage avec DÉCALAGE DE DISTRIBUTION (distribution shift).

    On entraîne/calibre sur une population ("in-distribution", ID) et on teste
    sur une autre population ("out-of-distribution", OOD).

    kind = "region"  : OOD = régions listées dans `ood_regions` (défaut : R11, Île-de-France)
    kind = "age"     : OOD = jeunes conducteurs (DrivAge < `age_threshold`, défaut 25)
    kind = "density" : OOD = communes les plus denses (quantile > `quantile`, défaut 0.9)

    Renvoie {"train", "calib", "test_id", "test_ood"}.
    """
    if kind == "region":
        ood_regions = kwargs.get("ood_regions", ["R11"])
        is_ood = df["Region"].astype(str).isin(ood_regions)
    elif kind == "age":
        is_ood = df["DrivAge"] < kwargs.get("age_threshold", 25)
    elif kind == "density":
        q = df["Density"].quantile(kwargs.get("quantile", 0.9))
        is_ood = df["Density"] > q
    else:
        raise ValueError(f"kind inconnu : {kind!r} (choisir region / age / density)")

    if is_ood.sum() == 0 or (~is_ood).sum() == 0:
        raise ValueError("Le découpage OOD est vide : vérifier les paramètres.")

    id_splits = split_data(df[~is_ood], seed=seed)
    return {"train": id_splits["train"], "calib": id_splits["calib"],
            "test_id": id_splits["test"], "test_ood": df[is_ood]}


def subsample(df: pd.DataFrame, n: int, seed: int = config.SEED,
              stratify: bool = True) -> pd.DataFrame:
    """Sous-échantillon de n contrats (utile pour PyMC / MCMC, trop lent sur 400k lignes)."""
    if n >= len(df):
        return df
    if stratify:
        sub, _ = train_test_split(df, train_size=n, random_state=seed, stratify=df["HasClaim"])
        return sub
    return df.sample(n=n, random_state=seed)


def severity_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Uniquement les contrats sinistrés (pour le modèle de sévérité)."""
    return df[df["ClaimNb"] > 0]


# ---------------------------------------------------------------------------
# 5. Mise en forme des variables explicatives pour les modèles
# ---------------------------------------------------------------------------
MODEL_CAT_FEATURES = ["Area", "VehBrand", "VehGas", "Region",
                      "DrivAgeBin", "VehAgeBin", "VehPowerCat"]
MODEL_NUM_FEATURES = ["BonusMalusClip", "LogDensity"]


def get_preprocessor(drop_first: bool = False) -> ColumnTransformer:
    """Transforme le DataFrame en matrice numérique X pour les modèles.

    - variables catégorielles -> one-hot (0/1)
    - variables numériques    -> standardisées (moyenne 0, écart-type 1)

    drop_first=True supprime une modalité par variable (utile pour le modèle
    bayésien avec intercept, pour éviter des paramètres redondants).

    Exemple :
        pre = get_preprocessor()
        X_train = pre.fit_transform(train)   # fit UNIQUEMENT sur train
        X_test = pre.transform(test)
        noms = pre.get_feature_names_out()
    """
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                           drop="first" if drop_first else None)
    return ColumnTransformer(
        [("cat", onehot, MODEL_CAT_FEATURES),
         ("num", StandardScaler(), MODEL_NUM_FEATURES)],
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# 6. Point d'entrée principal
# ---------------------------------------------------------------------------
def load_dataset(cap_amount: float | None = config.CLAIM_AMOUNT_CAP,
                 seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Charge tout et renvoie {"full", "train", "calib", "test"}."""
    df = build_dataframe(cap_amount=cap_amount)
    splits = split_data(df, seed=seed)
    splits["full"] = df
    return splits


def summarize(df: pd.DataFrame) -> pd.Series:
    """Quelques chiffres clés pour le rapport."""
    sev = df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"]
    amounts = np.sort(df.loc[df["ClaimAmount"] > 0, "ClaimAmount"].to_numpy())[::-1]
    top1 = amounts[: max(1, len(amounts) // 100)].sum() / amounts.sum() if len(amounts) else np.nan
    return pd.Series({
        "nb_contrats": len(df),
        "exposition_totale_annees": df["Exposure"].sum(),
        "part_contrats_sinistres_%": 100 * df["HasClaim"].mean(),
        "frequence_annuelle": df["ClaimNb"].sum() / df["Exposure"].sum(),
        "cout_moyen_sinistre_eur": sev.mean(),
        "cout_median_sinistre_eur": sev.median(),
        "cout_max_sinistre_eur": sev.max(),
        "prime_pure_moyenne_eur": df["ClaimAmount"].sum() / df["Exposure"].sum(),
        "part_cout_top1%_sinistres_%": 100 * top1,
    })


if __name__ == "__main__":
    splits = load_dataset()
    for name in ["train", "calib", "test"]:
        print(f"{name:6s}: {len(splits[name]):>7,} contrats")
    print()
    print(summarize(splits["full"]).round(3).to_string())
