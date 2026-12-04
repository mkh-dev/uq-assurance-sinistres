"""Configuration globale du projet : chemins, graine aléatoire, constantes.

Tout le monde importe depuis ce fichier pour que les résultats soient
identiques d'une machine à l'autre (reproductibilité = 10 % de la note).
"""
from pathlib import Path

# --- Graine aléatoire : on l'utilise PARTOUT (split, sous-échantillons, modèles)
SEED = 42

# --- Chemins (calculés à partir de l'emplacement de ce fichier)
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# --- Identifiants OpenML des deux tables French MTPL (version 2)
OPENML_FREQ_ID = 41214  # freMTPL2freq : un contrat par ligne
OPENML_SEV_ID = 41215   # freMTPL2sev  : un sinistre par ligne

# --- Choix de nettoyage (à justifier dans le rapport, section "Données")
MAX_EXPOSURE = 1.0        # une exposition > 1 an est une erreur de saisie
MAX_CLAIM_NB = 4          # au-delà, valeurs aberrantes très rares
CLAIM_AMOUNT_CAP = 200_000  # écrêtage des sinistres extrêmes (None = pas d'écrêtage)

# --- Découpage train / calibration / test
SPLIT_SIZES = (0.6, 0.2, 0.2)

# --- Colonnes
CATEGORICAL_COLS = ["Area", "VehBrand", "VehGas", "Region"]
NUMERIC_COLS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
