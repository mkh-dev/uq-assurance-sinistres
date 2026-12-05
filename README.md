# Prédiction du coût de sinistre avec quantification de l'incertitude

**Probabilistic Machine Learning and Uncertainty Quantification (MSc2 AI, ECE 2026/2027)**
Assurance : prédiction du coût de sinistre avec intervalles de prédiction conforme.

## Objectif

À partir du jeu de données *French Motor Third-Party Liability* (freMTPL2, ~678 000 contrats d'assurance auto), on prédit le **coût annuel d'un assuré** et on quantifie l'**incertitude** de cette prédiction :

1. **Régression classique** (GLM fréquence Poisson × sévérité Gamma, estimés par maximum de vraisemblance)
2. **Régression bayésienne** (même modèle avec priors et effets hiérarchiques par région, PyMC) : inférence **MCMC (NUTS)** vs **variationnelle (ADVI)**
3. **Intervalles de prédiction conforme** calculés après coup sur un jeu de calibration (split conformal, CQR), avec évaluation de la **couverture empirique**
4. **Calibration** (diagramme de fiabilité, ECE, Brier, NLL, PIT) et **distribution shift** (nouvelle région, jeunes conducteurs, zones denses)

## Installation

**Option A : conda (recommandé, surtout sous Windows à cause de PyMC)**
```bash
conda env create -f environment.yml
conda activate uq-assurance
```

**Option B : pip**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

**Mac / Linux** : installer [Miniforge](https://github.com/conda-forge/miniforge), puis lancer `bash installer_et_lancer.sh` ;
ensuite `bash lancer_ma_partie.sh` (notebooks) et `bash lancer_interface.sh` (interface).

**Option C : Google Colab** : cloner le repo, puis `pip install pymc arviz`.

## Données

Rien à télécharger à la main : au premier lancement, les deux tables sont récupérées depuis OpenML (id 41214 et 41215) et mises en cache dans `data/raw/`.
Si OpenML est inaccessible, placer `freMTPL2freq.csv` et `freMTPL2sev.csv` dans `data/raw/` : ils seront utilisés en priorité.

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du projet.

```bash
python -m pytest -q        # 1. vérifie que le code fonctionne (sans télécharger les données)
python -m src.data         # 2. charge, nettoie, découpe et affiche les chiffres clés
python -m src.eda          # 3. génère les figures de l'analyse exploratoire dans results/figures/
python -m src.models_baseline   # 4. GLM provisoire : écrit des prédictions dans results/predictions/
```

Sous Windows, `lancer_ma_partie.bat` fait les étapes 1 à 4 puis exécute tous les notebooks (résultats enregistrés dans les notebooks et dans `results/`).
`lancer_partie_membre2.bat` exécute les notebooks 02 et 03 (GLM et bayésien, 20 à 40 min) et écrit les prédictions `glm_*`, `bayes_nuts_*`, `bayes_advi_*` : à lancer **avant** les notebooks 04 à 06.

Puis ouvrir les notebooks dans l'ordre (`jupyter notebook`) :

| Notebook | Contenu | Responsable | État |
|---|---|---|---|
| `01_exploration_donnees.ipynb` | Données, nettoyage, analyse exploratoire | Membre 1 | ✅ |
| `02_modele_classique.ipynb` | GLM Poisson + Gamma (baseline) | Membre 2 | ✅ |
| `03_modele_bayesien.ipynb` | PyMC : MCMC vs VI, diagnostics | Membre 2 | ✅ |
| `04_calibration.ipynb` | Fiabilité, ECE, Brier, NLL, temperature scaling, PIT | Membre 1 | ✅ |
| `05_conformal.ipynb` | Intervalles conformes, couverture | Membre 1 | ✅ |
| `06_distribution_shift.ipynb` | Évaluation OOD | Membre 1 | ✅ |

La graine aléatoire est fixée dans `src/config.py` (`SEED = 42`) et utilisée partout.

## Interface (démo)

```bash
streamlit run app/app.py      # Windows : double-cliquer sur lancer_interface.bat
```

L'application s'ouvre dans le navigateur (http://localhost:8501) :
- **Simulateur** : on choisit un profil d'assuré (âge, bonus-malus, véhicule, région…) ; l'application affiche son risque de sinistre, son coût attendu et sa **fourchette de coût garantie par prédiction conforme** (brute, CQR log, Mondrian par âge, couverture de 80 à 95 %), ainsi que l'évolution du risque selon l'âge et de la prime selon le bonus-malus ;
- **Calibration** (interactif) : diagramme de fiabilité par modèle, avec ou sans temperature / Platt scaling ;
- **Prédiction conforme** (interactif) : couverture visée réglable, méthodes au choix, couverture par tranche d'âge recalculée en direct ;
- **Distribution shift** (interactif) : jeunes conducteurs ou Île-de-France, couverture avant et après pondération.

Les onglets détectent automatiquement les modèles présents dans `results/predictions/`.
Code : `app/app.py` (pages), `app/style.py` (identité visuelle), `app/charts.py` (graphiques SVG), `app/analytics.py` (calculs).

## Structure du projet

```
├── data/
│   ├── raw/                 # données brutes (téléchargées automatiquement, non versionnées)
│   └── processed/
├── app/                     # interface Streamlit (app.py, style.py, charts.py, analytics.py)
├── notebooks/               # un notebook par étape, à exécuter dans l'ordre
├── src/
│   ├── config.py            # chemins, graine, constantes de nettoyage
│   ├── data.py              # chargement, nettoyage, cibles, découpages train/calib/test et OOD
│   ├── eda.py               # figures de l'analyse exploratoire
│   ├── predictions.py       # format commun des prédictions (lien modèles <-> évaluation)
│   ├── models_baseline.py   # GLM provisoire fréquence x sévérité
│   ├── models_bayes.py      # modèle bayésien hiérarchique (PyMC) : NUTS et ADVI
│   ├── calibration.py       # fiabilité, ECE, Brier, NLL, temperature / Platt scaling, PIT
│   ├── conformal.py         # split conformal, CQR, Mondrian, conforme pondéré
│   ├── shift.py             # analyse des scénarios de distribution shift
│   ├── demo.py              # calculs du simulateur de l'interface
│   └── plots_uq.py          # figures des notebooks 04 à 06
├── tests/                   # tests automatiques (pytest)
├── results/
│   └── figures/             # toutes les figures du rapport
├── rapport/                 # rapport technique (PDF final)
├── environment.yml
├── requirements.txt
└── README.md
```

## Utilisation de `src/data.py` (pour toute l'équipe)

```python
from src.data import load_dataset, make_shift_split, get_preprocessor, subsample, severity_subset

splits = load_dataset()                     # {"full", "train", "calib", "test"}
train, calib, test = splits["train"], splits["calib"], splits["test"]

pre = get_preprocessor()                    # one-hot + standardisation
X_train = pre.fit_transform(train)          # fit UNIQUEMENT sur train
X_test = pre.transform(test)

train_small = subsample(train, 50_000)      # pour PyMC (MCMC trop lent sur tout le jeu)
train_sev = severity_subset(train)          # contrats sinistrés seulement (modèle Gamma)

shift = make_shift_split(splits["full"], kind="region")   # {"train", "calib", "test_id", "test_ood"}
```

Cibles disponibles : `ClaimNb`, `Exposure`, `ClaimAmount`, `HasClaim`, `Frequency`, `AvgClaimAmount`, `PurePremium`.

## Format des prédictions (lien entre les modèles et l'évaluation)

Chaque modèle écrit un CSV par découpage : `results/predictions/{modele}_{split}.csv`
(`modele` = `glm`, `bayes_nuts`, `bayes_advi`… ; `split` = `calib`, `test`, `calib_shift`, `test_id`, `test_ood`,
et optionnellement `calib_shift_age`, `test_id_age`, `test_ood_age`). Les découpages correspondants
s'obtiennent avec `split_data(df)`, `make_shift_split(df, "region")` et `make_shift_split(df, "age")`.

| Colonne | Contenu | |
|---|---|---|
| `IDpol` | identifiant du contrat | obligatoire |
| `p_claim` | P(au moins un sinistre sur la période) = 1 − exp(−mu_freq) | obligatoire |
| `mu_freq` | nombre de sinistres attendu sur la période (Exposure inclus) | obligatoire |
| `mu_sev` | coût moyen attendu d'un sinistre (€) | obligatoire |
| `sev_q05`, `sev_q50`, `sev_q95` | quantiles prédits du coût d'UN sinistre | obligatoire |
| `mu_pp` | prime pure annuelle = (mu_freq / Exposure) × mu_sev | obligatoire |
| `sev_shape` | forme de la loi Gamma prédite (permet le PIT exact) | optionnel |
| `p_claim_sd` | écart-type a posteriori de p_claim (incertitude épistémique) | optionnel (bayésien) |

`src.predictions.save(df_pred, "glm", "test")` vérifie le format avant d'écrire. Ces fichiers (~130 Mo) ne sont
pas envoyés sur GitHub : chacun les regénère en exécutant les notebooks 02/03 et `python -m src.models_baseline`. Les notebooks 04 à 06
détectent automatiquement tous les modèles présents.

## Choix de prétraitement (justifiés dans le rapport)

- Une ligne = un contrat ; les sinistres de la table sévérité sont sommés par contrat.
- Exposition écrêtée à 1 an, nombre de sinistres écrêté à 4.
- Contrats avec `ClaimNb > 0` mais sans montant connu : `ClaimNb` mis à 0 (sévérité inconnue).
- Chaque sinistre est écrêté à 200 000 € (montant brut conservé dans `ClaimAmountRaw`).
- Âges (conducteur, véhicule) et bonus-malus découpés en classes : effets non linéaires.
- `log(Density)` : la densité varie de 1 à 27 000 habitants/km².
- Découpage 60 / 20 / 20 stratifié sur la présence de sinistre.

## Équipe

| Membre | Parties |
|---|---|
| Membre 1 | Données, calibration, prédiction conforme, distribution shift, reproductibilité, slides |
| Membre 2 | Modélisation probabiliste, GLM classique, PyMC (MCMC / VI), comparaison des méthodes, analyse critique |
