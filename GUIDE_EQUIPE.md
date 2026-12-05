# Guide d'équipe (à lire une fois)

## Règles Git pour ne jamais se marcher dessus

1. **Chacun travaille dans ses propres notebooks** (voir le tableau du README). On ne modifie pas le notebook de l'autre.
2. **Avant de commencer à travailler** : `git pull`
3. **Quand quelque chose marche** :
   ```bash
   git add .
   git commit -m "notebook 02 : GLM Poisson entraîné"
   git push
   ```
4. Si on doit modifier `src/data.py` (utilisé par les deux), on prévient l'autre avant.
5. Avant de pousser, on lance `python -m pytest -q` : tout doit être vert.

Si Git en ligne de commande fait peur : **GitHub Desktop** fait la même chose avec des boutons (Pull / Commit / Push).

## Ce que le prof va vérifier (grille)

| Critère | % | Où c'est dans le projet |
|---|---|---|
| Problème et données | 10 | notebook 01 + `src/data.py` |
| Modélisation probabiliste | 15 | notebook 03 (vraisemblance, priors, graphe du modèle) |
| Comparaison des méthodes | 20 | notebooks 02 + 03 (performances ET temps de calcul) |
| Calibration | 15 | notebook 04 |
| Shift / conforme | 15 | notebooks 05 + 06 |
| Analyse critique | 10 | rapport, section Limites |
| Reproductibilité | 10 | README, tests, notebooks exécutables de bout en bout |
| Oral | 5 | slides |

## Avant le rendu (48 h avant la soutenance)

- [ ] Cloner le repo dans un **nouveau dossier**, installer l'environnement, tout relancer : zéro erreur
- [ ] « Restart & Run All » sur chaque notebook
- [ ] Toutes les figures du rapport sont dans `results/figures/`
- [ ] Le rapport (8 à 12 pages) est dans `rapport/`
- [ ] Chacun sait expliquer les parties de l'autre

## Démarrage du Membre 2 (modèles)

1. Accepter l'invitation GitHub, puis cloner le dépôt :
   `git clone https://github.com/mkh-dev/uq-assurance-sinistres.git`
2. Installer : double-clic sur `installer_et_lancer.bat` (Windows) ou `bash installer_et_lancer.sh` (Mac/Linux).
   Pas besoin d'Anaconda : le script installe Miniforge si conda est absent (Windows).
3. Vérifier que tout marche : `lancer_ma_partie.bat` puis `lancer_interface.bat`.
4. Créer `notebooks/02_modele_classique.ipynb` et `notebooks/03_modele_bayesien.ipynb`
   (noyau Jupyter : « Python (uq-assurance) »).

### Brancher ses modèles sur la calibration et les intervalles conformes

Il suffit d'écrire ses prédictions au format commun : les notebooks 04 à 06 et l'interface
les détectent tout seuls.

```python
from src import data, predictions

df = data.build_dataframe()
s = data.split_data(df)                          # train / calib / test
shift = data.make_shift_split(df, "region")      # train / calib / test_id / test_ood

# ... entraîner le modèle sur s["train"], puis pour chaque découpage :
pred = pd.DataFrame({
    "IDpol": s["test"].index,
    "p_claim": 1 - np.exp(-mu_freq),   # mu_freq = nb de sinistres attendu sur la période (Exposure inclus)
    "mu_freq": mu_freq,
    "mu_sev": mu_sev,                  # coût moyen attendu d'un sinistre
    "sev_q05": q05, "sev_q50": q50, "sev_q95": q95,   # quantiles du coût d'UN sinistre
    "mu_pp": mu_freq / s["test"]["Exposure"] * mu_sev,
    # optionnel : "sev_shape" (forme de la Gamma), "p_claim_sd" (écart-type a posteriori, bayésien)
})
predictions.save(pred, "glm", "test")   # noms de modèle : glm, bayes_nuts, bayes_advi
```

Découpages à produire : `calib`, `test` (avec `s`) et `calib_shift`, `test_id`, `test_ood`
(avec `shift`, en réentraînant le modèle sur `shift["train"]`). Optionnel : `calib_shift_age`,
`test_id_age`, `test_ood_age` avec `make_shift_split(df, "age")`.

Exemple complet à imiter : `src/models_baseline.py` (GLM provisoire).
Ensuite, relancer `lancer_ma_partie.bat` : tous les tableaux et figures intègrent les nouveaux modèles.
