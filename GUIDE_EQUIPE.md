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
