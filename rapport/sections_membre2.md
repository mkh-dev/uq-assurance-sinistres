# Sections du rapport — Membre 2 (modélisation, comparaison des méthodes, analyse critique)

> Brouillon à intégrer dans le rapport final. Les chiffres viennent des notebooks 02 et 03
> (exécution du 05/12/2026 sur la copie CASdatasets du jeu de données, 677 991 contrats) : **vérifier qu'ils
> n'ont pas bougé après l'exécution finale sur OpenML** (`results/metriques_glm.csv`, `results/comparaison_modeles.csv`,
> `results/bayes_*.csv`).

---

## 3. Modélisation probabiliste

### 3.1 Décomposition fréquence × sévérité

Le coût annuel d'un contrat $i$ s'écrit $S_i = \sum_{j=1}^{N_i} Y_{ij}$, où $N_i$ est le nombre de sinistres
sur la période d'exposition $e_i$ (en années) et $Y_{ij}$ le coût du $j$-ième sinistre. En supposant les coûts
i.i.d. et indépendants du nombre de sinistres, $\mathbb E[S_i] = \mathbb E[N_i]\,\mathbb E[Y_{i1}]$ : on modélise
séparément la **fréquence** et la **sévérité**, ce qui est la pratique standard en tarification automobile.

**Fréquence.** $N_i \sim \text{Poisson}(\lambda_i e_i)$ avec $\log \lambda_i = \alpha_0 + x_i^\top \alpha$.
L'exposition entre comme *offset* ($\log e_i$) : $\lambda_i$ est une fréquence **annuelle**.

**Sévérité.** Pour un contrat sinistré, $Y_{ij} \sim \text{Gamma}(k, \text{moyenne } \mu_i)$, de variance $\mu_i^2/k$,
avec $\log \mu_i = \beta_0 + x_i^\top \beta$. On observe le coût moyen $\bar Y_i$ des $n_i$ sinistres, qui suit
exactement une $\text{Gamma}(n_i k, \text{moyenne } \mu_i)$.

**Variables** ($x_i$) : zone, marque, carburant, classes d'âge du conducteur et du véhicule, puissance (catégorielles,
codage one-hot), bonus-malus et log-densité (standardisés), région. Le lien log rend les effets multiplicatifs et
interprétables (« ×1,5 sur la fréquence pour un écart-type de bonus-malus »).

### 3.2 Modèle classique : GLM estimé par maximum de vraisemblance (notebook 02)

Les deux GLM sont estimés par scikit-learn (`PoissonRegressor`, `GammaRegressor`, solveur de Newton) sur les
406 794 contrats du train, avec une pénalité ridge négligeable ($\alpha = 10^{-4}$) qui rend la solution unique
malgré le one-hot complet. La forme $k$ de la Gamma n'est pas estimée par scikit-learn : nous l'estimons par
**maximum de vraisemblance** ($\hat\phi = 1/\hat k = 1{,}23$). L'estimateur de Pearson, classique dans les manuels,
donne $\hat\phi = 11{,}4$ : il somme des résidus au carré et est dominé par quelques sinistres de 100 000 à
200 000 €, ce qui produirait des quantiles absurdes (médiane d'un sinistre de quelques euros).

### 3.3 Modèle bayésien hiérarchique (notebook 03, `src/models_bayes.py`)

Même vraisemblance, avec des lois a priori et un **effet région hiérarchique** :

$$\log \lambda_i = \alpha_0 + x_i^\top\alpha + u_{r[i]}, \qquad \log \mu_i = \beta_0 + x_i^\top\beta + v_{r[i]}$$

| Paramètre | Loi a priori | Justification |
|---|---|---|
| $\alpha_0$ | $\mathcal N(\log 0{,}07;\ 1)$ | fréquence annuelle de l'ordre de 7 % |
| $\beta_0$ | $\mathcal N(\log 2000;\ 1)$ | coût moyen d'un sinistre de l'ordre de 2 000 € |
| $\alpha_j, \beta_j$ | $\mathcal N(0;\ 0{,}5)$ | facteurs multiplicatifs entre ×0,37 et ×2,7 à 2 écarts-types |
| $u_r = \sigma_u z_r$, $v_r = \sigma_v z'_r$ | $z_r, z'_r \sim \mathcal N(0,1)$ ; $\sigma_u, \sigma_v \sim \text{HalfNormal}(0{,}3)$ | régions échangeables, *partial pooling* |
| $k$ | $\text{Gamma}(2, 2)$ | forme de la Gamma, moyenne a priori 1 |

*Figure 20 : graphe du modèle (notation en plaques).*

**Choix de modélisation.**
- *Hiérarchie sur la région* : les petites régions (Corse, Limousin) ont peu de contrats ; leur effet est rétréci
  vers 0 en proportion du manque de données. Une région **jamais vue** reçoit un effet tiré de $\mathcal N(0, \sigma_u)$ :
  l'incertitude épistémique augmente là où le modèle extrapole (scénario de shift).
- *Paramétrisation non centrée* ($u_r = \sigma_u z_r$) : évite la géométrie en entonnoir qui fait diverger NUTS.
- *Modalité de référence = la plus fréquente* (31-40 ans, puissance 6, etc.) : un premier essai avec la première modalité
  alphabétique (18-20 ans, puissance 10, très rares) donnait un intercept mal identifié, corrélé à tous les coefficients
  de sa variable ($\hat R = 1{,}03$, ESS = 250 pour la fréquence). Avec la modalité la plus fréquente : $\hat R = 1{,}008$, ESS = 600.
- *Vérification a priori* : les fréquences annuelles simulées à partir des priors ont une médiane de 12 % et un
  intervalle à 90 % de [2,5 %, 95 %] : larges, mais sans valeurs absurdes, et contenant la valeur observée (7,3 %).
- *Données* : NUTS sur 400 000 contrats serait trop long ; la fréquence est estimée sur un sous-échantillon stratifié
  de **50 000 contrats**, la sévérité sur les **14 966 contrats sinistrés** du train.

**Prédictions.** Pour chaque contrat, les quantités du format commun sont des moyennes sur 1 000 tirages a posteriori
(loi prédictive a posteriori) : $p_{\text{claim}} = \mathbb E_\theta[1 - e^{-\lambda_i(\theta) e_i}]$, et son écart-type
`p_claim_sd` mesure l'**incertitude épistémique**. La loi prédictive d'un sinistre (mélange de Gamma sur les tirages)
est approchée par une Gamma de même moyenne et variance, dont on donne les quantiles 5 %, 50 %, 95 % et la forme.

---

## 4. Comparaison des méthodes d'inférence

Trois méthodes approchent la loi des paramètres du même modèle :

| | Maximum de vraisemblance (GLM) | MCMC : NUTS | Variationnel : ADVI |
|---|---|---|---|
| Résultat | un point $\hat\theta$ | tirages de $p(\theta \mid y)$ | gaussienne diagonale $q(\theta) \approx p(\theta\mid y)$ |
| Incertitude épistémique | aucune (sauf matrice d'information) | exacte asymptotiquement | sous-estimée (*mean-field*) |
| Diagnostic | convergence de Newton | $\hat R$, ESS, divergences | convergence de l'ELBO |

### 4.1 Diagnostics

NUTS (échantillonneur `nutpie`, 4 chaînes × 1 000 tirages après 1 000 itérations d'adaptation) :
aucune divergence dans les trois scénarios (`results/bayes_diagnostics.csv`). Fréquence : $\hat R_{\max} \le 1{,}008$,
ESS$_{\min} \ge 480$, sous les seuils recommandés (1,01 et 400). Sévérité : $\hat R_{\max}$ entre 1,013 et 1,018,
ESS$_{\min}$ entre 190 et 320 : juste au-dessus du seuil strict, à cause de la corrélation entre l'intercept $\beta_0$
et la moyenne des effets régionaux ($\sigma_v \approx 0{,}25$). C'est suffisant pour nos conclusions ; doubler le nombre
de tirages le corrigerait. Les traces se superposent (figure 21). L'ELBO d'ADVI se stabilise bien avant les 30 000
itérations (figure 22).

**Vérification a posteriori (*posterior predictive check*, figure 26).** On simule 200 jeux de données à partir de
la loi a posteriori NUTS sur les contrats d'entraînement. Fréquence : les nombres de contrats à 0, 1 et 3+ sinistres
observés tombent dans l'intervalle à 90 % des simulations, mais les contrats à 2 sinistres sont sous-estimés
(96 observés contre [52 ; 80] simulés) : il reste de la sur-dispersion. Sévérité : 42,7 % des contrats sinistrés ont
un coût moyen entre 1 100 et 1 250 €, contre 3,8 % dans les simulations ; la Gamma est trop dispersée au centre
(quartiles simulés 447-2 694 € contre 715-1 228 € observés) et trop légère dans la queue (quantile 99 % : 10 780 €
contre 16 323 €).

### 4.2 NUTS contre ADVI

Les moyennes a posteriori concordent ; les écarts-types d'ADVI sont un peu plus petits en médiane (ratio ADVI/NUTS =
0,89 pour la fréquence, 0,88 pour la sévérité ; figure 23), et beaucoup plus petits pour l'intercept (×0,24 et ×0,19)
et les hyperparamètres ($\sigma_u$ : ×0,69 ; $\sigma_v$ : ×0,29). ADVI estime aussi $\sigma_v$ à 0,163 contre 0,254
pour NUTS, et $\sigma_u$ à 0,061 contre 0,076. C'est le comportement attendu de l'approximation *mean-field* :
en minimisant $KL(q\,\|\,p)$ avec une $q$ sans corrélations, ADVI produit une loi trop concentrée. Conséquence directe :
sous shift, l'incertitude épistémique d'ADVI augmente moins que celle de NUTS (§4.4).

### 4.3 Performances prédictives et coût de calcul (test, 135 599 contrats)

| Modèle | Déviance Poisson | Gini fréquence | Brier | NLL | ECE | Gini prime pure | Coût prédit/observé | Temps d'entraînement |
|---|---|---|---|---|---|---|---|---|
| GLM (406 794 contrats) | 0,4580 | 0,285 | 0,0346 | 0,1498 | 0,0062 | 0,345 | 0,98 | 3 s |
| GLM fréquence (50 000) | 0,4597 | 0,273 | 0,0347 | 0,1502 | 0,0066 | – | – | 0,2 s |
| Bayes NUTS (50 000) | 0,4594 | 0,276 | 0,0347 | 0,1501 | 0,0064 | 0,340 | 0,98 | 10 min 11 s |
| Bayes ADVI (50 000) | 0,4594 | 0,276 | 0,0347 | 0,1501 | 0,0063 | 0,340 | 0,98 | 1 min 41 s |

**Lecture.**
- À données égales (50 000 contrats), les trois inférences prédisent pratiquement la même chose : avec ~50 paramètres
  et 50 000 observations, la loi a posteriori est concentrée et sa moyenne est proche du maximum de vraisemblance.
- Le léger avantage du GLM complet vient de la **taille des données** (8 fois plus de contrats), pas de la méthode.
- Le $D^2$ de la fréquence est faible (≈ 4 %) pour tous : la survenue d'un sinistre est dominée par l'aléa
  (incertitude **aléatoire**), alors que le classement des assurés reste bon (Gini ≈ 0,28 à 0,34).
- **Coût** : NUTS est ~200 fois plus lent que le GLM et ~6 fois plus lent qu'ADVI, sur 8 fois moins de données
  (prédire les 135 599 contrats du test avec 1 000 tirages prend en plus ~10 s).
  Sans `nutpie`, NUTS de PyMC est encore ~13 fois plus lent (8 min contre 38 s sur un test court).

### 4.4 Incertitude épistémique et distribution shift

| Scénario | Population | NUTS : sd relatif de $p_{\text{claim}}$ | ADVI : sd relatif | $p_{\text{claim}}$ moyen NUTS | Fréquence observée |
|---|---|---|---|---|---|
| Région | test ID | 0,145 | 0,159 | 0,037 | 0,037 |
| Région | Île-de-France (OOD) | 0,211 | 0,174 | 0,040 | 0,034 |
| Âge | test ID | 0,153 | 0,167 | 0,036 | 0,036 |
| Âge | < 25 ans (OOD) | 0,199 | 0,222 | 0,053 | 0,061 |

- L'incertitude épistémique est **plus grande là où les données manquent** : marques rares (figure 25),
  et surtout la région jamais vue, grâce à la hiérarchie (+45 % d'écart-type relatif avec NUTS).
- ADVI, qui sous-estime $\sigma_u$, ne voit presque pas ce signal (+9 %).
- Pour les jeunes conducteurs, la classe d'âge inconnue reçoit l'effet de la classe de référence (31-40 ans) : le modèle
  sous-estime leur fréquence (5,3 % contre 6,1 %). Son incertitude augmente (+30 % avec NUTS) parce que ces contrats
  ont d'autres caractéristiques rares (bonus-malus élevé), pas parce qu'il sait que leur âge est hors du train. L'incertitude épistémique ne protège que
  contre ce que la structure du modèle sait représenter.
- Elle reste **petite** devant l'incertitude aléatoire : `p_claim_sd` ≈ 0,005 pour une probabilité ≈ 0,04.
- Rappel GLM (notebook 02) : sur les moins de 25 ans il prédit 1 584 sinistres pour 2 011 observés et la moitié de
  leur coût, sans aucun signal d'alerte.

---

## 7. Analyse critique (partie modélisation)

1. **Indépendance fréquence / sévérité.** $\mathbb E[S] = \mathbb E[N]\,\mathbb E[Y]$ suppose que le nombre et le coût
   des sinistres sont indépendants. C'est discutable (un conducteur à risque peut avoir des accidents plus graves) ;
   un modèle Tweedie ou un modèle joint permettrait de le tester.
2. **La loi Gamma est mal adaptée à la sévérité.** Un grand nombre de sinistres valent presque exactement 1 172 €
   (indemnisation forfaitaire) et la queue est lourde (le 1 % des plus gros sinistres représente 29 % du coût).
   La Gamma lisse ne reproduit ni ce pic ni cette queue (figures 19 et 26 : 42,7 % des contrats
   sinistrés entre 1 100 et 1 250 €, contre 3,8 % simulés) : les quantiles à 5 % et 95 % couvrent 95 %
   des sinistres au lieu de 90 %. Un mélange (masse en 1 172 € + Gamma + Pareto pour la queue) serait plus fidèle ;
   la prédiction conforme corrige la couverture sans changer de loi (notebook 05).
3. **Sur-dispersion de la fréquence.** Le *posterior predictive check* sous-estime les contrats à 2 sinistres :
   la Poisson suppose variance = moyenne, alors qu'une hétérogénéité non observée entre assurés subsiste. Une loi
   binomiale négative ou un effet aléatoire par assuré la représenterait.
4. **Écrêtage à 200 000 €.** Il stabilise l'estimation mais sous-estime le coût des sinistres extrêmes, ceux qui
   pèsent le plus pour un assureur.
5. **Sous-échantillon pour le MCMC.** NUTS n'utilise que 50 000 contrats sur 406 794 pour la fréquence : son
   incertitude épistémique est donc surestimée par rapport à un modèle sur tout le train (≈ $\sqrt 8 \approx 2{,}8$ fois).
   La comparaison avec le GLM complet mélange l'effet de la méthode et celui de la taille des données ; d'où la ligne
   « GLM fréquence (50 000) ».
6. **ADVI mean-field** sous-estime la variance de l'intercept et des hyperparamètres $\sigma$ (et la valeur de $\sigma_v$) :
   en distribution son `p_claim_sd` reste comparable à NUTS, mais sous shift son signal d'alerte est 5 fois plus faible. Une approximation *full-rank* ou un flot normalisant
   corrigerait en partie, pour un coût plus élevé.
7. **Seule la région est hiérarchique.** Une classe d'âge jamais vue reçoit l'effet de la référence ; l'incertitude
   n'augmente qu'à travers les autres variables, sans que le modèle sache que l'âge est hors du train. Des effets lisses (splines, processus gaussien sur l'âge) ou hiérarchiques sur toutes les
   variables catégorielles étendraient la protection.
8. **Approximation de la loi prédictive de sévérité** par une Gamma (moment matching) : négligeable ici car la part
   épistémique est faible devant la part aléatoire ($k \approx 0{,}8$), mais à vérifier sur de petits échantillons.
9. **Incertitude épistémique ≠ calibration.** Les modèles bayésiens ne sont pas mieux calibrés que le GLM en moyenne
   (même ECE) ; ils apportent une information supplémentaire par contrat, utile pour détecter certaines
   extrapolations. Les garanties de couverture sans hypothèse de modèle viennent de la prédiction conforme.
10. **Reproductibilité.** Graine fixée partout ; les résultats NUTS peuvent varier très légèrement selon la plateforme
   et la version de PyMC/nutpie (PyMC 6.4 et ArviZ 1.3 dans nos tests ; le code accepte aussi PyMC 5).
