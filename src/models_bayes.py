"""Modèle BAYÉSIEN fréquence × sévérité (notebook 03), avec PyMC.

Même structure que le GLM classique (notebook 02), mais :
  - tous les coefficients ont une loi a priori ;
  - l'effet de la RÉGION est hiérarchique : u_r ~ Normal(0, sigma_region),
    sigma_region étant lui-même appris (les régions « s'empruntent » de
    l'information ; une région jamais vue reçoit un effet tiré de N(0, sigma_region)) ;
  - on obtient une LOI a posteriori des paramètres, approchée de deux façons :
      * MCMC (NUTS)  : exact asymptotiquement, mais lent ;
      * VI (ADVI)    : approximation gaussienne (mean-field), rapide.

Modèle (contrat i, région r[i], exposition e_i, variables x_i) :

    Fréquence    N_i ~ Poisson(lambda_i * e_i)
                 log lambda_i = a0 + x_i' a + u_r[i]
    Sévérité     Ybar_i | N_i = n ~ Gamma(forme n*k, moyenne mu_i)   (moyenne de n sinistres Gamma(k, mu_i))
                 log mu_i = b0 + x_i' b + v_r[i]
    A priori     a0 ~ N(log 0.07, 1)      b0 ~ N(log 2000, 1)
                 a, b ~ N(0, 0.5)         (effets multiplicatifs plausibles : x0.4 à x2.7 à 2 sigma)
                 u_r ~ N(0, s_u), v_r ~ N(0, s_v),  s_u, s_v ~ HalfNormal(0.3)
                 k ~ Gamma(2, 2)          (forme de la Gamma, moyenne a priori 1 = loi exponentielle)

Les prédictions respectent le format commun de src/predictions.py, avec en plus
`p_claim_sd` (écart-type a posteriori de p_claim = incertitude ÉPISTÉMIQUE).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import MODEL_NUM_FEATURES, severity_subset

# Mêmes variables que le GLM, SAUF la région, traitée à part (effet hiérarchique)
CAT_FEATURES = ["Area", "VehBrand", "VehGas", "DrivAgeBin", "VehAgeBin", "VehPowerCat"]
NUM_FEATURES = list(MODEL_NUM_FEATURES)


def make_preprocessor(train: pd.DataFrame | None = None) -> ColumnTransformer:
    """One-hot avec une modalité de RÉFÉRENCE retirée par variable (absorbée par l'intercept),
    sinon les paramètres sont redondants et le MCMC erre sur une crête.

    La référence est la modalité LA PLUS FRÉQUENTE du train (si `train` est donné) : l'intercept
    correspond alors à un profil courant, bien estimé. Avec la première modalité alphabétique
    (ex. conducteurs de 18-20 ans, très rares), l'intercept serait mal déterminé et fortement
    corrélé à tous les coefficients de la variable : NUTS mélange mal et ADVI (qui ignore les
    corrélations) sous-estime fortement son incertitude.
    """
    if train is None:
        drop = "first"
    else:
        drop = [str(train[c].astype(str).value_counts().idxmax()) for c in CAT_FEATURES]
    return ColumnTransformer(
        [("cat", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False),
          CAT_FEATURES),
         ("num", StandardScaler(), NUM_FEATURES)],
        verbose_feature_names_out=False,
    )


def _as_str(df: pd.DataFrame) -> pd.DataFrame:
    """Catégories en texte, pour que la modalité de référence (texte) soit reconnue."""
    df = df[CAT_FEATURES + NUM_FEATURES].copy()
    for c in CAT_FEATURES:
        df[c] = df[c].astype(str)
    return df


def _has_nutpie() -> bool:
    try:
        import nutpie  # noqa: F401
        return True
    except ImportError:
        return False


def group(idata, name: str = "posterior"):
    """Un groupe (posterior, sample_stats, prior_predictive...) en xarray.Dataset,
    compatible PyMC 5 (InferenceData) et PyMC 6 (DataTree)."""
    g = getattr(idata, name) if hasattr(idata, name) else idata[name]
    return g.to_dataset() if hasattr(g, "to_dataset") else g


class BayesFreqSev:
    """Fréquence Poisson + sévérité Gamma, effets région hiérarchiques, inférence NUTS ou ADVI."""

    def __init__(self, method: str = "nuts", draws: int = 1000, tune: int = 1000,
                 chains: int = 4, advi_iter: int = 30_000, seed: int = config.SEED):
        if method not in ("nuts", "advi"):
            raise ValueError("method = 'nuts' ou 'advi'")
        self.method, self.draws, self.tune, self.chains = method, draws, tune, chains
        self.advi_iter, self.seed = advi_iter, seed

    # ------------------------------------------------------------------ données
    def _region_index(self, df: pd.DataFrame) -> np.ndarray:
        """Indice de région ; -1 si la région n'a jamais été vue à l'entraînement."""
        lookup = {r: i for i, r in enumerate(self.regions_)}
        return df["Region"].astype(str).map(lookup).fillna(-1).astype(int).to_numpy()

    # ------------------------------------------------------------------ modèles PyMC
    def _build_freq(self, X, region, exposure, y):
        import pymc as pm
        coords = {"feature": self.features_, "region": self.regions_}
        with pm.Model(coords=coords) as m:
            a0 = pm.Normal("a0", np.log(0.07), 1.0)
            a = pm.Normal("a", 0.0, 0.5, dims="feature")
            s_u = pm.HalfNormal("sigma_region", 0.3)
            z_u = pm.Normal("z_region", 0.0, 1.0, dims="region")       # paramétrisation non centrée
            u = pm.Deterministic("u_region", s_u * z_u, dims="region")
            log_lam = a0 + pm.math.dot(X, a) + u[region]
            pm.Poisson("N", mu=pm.math.exp(log_lam) * exposure, observed=y)
        return m

    def _build_sev(self, X, region, n, y):
        import pymc as pm
        coords = {"feature": self.features_, "region": self.regions_}
        with pm.Model(coords=coords) as m:
            b0 = pm.Normal("b0", np.log(2000.0), 1.0)
            b = pm.Normal("b", 0.0, 0.5, dims="feature")
            s_v = pm.HalfNormal("sigma_region", 0.3)
            z_v = pm.Normal("z_region", 0.0, 1.0, dims="region")
            v = pm.Deterministic("v_region", s_v * z_v, dims="region")
            k = pm.Gamma("k", alpha=2.0, beta=2.0)
            mu = pm.math.exp(b0 + pm.math.dot(X, b) + v[region])
            # moyenne de n sinistres i.i.d. Gamma(k, moyenne mu) = Gamma(n k, moyenne mu)
            pm.Gamma("Ybar", alpha=n * k, beta=n * k / mu, observed=y)
        return m

    def _infer(self, model):
        import pymc as pm
        from pymc.variational.callbacks import CheckParametersConvergence
        with model:
            if self.method == "nuts":
                # nutpie (NUTS écrit en Rust) est ~10x plus rapide que le NUTS par défaut de PyMC
                # sur ce modèle ; on l'utilise s'il est installé.
                self.sampler_ = "nutpie" if _has_nutpie() else "pymc"
                idata = pm.sample(draws=self.draws, tune=self.tune, chains=self.chains,
                                  cores=min(self.chains, 4), target_accept=0.9,
                                  nuts_sampler=self.sampler_,
                                  random_seed=self.seed, progressbar=False)
                self.elbo_ = None
            else:
                approx = pm.fit(n=self.advi_iter, method="advi", random_seed=self.seed,
                                progressbar=False,
                                callbacks=[CheckParametersConvergence(tolerance=1e-3)])
                idata = approx.sample(self.draws * self.chains, random_seed=self.seed)
                self.sampler_ = "advi"
                self.elbo_ = -np.asarray(approx.hist)
        return idata

    # ------------------------------------------------------------------ API
    def fit(self, train_freq: pd.DataFrame, train_sev: pd.DataFrame | None = None):
        """train_freq : contrats pour la fréquence (sous-échantillon conseillé, MCMC lent) ;
        train_sev : contrats sinistrés pour la sévérité (défaut : ceux de train_freq)."""
        if train_sev is None:
            train_sev = severity_subset(train_freq)
        self.pre_ = make_preprocessor(train_freq).fit(_as_str(train_freq))
        self.features_ = list(self.pre_.get_feature_names_out())
        self.regions_ = sorted(train_freq["Region"].astype(str).unique())

        t0 = time.perf_counter()
        self.freq_model_ = self._build_freq(self.pre_.transform(_as_str(train_freq)),
                                            self._region_index(train_freq),
                                            train_freq["Exposure"].to_numpy(),
                                            train_freq["ClaimNb"].to_numpy())
        self.idata_freq_ = self._infer(self.freq_model_)
        self.time_freq_ = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.sev_model_ = self._build_sev(self.pre_.transform(_as_str(train_sev)),
                                          self._region_index(train_sev),
                                          train_sev["ClaimNb"].to_numpy(),
                                          train_sev["AvgClaimAmount"].to_numpy())
        self.idata_sev_ = self._infer(self.sev_model_)
        self.time_sev_ = time.perf_counter() - t0
        self.fit_time_ = self.time_freq_ + self.time_sev_
        self._extract_draws()
        return self

    def _extract_draws(self, max_draws: int = 1000):
        """Tirages a posteriori à plat (au plus max_draws, pour la prédiction)."""
        pf = group(self.idata_freq_).stack(s=("chain", "draw"))
        ps = group(self.idata_sev_).stack(s=("chain", "draw"))
        S = pf.sizes["s"]
        idx = np.random.default_rng(self.seed).choice(S, size=min(max_draws, S), replace=False)
        self.draws_ = {
            "a0": pf["a0"].values[idx], "a": pf["a"].values[:, idx].T,
            "u": pf["u_region"].values[:, idx].T, "s_u": pf["sigma_region"].values[idx],
            "b0": ps["b0"].values[idx], "b": ps["b"].values[:, idx].T,
            "v": ps["v_region"].values[:, idx].T, "s_v": ps["sigma_region"].values[idx],
            "k": ps["k"].values[idx],
        }

    def predict(self, df: pd.DataFrame, chunk: int = 20_000) -> pd.DataFrame:
        """Moyennes et écarts-types a posteriori, au format commun."""
        d = self.draws_
        rng = np.random.default_rng(self.seed)
        # même effet tiré pour une région inconnue sur tous les morceaux
        s_new_u = rng.normal(size=len(d["a0"])) * d["s_u"]
        s_new_v = rng.normal(size=len(d["a0"])) * d["s_v"]
        out = []
        for start in range(0, len(df), chunk):
            part = df.iloc[start:start + chunk]
            X = self.pre_.transform(_as_str(part))
            reg = self._region_index(part)
            e = part["Exposure"].to_numpy()
            U = np.where(reg[None, :] >= 0, d["u"][:, np.maximum(reg, 0)], s_new_u[:, None])
            V = np.where(reg[None, :] >= 0, d["v"][:, np.maximum(reg, 0)], s_new_v[:, None])
            rate = np.exp(d["a0"][:, None] + d["a"] @ X.T + U)       # (tirages, contrats)
            mu_sev = np.exp(d["b0"][:, None] + d["b"] @ X.T + V)
            p = 1.0 - np.exp(-rate * e[None, :])
            # Loi prédictive d'UN sinistre = mélange des Gamma(k_s, mu_s) sur les tirages ;
            # approchée par une Gamma de même moyenne et même variance.
            k = d["k"][:, None]
            m1 = mu_sev.mean(0)
            var = (mu_sev ** 2 / k).mean(0) + mu_sev.var(0)
            shape = m1 ** 2 / var
            g = stats.gamma(a=shape, scale=m1 / shape)
            out.append(pd.DataFrame({
                "IDpol": part.index.to_numpy(),
                "p_claim": p.mean(0),
                "mu_freq": (rate * e[None, :]).mean(0),
                "mu_sev": m1,
                "sev_q05": g.ppf(0.05), "sev_q50": g.ppf(0.50), "sev_q95": g.ppf(0.95),
                "mu_pp": (rate * mu_sev).mean(0),
                "sev_shape": shape,
                "p_claim_sd": p.std(0),
                "mu_pp_sd": (rate * mu_sev).std(0),
            }))
        return pd.concat(out, ignore_index=True)

    def posterior_draws(self, df: pd.DataFrame, n_draws: int = 200):
        """Tirages a posteriori, par contrat, de la fréquence annuelle lambda, du coût moyen mu
        et de la forme k (pour les posterior predictive checks). Formes : (n_draws, n_contrats)."""
        d = self.draws_
        idx = np.arange(min(n_draws, len(d["a0"])))
        rng = np.random.default_rng(self.seed)
        X = self.pre_.transform(_as_str(df))
        reg = self._region_index(df)
        new_u = rng.normal(size=len(idx)) * d["s_u"][idx]
        new_v = rng.normal(size=len(idx)) * d["s_v"][idx]
        U = np.where(reg[None, :] >= 0, d["u"][idx][:, np.maximum(reg, 0)], new_u[:, None])
        V = np.where(reg[None, :] >= 0, d["v"][idx][:, np.maximum(reg, 0)], new_v[:, None])
        lam = np.exp(d["a0"][idx, None] + d["a"][idx] @ X.T + U)
        mu = np.exp(d["b0"][idx, None] + d["b"][idx] @ X.T + V)
        return lam, mu, d["k"][idx]

    # ------------------------------------------------------------------ diagnostics
    def summary(self, var_names=None) -> pd.DataFrame:
        import arviz as az
        tabs = []
        for name, idata, default in [("freq", self.idata_freq_, ["a0", "sigma_region"]),
                                     ("sev", self.idata_sev_, ["b0", "sigma_region", "k"])]:
            t = az.summary(idata, var_names=var_names or default)
            t.index = [f"{name}:{i}" for i in t.index]
            tabs.append(t)
        return pd.concat(tabs)
