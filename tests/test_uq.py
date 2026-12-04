"""Tests de la calibration, de la prédiction conforme et du GLM provisoire."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import calibration as cal
from src import conformal as cp
from src import data, models_baseline, predictions
from tests.test_data import fake_raw


# --------------------------------------------------------------------------- calibration
def test_perfectly_calibrated_probabilities_have_small_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.2, 200_000)
    y = rng.uniform(size=p.size) < p
    assert cal.ece(p, y) < 0.005
    # un modèle 2x trop optimiste est mal calibré
    assert cal.ece(p / 2, y) > 0.02


def test_brier_and_nll():
    y = np.array([0, 1, 0, 1])
    assert cal.brier([0, 1, 0, 1], y) == 0
    assert cal.nll_bernoulli([0.5] * 4, y) == pytest.approx(np.log(2))


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(-3, 1, 100_000)
    p_true = 1 / (1 + np.exp(-z))
    y = rng.uniform(size=z.size) < p_true
    p_overconfident = 1 / (1 + np.exp(-2 * z))     # logits x2 -> trop sûr de lui
    ts = cal.TemperatureScaling().fit(p_overconfident, y)
    assert ts.T_ == pytest.approx(2.0, rel=0.1)
    assert cal.nll_bernoulli(ts.transform(p_overconfident), y) < cal.nll_bernoulli(p_overconfident, y)


def test_platt_fixes_bias():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.1, 100_000)
    y = rng.uniform(size=p.size) < p
    biased = np.clip(p * 1.8, 0, 1)
    pl = cal.PlattScaling().fit(biased, y)
    assert abs(pl.transform(biased).mean() - y.mean()) < 0.003


def test_pit_uniform_when_model_true():
    rng = np.random.default_rng(3)
    mu, shape = rng.uniform(500, 3000, 50_000), 0.8
    y = rng.gamma(shape, mu / shape)
    pit = cal.pit_gamma(y, mu, shape)
    assert stats.kstest(pit, "uniform").pvalue > 0.01


# --------------------------------------------------------------------------- conformal
def _sev_frame(n, seed, shape=0.8, misspecified=True):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(500, 3000, n)
    y = rng.gamma(shape, mu / shape)
    # quantiles "faux" (trop étroits) pour vérifier que la prédiction conforme corrige
    s = 0.3 if misspecified else shape
    g = stats.gamma(a=s if not misspecified else 3.0, scale=mu / (s if not misspecified else 3.0))
    return pd.DataFrame({"AvgClaimAmount": y, "mu_sev": mu, "sev_q05": g.ppf(0.05),
                         "sev_q95": g.ppf(0.95), "grp": np.where(mu > 2000, "gros", "petit")})


def test_conformal_quantile_finite_sample():
    assert cp.conformal_quantile(np.arange(1, 9), 0.1) == np.inf       # n=8 trop petit pour 90 %
    assert cp.conformal_quantile(np.arange(1, 10), 0.1) == 9            # n=9 : le max
    assert cp.conformal_quantile(np.arange(1, 101), 0.1) == 91


@pytest.mark.parametrize("method", cp.METHODS)
def test_split_conformal_reaches_target_coverage(method):
    calib, test = _sev_frame(5000, 10), _sev_frame(20000, 11)
    low, high, _ = cp.fit_predict(method, calib, test, alpha=0.1)
    cov = cp.evaluate(test["AvgClaimAmount"], low, high)["couverture_%"]
    assert 88.5 < cov < 92.5


def test_raw_quantiles_undercover_and_cqr_fixes():
    calib, test = _sev_frame(5000, 12), _sev_frame(20000, 13)
    raw = cp.evaluate(test["AvgClaimAmount"], test["sev_q05"], test["sev_q95"])["couverture_%"]
    assert raw < 80
    tab = cp.compare_methods(calib, test)
    assert tab.loc["CQR", "couverture_%"] > 88


def test_mondrian_group_coverage():
    calib, test = _sev_frame(8000, 14), _sev_frame(20000, 15)
    low, high, _ = cp.fit_predict_mondrian("absolu", calib, test, "grp")
    by = cp.coverage_by_group(test["AvgClaimAmount"], low, high, test["grp"])
    assert (by["couverture_pct"] > 87).all()


def test_weighted_quantiles_reduce_to_standard_with_equal_weights():
    s = np.random.default_rng(4).exponential(size=999)
    q_std = cp.conformal_quantile(s, 0.1)
    q_w = cp.weighted_quantiles(s, np.ones_like(s), np.ones(5), 0.1)
    assert np.allclose(q_w, q_std)


def test_weighted_conformal_restores_coverage_under_shift():
    rng = np.random.default_rng(5)
    # la difficulté (bruit) dépend de x ; le test a plus de x élevés
    x_cal, x_te = rng.uniform(0, 1, 6000), rng.beta(4, 1, 6000)
    y_cal = rng.normal(0, 0.2 + 2 * x_cal)
    y_te = rng.normal(0, 0.2 + 2 * x_te)
    calib = pd.DataFrame({"AvgClaimAmount": y_cal, "mu_sev": 0.0, "sev_q05": 0.0, "sev_q95": 0.0})
    test = pd.DataFrame({"AvgClaimAmount": y_te, "mu_sev": 0.0, "sev_q05": 0.0, "sev_q95": 0.0})
    s_cal = np.abs(y_cal)
    q = cp.conformal_quantile(s_cal, 0.1)
    cov_std = np.mean(np.abs(y_te) <= q)
    w_cal, w_te, auc = cp.fit_density_ratio(x_cal[:, None], x_te[:, None])
    q_w = cp.weighted_quantiles(s_cal, w_cal, w_te, 0.1)
    cov_w = np.mean(np.abs(y_te) <= q_w)
    assert auc > 0.7
    assert cov_std < 0.86 and cov_w > 0.87


# --------------------------------------------------------------------------- GLM + format
def test_baseline_writes_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "PRED_DIR", tmp_path)
    f, s = fake_raw(20000, seed=1)
    df = data.add_features(data.add_targets(data.clean_and_merge(f, s)))
    models_baseline.run_all(df, verbose=False)
    assert "glm_provisoire" in predictions.available_models("test")
    for split in ["calib", "test", "calib_shift", "test_id", "test_ood",
                  "calib_shift_age", "test_id_age", "test_ood_age"]:
        out = predictions.load("glm_provisoire", split, df)
        assert out["p_claim"].between(0, 1).all()
        assert (out["sev_q05"] < out["sev_q50"]).all() and (out["sev_q50"] < out["sev_q95"]).all()
    assert (predictions.load("glm_provisoire", "test_ood", df)["Region"].astype(str) == "R11").all()


def test_save_rejects_wrong_format(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "PRED_DIR", tmp_path)
    with pytest.raises(ValueError):
        predictions.save(pd.DataFrame({"IDpol": [1]}), "x", "test")


def test_gamma_shape_mle_recovers_true_shape():
    rng = np.random.default_rng(6)
    for k in [0.5, 1.5, 4.0]:
        r = rng.gamma(k, 1 / k, 50_000)
        assert models_baseline.gamma_shape_mle(r) == pytest.approx(k, rel=0.05)


def test_demo_simulator():
    from src import demo
    f, s = fake_raw(30000, seed=2)
    df = data.add_features(data.add_targets(data.clean_and_merge(f, s)))
    sim = demo.Simulator(df)
    out = sim.predict({"DrivAge": 19, "Region": "R11"}, alpha=0.1)
    assert 0 < out["p_claim"] < 1 and out["mu_sev"] > 0
    assert out["age_bin"] == "18-20"
    for lo, hi in out["intervals"].values():
        assert 0 <= lo < hi
    # plus on demande de couverture, plus la fourchette conforme est large
    w = lambda a: np.subtract(*sim.predict({}, a)["intervals"]["Prédiction conforme (CQR log)"][::-1])
    assert w(0.05) > w(0.2)
