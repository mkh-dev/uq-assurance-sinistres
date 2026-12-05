"""Tests du modèle bayésien (src/models_bayes.py) sur de fausses données.

ADVI avec peu d'itérations : on vérifie la mécanique (format des prédictions,
région inconnue), pas la qualité statistique. ~20 s.
"""
import numpy as np
import pytest

from src import data, predictions
from tests.test_data import fake_raw

pytest.importorskip("pymc")
from src.models_bayes import BayesFreqSev  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    freq, sev = fake_raw(n=3000)
    df = data.add_features(data.add_targets(data.clean_and_merge(freq, sev)))
    s = data.make_shift_split(df, kind="region")          # R11 jamais vue à l'entraînement
    m = BayesFreqSev("advi", draws=100, chains=2, advi_iter=1500).fit(s["train"])
    return m, s


def test_predictions_have_common_format(fitted, tmp_path, monkeypatch):
    m, s = fitted
    pred = m.predict(s["test_id"])
    assert len(pred) == len(s["test_id"])
    assert pred.notna().all().all()
    assert ((pred["p_claim"] > 0) & (pred["p_claim"] < 1)).all()
    assert (pred["sev_q05"] < pred["sev_q50"]).all() and (pred["sev_q50"] < pred["sev_q95"]).all()
    assert (pred["p_claim_sd"] >= 0).all()
    monkeypatch.setattr(predictions, "PRED_DIR", tmp_path)
    predictions.save(pred, "bayes_test", "test_id")      # lève une erreur si une colonne manque


def test_unknown_region_gets_more_epistemic_uncertainty(fitted):
    m, s = fitted
    assert "R11" not in m.regions_
    sd_id = (m.predict(s["test_id"])["p_claim_sd"] / m.predict(s["test_id"])["p_claim"]).mean()
    pred_ood = m.predict(s["test_ood"])
    sd_ood = (pred_ood["p_claim_sd"] / pred_ood["p_claim"]).mean()
    assert sd_ood > sd_id
