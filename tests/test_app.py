"""Tests des calculs et graphiques de l'interface (sans lancer Streamlit)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import analytics  # noqa: E402
import charts  # noqa: E402
import style  # noqa: E402
from src import data, demo, models_baseline, predictions  # noqa: E402
from tests.test_data import fake_raw  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("pred")
    old = predictions.PRED_DIR
    predictions.PRED_DIR = d
    f, s = fake_raw(40000, seed=4)
    df = data.add_features(data.add_targets(data.clean_and_merge(f, s)))
    models_baseline.run_all(df, verbose=False)
    yield df, demo.Simulator(df)
    predictions.PRED_DIR = old


def test_sensitivity(setup):
    df, sim = setup
    out = analytics.sensitivity(sim, demo.DEFAULT_PROFILE, "DrivAge", [20, 40, 60])
    assert len(out) == 3 and out["p_claim"].between(0, 1).all()


@pytest.mark.parametrize("recal", ["brut", "temperature", "platt"])
def test_reliability(setup, recal):
    tab, info = analytics.reliability("glm_provisoire", setup[0], recal, 10)
    assert len(tab) >= 5 and 0 <= info["ECE"] < 1


def test_conformal_live(setup):
    res = analytics.conformal_live("glm_provisoire", setup[0], 0.1, ["absolu", "cqr_log", "mondrian"])
    assert set(res["global"]) == {"Marge en euros", "CQR échelle log", "CQR log + Mondrian"}
    for v in res["global"].values():
        assert 80 < v["couverture_%"] < 97


@pytest.mark.parametrize("scenario", ["region", "age"])
def test_shift_live(setup, scenario):
    res = analytics.shift_live("glm_provisoire", setup[0], scenario)
    assert "CQR (échelle log)" in res["couverture"].index and 0.4 < res["auc"] <= 1


def test_charts_and_html(setup):
    df, sim = setup
    svg = charts.line_chart([1, 2, 3], {"a": ([1.0, 2.0, 1.5], "#000")}, highlight=(2, 2.0, "ici"),
                            ref=(1.2, "moyenne"), title="t")
    assert svg.count('class="pt"') == 3 and "<svg" in svg
    bars = charts.grouped_bars(["x", "y"], {"s1": ([90.0, 85.0], "#000"), "s2": ([88.0, float("nan")], "#111")},
                               target=(90, "cible"), counts=[10, 20])
    assert bars.count('class="pt"') == 3
    out = sim.predict(demo.DEFAULT_PROFILE, 0.1)
    ref = {"p_moyen": 0.07, "freq_moyenne": 0.07, "cout_moyen": 2000, "prime_moyenne": 140, "n_train": 1000}
    for h in [style.certificate(demo.DEFAULT_PROFILE, out, ref), style.fields(out, ref), style.ruler(out, 90)]:
        assert "\n" not in h and h.count("<div") == h.count("</div>")
