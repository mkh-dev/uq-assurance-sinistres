"""Tests de src/data.py sur de fausses données au format OpenML.

Lancer :  python -m pytest -q
Ces tests ne téléchargent rien : ils vérifient que le nettoyage et les
découpages fonctionnent et respectent les règles annoncées dans le rapport.
"""
import numpy as np
import pandas as pd
import pytest

from src import data, eda

REGIONS = ["R11", "R24", "R31", "R52", "R82", "R93"]


def fake_raw(n=3000, seed=0):
    """Fabrique des tables freq/sev qui imitent freMTPL2 (apostrophes comprises)."""
    rng = np.random.default_rng(seed)
    freq = pd.DataFrame({
        "IDpol": np.arange(1, n + 1).astype(float),
        "ClaimNb": rng.poisson(0.08, n),
        "Exposure": rng.uniform(0.01, 1.2, n),          # quelques valeurs > 1 (à écrêter)
        "Area": rng.choice([f"'{a}'" for a in "ABCDEF"], n),
        "VehPower": rng.integers(4, 16, n),
        "VehAge": rng.integers(0, 30, n),
        "DrivAge": rng.integers(18, 95, n),
        "BonusMalus": rng.integers(50, 230, n),
        "VehBrand": rng.choice([f"'B{i}'" for i in range(1, 15)], n),
        "VehGas": rng.choice(["'Regular'", "'Diesel'"], n),
        "Density": rng.integers(1, 27000, n),
        "Region": rng.choice([f"'{r}'" for r in REGIONS], n),
    })
    # sinistres : pour une partie des contrats ayant ClaimNb > 0
    claimants = freq.loc[freq["ClaimNb"] > 0, ["IDpol", "ClaimNb"]].iloc[:-5]  # 5 sans montant
    sev = claimants.loc[claimants.index.repeat(claimants["ClaimNb"]), ["IDpol"]].copy()
    sev["ClaimAmount"] = rng.lognormal(7, 1.3, len(sev))
    sev.iloc[0, 1] = 1_000_000  # un sinistre extrême
    return freq, sev


@pytest.fixture(scope="module")
def df():
    freq, sev = fake_raw()
    out = data.clean_and_merge(freq, sev)
    return data.add_features(data.add_targets(out))


def test_quotes_removed(df):
    assert not df["Region"].astype(str).str.contains("'").any()
    assert set(df["Region"].astype(str)) <= set(REGIONS)


def test_exposure_and_counts(df):
    assert df["Exposure"].between(0, 1, inclusive="right").all()
    assert df["ClaimNb"].between(0, 4).all()


def test_consistency_amount_vs_count(df):
    # Pas de sinistre sans montant, ni de montant sans sinistre
    assert ((df["ClaimNb"] > 0) == (df["ClaimAmount"] > 0)).all()
    assert df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"].notna().all()
    assert df.loc[df["ClaimNb"] == 0, "AvgClaimAmount"].isna().all()


def test_cap(df):
    assert df["ClaimAmountRaw"].max() >= 1_000_000
    assert (df["ClaimAmount"] <= 200_000 * df["ClaimNb"].clip(lower=1) + 1e-6).all()


def test_split_sizes_and_disjoint(df):
    s = data.split_data(df)
    n = len(df)
    assert abs(len(s["train"]) / n - 0.6) < 0.01
    idx = [set(s[k].index) for k in ["train", "calib", "test"]]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert sum(map(len, idx)) == n


def test_split_reproducible(df):
    a, b = data.split_data(df, seed=1), data.split_data(df, seed=1)
    assert a["test"].index.equals(b["test"].index)


@pytest.mark.parametrize("kind", ["region", "age", "density"])
def test_shift_split(df, kind):
    s = data.make_shift_split(df, kind=kind)
    assert set(s) == {"train", "calib", "test_id", "test_ood"}
    assert not set(s["train"].index) & set(s["test_ood"].index)
    if kind == "region":
        assert (s["test_ood"]["Region"].astype(str) == "R11").all()
        assert not (s["train"]["Region"].astype(str) == "R11").any()


def test_preprocessor(df):
    s = data.split_data(df)
    pre = data.get_preprocessor()
    X_train = pre.fit_transform(s["train"])
    X_test = pre.transform(s["test"])
    assert X_train.shape[1] == X_test.shape[1]
    assert np.isfinite(X_train).all()
    pre_drop = data.get_preprocessor(drop_first=True)
    assert pre_drop.fit_transform(s["train"]).shape[1] < X_train.shape[1]


def test_subsample(df):
    sub = data.subsample(df, 500)
    assert len(sub) == 500


def test_summary(df):
    s = data.summarize(df)
    assert 0 < s["part_contrats_sinistres_%"] < 100


def test_figures(df, tmp_path, monkeypatch):
    monkeypatch.setattr(eda.config, "FIGURES_DIR", tmp_path)
    eda.make_all_figures(df)
    assert len(list(tmp_path.glob("*.png"))) >= 10
