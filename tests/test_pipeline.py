"""Smoke + leakage tests on synthetic data. Run with: pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from water_potability.config import FEATURES, TARGET  # noqa: E402
from water_potability.data import clean, load_and_normalize  # noqa: E402
from water_potability.preprocessing import split_and_impute  # noqa: E402


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame({c: rng.normal(10, 2, n) for c in FEATURES})
    d["ph"] = rng.normal(7, 1.5, n)
    d[TARGET] = (rng.random(n) < 0.4).astype(int)
    d.loc[rng.choice(n, 60, replace=False), "ph"] = np.nan
    d.loc[0, "ph"] = -3          # impossible pH
    d.loc[1, "Hardness"] = -10   # impossible negative
    d.loc[2, TARGET] = 7         # invalid target
    return d


def test_clean_removes_impossible_values(raw_df):
    out = clean(raw_df)
    assert out["ph"].dropna().between(0, 14).all()
    assert (out["Hardness"].dropna() >= 0).all()
    assert set(out[TARGET].unique()) <= {0, 1}
    assert out[TARGET].dtype == int


def test_split_is_stratified_and_nan_free(raw_df):
    X_tr, X_te, y_tr, y_te = split_and_impute(clean(raw_df))
    assert X_tr.isna().sum().sum() == 0 and X_te.isna().sum().sum() == 0
    assert abs(y_tr.mean() - y_te.mean()) < 0.02
    assert any(c.endswith("_isna") for c in X_tr.columns)
    assert set(X_tr.index).isdisjoint(X_te.index)


def test_imputer_uses_train_statistics_only(raw_df):
    df = clean(raw_df)
    X_tr, X_te, _, _ = split_and_impute(df)
    # a test-set row with missing ph must be filled with the TRAIN median
    train_ph_median = df.loc[X_tr.index, "ph"].median()
    missing_test = df.loc[X_te.index, "ph"].isna()
    assert np.allclose(X_te.loc[missing_test[missing_test].index, "ph"], train_ph_median)


def test_csv_loading(tmp_path, raw_df):
    f = tmp_path / "w.csv"
    raw_df.rename(columns={"ph": "pH"}).to_csv(f, index=False)
    assert set(FEATURES + [TARGET]) <= set(load_and_normalize(f).columns)


def test_header_normalization(tmp_path, raw_df):
    renamed = raw_df.rename(columns={"Organic_carbon": "Organic Carbon", "ph": "PH"})
    f = tmp_path / "w.xlsx"
    renamed.to_excel(f, index=False)
    assert set(FEATURES + [TARGET]) <= set(load_and_normalize(f).columns)
