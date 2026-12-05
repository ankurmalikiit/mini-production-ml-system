"""Leak-free splitting and preprocessing guarantees."""
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import xy
from src.features import build_preprocessor, engineer_features


def test_splits_are_disjoint_and_cover_data(splits):
    tr, va, te = splits
    ids = [set(p[config.ID_COL]) for p in splits]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(tr) + len(va) + len(te) == 7043


def test_stratification_preserves_churn_rate(splits):
    rates = [p[config.TARGET_COL].mean() for p in splits]
    assert max(rates) - min(rates) < 0.01


def test_preprocessor_statistics_come_from_train_only(splits):
    tr, va, te = splits
    Xtr, _ = xy(tr)
    pre = build_preprocessor().fit(Xtr)
    med = pre.named_transformers_["num"].named_steps["impute"].statistics_
    np.testing.assert_allclose(med, Xtr[config.NUMERIC_FEATURES].median().to_numpy())
    # Refit on train+test would give different statistics => the shipped one used train only.
    shipped = __import__("joblib").load(config.ARTIFACT_DIR / "preprocessor.joblib")
    np.testing.assert_allclose(shipped.named_transformers_["num"].named_steps["impute"].statistics_, med)
    clip = shipped.named_transformers_["num"].named_steps["clip"]
    imputed_train = pre.named_transformers_["num"].named_steps["impute"].transform(Xtr[config.NUMERIC_FEATURES])
    np.testing.assert_allclose(clip.upper_, np.quantile(imputed_train, 0.999, axis=0))


def test_transform_does_not_refit(splits):
    tr, va, _ = splits
    Xtr, _ = xy(tr)
    Xva, _ = xy(va)
    pre = build_preprocessor().fit(Xtr)
    before = pre.named_transformers_["num"].named_steps["impute"].statistics_.copy()
    pre.transform(Xva)
    np.testing.assert_array_equal(before, pre.named_transformers_["num"].named_steps["impute"].statistics_)


def test_engineered_features_are_row_wise(splits):
    tr, _, _ = splits
    sample = tr.head(50)
    full = engineer_features(sample)
    single = pd.concat([engineer_features(sample.iloc[[i]]) for i in range(len(sample))])
    pd.testing.assert_frame_equal(full[config.ENGINEERED_NUMERIC].reset_index(drop=True),
                                  single[config.ENGINEERED_NUMERIC].reset_index(drop=True))


def test_new_customer_avg_charge_uses_monthly():
    df = pd.DataFrame([{"tenure": 0, "MonthlyCharges": 50.0, "TotalCharges": np.nan, "InternetService": "DSL"}])
    out = engineer_features(df)
    assert out.loc[0, "avg_charge_per_month"] == 50.0 and out.loc[0, "charge_gap"] == 0.0
