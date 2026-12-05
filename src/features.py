"""Feature engineering and preprocessing building blocks shared by training and serving.

Two kinds of transformations live here:

* ``engineer_features`` — purely row-wise and stateless. It never looks at any
  other row, so it can be applied before splitting without leaking information.
* ``build_preprocessor`` — *stateful* transformers (imputers, clipper, scaler,
  encoder). These are returned unfitted and must be fitted on the training
  partition only; validation/test/inference data are only ``transform``-ed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add stateless engineered columns. Works on a copy; tolerates missing values."""
    out = df.copy()
    tenure = pd.to_numeric(out.get("tenure"), errors="coerce")
    monthly = pd.to_numeric(out.get("MonthlyCharges"), errors="coerce")
    total = pd.to_numeric(out.get("TotalCharges"), errors="coerce")

    safe_tenure = tenure.where(tenure > 0)
    avg = total / safe_tenure
    # New customers (tenure 0) have no billing history: their average is today's charge.
    out["avg_charge_per_month"] = avg.fillna(monthly)
    # Positive gap => recent price increase relative to historical average.
    out["charge_gap"] = monthly - out["avg_charge_per_month"]

    services = pd.DataFrame(
        {c: (out[c].astype("string").eq("Yes").fillna(False) if c in out else pd.Series(False, index=out.index))
         for c in config.SERVICE_COLS}
    )
    internet = out["InternetService"].astype("string") if "InternetService" in out else pd.Series(pd.NA, index=out.index)
    out["num_services"] = services.astype(float).sum(axis=1) + internet.isin(["DSL", "Fiber optic"]).fillna(False).astype(float)
    return out


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to [q_low, q_high] quantiles learned on the training set.

    Protects the model from extreme numeric outliers at inference time
    (e.g. MonthlyCharges=1e9 caused by an upstream unit bug).
    """

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.q_low, axis=0)
        self.upper_ = np.nanquantile(arr, self.q_high, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Return an *unfitted* preprocessing ColumnTransformer.

    scale_numeric=True for linear models (Logistic Regression); tree models
    do not need scaling.
    """
    num_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
    ]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), config.NUMERIC_FEATURES),
            ("cat", cat_pipe, config.CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def heuristic_churn_score(df: pd.DataFrame) -> np.ndarray:
    """Interpretable rule-based churn score in [0, 1].

    Used as (a) the business-rule baseline and (b) the serving fallback when the
    ML model cannot score. Needs no fitted artifacts at all. Each rule encodes a
    well-known churn driver; missing fields simply contribute 0.
    """
    def col(name):
        return df[name].astype("string") if name in df else pd.Series(pd.NA, index=df.index, dtype="string")

    tenure = pd.to_numeric(df.get("tenure", pd.Series(np.nan, index=df.index)), errors="coerce")
    points = (
        col("Contract").eq("Month-to-month").fillna(False).astype(float) * 2.0
        + (tenure < 12).fillna(False).astype(float) * 1.5
        + col("InternetService").eq("Fiber optic").fillna(False).astype(float) * 1.0
        + col("PaymentMethod").eq("Electronic check").fillna(False).astype(float) * 1.0
        + col("TechSupport").eq("No").fillna(False).astype(float) * 0.5
    )
    return (points / 6.0).to_numpy(dtype=float)
