"""Compiled single-record encoder for low-latency online scoring.

Profiling showed that for one record ~95% of /predict time was pandas overhead
(DataFrame construction, ColumnTransformer dispatch), while LightGBM itself took
~0.6 ms. This module reads the *fitted* parameters out of the serialized
preprocessor (imputer medians/modes, clip bounds, one-hot vocabularies) and
re-applies exactly the same transformation in plain Python/NumPy.

It is still "transform-only": every number comes from the training-time fit.
Parity with the sklearn path is enforced by tests/test_inference.py.
"""
from __future__ import annotations

import math

import numpy as np

from src import config

_INTERNET_ON = {"DSL", "Fiber optic"}


def _num(v):
    """Coerce to float; None / unparsable / negative -> NaN (same as the frame path)."""
    if v is None or isinstance(v, bool):
        return math.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return math.nan if (math.isnan(f) or f < 0) else f


def _cat(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    return s if s else None


def is_missing(v) -> bool:
    """Absent, null, NaN or blank string."""
    return _cat(v) is None


class FastRowEncoder:
    def __init__(self, preprocessor, metadata: dict):
        num_pipe = preprocessor.named_transformers_["num"]
        cat_pipe = preprocessor.named_transformers_["cat"]
        cols = {name: list(c) for name, _, c in preprocessor.transformers_ if name in ("num", "cat")}
        if cols["num"] != config.NUMERIC_FEATURES or cols["cat"] != config.CATEGORICAL:
            raise ValueError("preprocessor column layout does not match config")
        self.num_median = num_pipe.named_steps["impute"].statistics_.astype(float)
        clip = num_pipe.named_steps["clip"]
        self.lo, self.hi = clip.lower_.astype(float), clip.upper_.astype(float)
        scaler = num_pipe.named_steps.get("scale")
        self.mean = scaler.mean_ if scaler is not None else None
        self.scale = scaler.scale_ if scaler is not None else None
        self.cat_mode = list(cat_pipe.named_steps["impute"].statistics_)
        cats = cat_pipe.named_steps["onehot"].categories_
        self.cat_index, self.offsets = [], []
        off = len(config.NUMERIC_FEATURES)
        for c in cats:
            self.cat_index.append({str(v): i for i, v in enumerate(c)})
            self.offsets.append(off)
            off += len(c)
        self.n_features = off
        self.vocab = {k: set(v) for k, v in metadata.get("category_vocab", {}).items()}
        self.ranges = metadata.get("numeric_ranges", {})

    def encode(self, rec: dict) -> tuple[np.ndarray, list[str]]:
        """Return (1 x n_features matrix, warnings list) for one raw record."""
        warns: list[str] = []
        for c in config.MODEL_INPUT_COLUMNS:
            if is_missing(rec.get(c)):
                warns.append(f"missing:{c}")

        tenure, monthly, total = _num(rec.get("tenure")), _num(rec.get("MonthlyCharges")), _num(rec.get("TotalCharges"))
        senior = _num(rec.get("SeniorCitizen"))
        cats = [_cat(rec.get(c)) for c in config.CATEGORICAL]

        avg = total / tenure if (tenure > 0 and not math.isnan(total)) else monthly
        gap = monthly - avg
        svc = sum(1 for c in config.SERVICE_COLS if _cat(rec.get(c)) == "Yes")
        svc += 1 if _cat(rec.get("InternetService")) in _INTERNET_ON else 0

        nums = np.array([tenure, monthly, total, senior, avg, float(svc), gap], dtype=float)
        nan = np.isnan(nums)
        nums[nan] = self.num_median[nan]
        np.clip(nums, self.lo, self.hi, out=nums)
        if self.mean is not None:
            nums = (nums - self.mean) / self.scale

        row = np.zeros((1, self.n_features), dtype=float)
        row[0, : len(nums)] = nums
        for j, v in enumerate(cats):
            name = config.CATEGORICAL[j]
            if v is None:
                v = self.cat_mode[j]
            elif name in self.vocab and v not in self.vocab[name]:
                warns.append(f"unseen_category:{name}")
            idx = self.cat_index[j].get(v)
            if idx is not None:  # unseen => all-zero block (OneHotEncoder handle_unknown="ignore")
                row[0, self.offsets[j] + idx] = 1.0

        raw_vals = {"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total, "SeniorCitizen": senior}
        for c, r in self.ranges.items():
            v = raw_vals.get(c, math.nan)
            if not math.isnan(v) and (v > r["max"] or v < r["min"]):
                warns.append(f"out_of_range:{c}")
            if not is_missing(rec.get(c)) and math.isnan(v):
                warns.append(f"invalid_value:{c}")
        return row, warns


def heuristic_points(rec: dict) -> float:
    """Pure-Python twin of features.heuristic_churn_score (parity-tested)."""
    tenure = _num(rec.get("tenure"))
    pts = 2.0 * (_cat(rec.get("Contract")) == "Month-to-month")
    pts += 1.5 * (not math.isnan(tenure) and tenure < 12)
    pts += 1.0 * (_cat(rec.get("InternetService")) == "Fiber optic")
    pts += 1.0 * (_cat(rec.get("PaymentMethod")) == "Electronic check")
    pts += 0.5 * (_cat(rec.get("TechSupport")) == "No")
    return pts / 6.0
