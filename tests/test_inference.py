"""Inference integrity: parity between code paths, determinism, robustness, fallback."""
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_pipeline import xy
from src.features import heuristic_churn_score
from src.serving.fast_path import heuristic_points
from src.serving.model_service import ModelService
from tests.conftest import records_from


def test_service_matches_offline_pipeline(svc, splits):
    _, _, te = splits
    X, _ = xy(te)
    offline = joblib.load(config.ARTIFACT_DIR / "model.joblib").predict_proba(
        joblib.load(config.ARTIFACT_DIR / "preprocessor.joblib").transform(X))[:, 1]
    online = svc.predict_frame(te.drop(columns=[config.TARGET_COL]))["churn_probability"].to_numpy()
    np.testing.assert_allclose(online, offline, atol=1e-6)


def test_fast_path_parity_with_dataframe_path(svc, splits):
    _, va, te = splits
    recs = records_from(pd.concat([va, te]))
    recs += [{"tenure": "x", "MonthlyCharges": -1, "Contract": "Three year"}, {}, {"tenure": 3000, "MonthlyCharges": 1e9, "Contract": " "}]
    fast = svc.predict_records(recs)
    frame = svc.predict_frame(pd.DataFrame(recs))
    np.testing.assert_allclose([r["churn_probability"] for r in fast], frame["churn_probability"], atol=1e-9)
    assert [";".join(r["warnings"]) for r in fast] == frame["warnings"].tolist()
    assert [r["churn_prediction"] for r in fast] == frame["churn_prediction"].tolist()


def test_heuristic_twins_agree(splits):
    _, _, te = splits
    recs = records_from(te)
    np.testing.assert_allclose([heuristic_points(r) for r in recs], heuristic_churn_score(pd.DataFrame(recs)))


def test_scores_are_probabilities_and_deterministic(svc, splits):
    _, _, te = splits
    df = te.drop(columns=[config.TARGET_COL])
    a = svc.predict_frame(df)["churn_probability"]
    b = ModelService.load().predict_frame(df)["churn_probability"]
    assert a.between(0, 1).all()
    pd.testing.assert_series_equal(a, b)


def test_unseen_category_and_missing_values_do_not_crash(svc):
    out = svc.predict_records([{"tenure": 3, "MonthlyCharges": 80, "Contract": "Three year", "PaymentMethod": None}])[0]
    assert 0 <= out["churn_probability"] <= 1
    assert "unseen_category:Contract" in out["warnings"] and "missing:PaymentMethod" in out["warnings"]


def test_extreme_outlier_is_clipped(svc, valid_record):
    hi = svc.predict_records([{**valid_record, "MonthlyCharges": 1e9}])[0]
    mx = svc.metadata["numeric_ranges"]["MonthlyCharges"]["max"]
    cap = svc.predict_records([{**valid_record, "MonthlyCharges": mx}])[0]
    assert hi["churn_probability"] == pytest.approx(cap["churn_probability"], abs=1e-6)
    assert "out_of_range:MonthlyCharges" in hi["warnings"]


def test_forced_fallback(svc, valid_record, monkeypatch):
    monkeypatch.setenv("FORCE_FALLBACK", "1")
    r = svc.predict_records([valid_record])[0]
    f = svc.predict_frame(pd.DataFrame([valid_record])).iloc[0]
    assert r["scorer"] == f["scorer"] == "fallback_heuristic"
    assert r["churn_probability"] == pytest.approx(f["churn_probability"])


def test_corrupted_artifacts_start_degraded(tmp_path, valid_record):
    for f in config.ARTIFACT_DIR.iterdir():
        shutil.copy(f, tmp_path / f.name)
    (tmp_path / "model.joblib").write_bytes(b"garbage")
    s = ModelService.load(tmp_path)
    assert not s.ready and s.load_error
    r = s.predict_records([valid_record])[0]
    assert r["scorer"] == "fallback_heuristic" and 0 <= r["churn_probability"] <= 1


def test_metadata_threshold_selected_on_validation():
    meta = json.loads((config.ARTIFACT_DIR / "model_metadata.json").read_text())
    assert 0 < meta["threshold"] < 1
    assert "validation" in meta["threshold_policy"]
