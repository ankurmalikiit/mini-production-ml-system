"""Batch CLI behaviour and drift-monitor sanity checks."""
import json

import numpy as np
import pandas as pd

from src import config
from src.monitoring.drift import compare, make_shifted_sample, psi
from src.serving import predict_batch


def test_batch_cli_preserves_ids_and_rows(tmp_path, splits):
    _, _, te = splits
    inp = tmp_path / "in.csv"
    te.drop(columns=[config.TARGET_COL]).to_csv(inp, index=False)
    s = predict_batch.run(str(inp), str(tmp_path / "out.csv"), chunksize=300)
    out = pd.read_csv(tmp_path / "out.csv")
    assert s["rows"] == len(te) == len(out) and s["chunks"] == 4
    assert out[config.ID_COL].tolist() == te[config.ID_COL].tolist()
    assert out["churn_probability"].between(0, 1).all()


def test_batch_cli_rejects_missing_required_column(tmp_path, splits):
    _, _, te = splits
    te.drop(columns=["Contract"]).to_csv(tmp_path / "bad.csv", index=False)
    assert predict_batch.main(["--input", str(tmp_path / "bad.csv"), "--output", str(tmp_path / "o.csv")]) == 1
    assert not (tmp_path / "o.csv").exists()


def test_psi_properties():
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == 0
    assert psi(p, np.array([0.5, 0.3, 0.2])) > 0.25


def test_no_drift_on_test_and_alert_on_shift(svc, splits):
    _, _, te = splits
    prof = json.loads((config.ARTIFACT_DIR / "reference_profile.json").read_text())
    df = te.drop(columns=[config.TARGET_COL])
    ok = compare(prof, df, svc.predict_frame(df)["churn_probability"].to_numpy())
    assert ok["summary"]["overall"] == "OK"
    sh = make_shifted_sample(df)
    bad = compare(prof, sh, svc.predict_frame(sh)["churn_probability"].to_numpy())
    assert bad["summary"]["overall"] == "ALERT" and bad["summary"]["retrain_recommended"]
    pay = next(r for r in bad["features"] if r["feature"] == "PaymentMethod")
    assert "UPI autopay" in pay["unseen_categories"]
