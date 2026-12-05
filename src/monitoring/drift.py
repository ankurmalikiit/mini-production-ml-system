"""Feature & prediction drift monitoring (PSI + Kolmogorov-Smirnov).

The reference profile is built once at training time from the *training*
partition (features) and the *validation* partition (scores) and shipped next
to the model as ``artifacts/reference_profile.json``. In production a scheduled
job compares each day's scored traffic against it.

Run:
    python -m src.monitoring.drift --current data/processed/test.csv
    python -m src.monitoring.drift --current reports/drift_demo_shifted.csv --out reports/drift_shifted.json
Exit code 2 when any ALERT fires (so a cron/Airflow task can branch to retraining).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config
from src.features import engineer_features

log = logging.getLogger("drift")
EPS = 1e-4
N_BINS = 10
KS_SAMPLE_CAP = 2000  # reference sample stored for KS tests


# --------------------------------------------------------------------------- core metrics
def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two proportion vectors."""
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _bin_props(values: np.ndarray, edges: list[float]) -> np.ndarray:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return np.full(len(edges) - 1, 1.0 / (len(edges) - 1))
    idx = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, len(edges) - 2)
    return np.bincount(idx, minlength=len(edges) - 1) / len(v)


def _numeric_profile(values: np.ndarray, rng) -> dict:
    v = values[~np.isnan(values)]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    sample = rng.choice(v, size=min(KS_SAMPLE_CAP, len(v)), replace=False)
    return {
        "type": "numeric",
        "edges": [float(x) for x in edges],
        "props": _bin_props(values, list(edges)).tolist(),
        "missing_rate": float(np.isnan(values).mean()),
        "mean": float(v.mean()),
        "sample": [round(float(x), 4) for x in sample],
    }


def _categorical_profile(values: pd.Series) -> dict:
    freq = values.astype("string").fillna("__MISSING__").value_counts(normalize=True)
    return {"type": "categorical", "freq": {str(k): float(p) for k, p in freq.items()}}


def build_reference_profile(train_df: pd.DataFrame, ref_scores: np.ndarray) -> dict:
    rng = np.random.default_rng(config.RANDOM_STATE)
    X = engineer_features(train_df)
    prof = {"features": {}, "n_reference_rows": int(len(X))}
    for c in config.NUMERIC_FEATURES:
        prof["features"][c] = _numeric_profile(pd.to_numeric(X[c], errors="coerce").to_numpy(float), rng)
    for c in config.CATEGORICAL:
        prof["features"][c] = _categorical_profile(X[c])
    prof["score"] = _numeric_profile(np.asarray(ref_scores, float), rng)
    prof["score"]["positive_rate_at_threshold"] = None  # filled by train.py
    return prof


def _status(psi_value: float, ks_p: float | None = None) -> str:
    if psi_value >= config.PSI_ALERT or (ks_p is not None and ks_p < config.KS_PVALUE_ALERT and psi_value >= config.PSI_WARN):
        return "ALERT"
    if psi_value >= config.PSI_WARN:
        return "WARN"
    return "OK"


def compare(profile: dict, current_df: pd.DataFrame, current_scores: np.ndarray | None = None) -> dict:
    """Compare a batch of current traffic to the reference profile."""
    X = engineer_features(current_df)
    rows = []
    for name, ref in profile["features"].items():
        if name not in X:
            rows.append({"feature": name, "type": ref["type"], "psi": None, "status": "MISSING_COLUMN"})
            continue
        if ref["type"] == "numeric":
            vals = pd.to_numeric(X[name], errors="coerce").to_numpy(float)
            cur = _bin_props(vals, ref["edges"])
            p = psi(ref["props"], cur)
            clean = vals[~np.isnan(vals)]
            ks = ks_2samp(np.asarray(ref["sample"]), clean) if len(clean) > 1 else None
            rows.append({
                "feature": name, "type": "numeric", "psi": round(p, 4),
                "ks_stat": round(float(ks.statistic), 4) if ks else None,
                "ks_pvalue": float(ks.pvalue) if ks else None,
                "missing_rate": round(float(np.isnan(vals).mean()), 4),
                "ref_mean": round(ref["mean"], 3), "cur_mean": round(float(np.nanmean(vals)), 3) if len(clean) else None,
                "status": _status(p, ks.pvalue if ks else None),
            })
        else:
            cur_freq = X[name].astype("string").fillna("__MISSING__").value_counts(normalize=True)
            cats = sorted(set(ref["freq"]) | set(cur_freq.index))
            e = [ref["freq"].get(c, 0.0) for c in cats]
            a = [float(cur_freq.get(c, 0.0)) for c in cats]
            p = psi(e, a)
            unseen = [c for c in cur_freq.index if c not in ref["freq"]]
            rows.append({
                "feature": name, "type": "categorical", "psi": round(p, 4),
                "unseen_categories": unseen, "status": _status(p),
            })
    report = {"n_current_rows": int(len(X)), "features": rows}
    if current_scores is not None:
        s = np.asarray(current_scores, float)
        p = psi(profile["score"]["props"], _bin_props(s, profile["score"]["edges"]))
        ks = ks_2samp(np.asarray(profile["score"]["sample"]), s)
        report["prediction_drift"] = {
            "psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4), "ks_pvalue": float(ks.pvalue),
            "ref_mean_score": round(profile["score"]["mean"], 4), "cur_mean_score": round(float(s.mean()), 4),
            "status": _status(p, ks.pvalue),
        }
    statuses = [r["status"] for r in rows] + ([report["prediction_drift"]["status"]] if current_scores is not None else [])
    n_alert = sum(s == "ALERT" for s in statuses)
    n_warn = sum(s == "WARN" for s in statuses)
    report["summary"] = {
        "n_alert": n_alert, "n_warn": n_warn,
        "overall": "ALERT" if n_alert else ("WARN" if n_warn else "OK"),
        "retrain_recommended": bool(n_alert >= 2 or (current_scores is not None and report["prediction_drift"]["status"] == "ALERT")),
    }
    return report


def make_shifted_sample(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Synthetic 'future' traffic for the drift demo: a 15% price rise, a shift
    towards month-to-month contracts and newer customers, and a new payment method."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["tenure"] = out["tenure"].astype(float)
    out["MonthlyCharges"] = out["MonthlyCharges"] * 1.15
    flip = rng.random(len(out)) < 0.35
    out.loc[flip, "Contract"] = "Month-to-month"
    new_tenure = (out.loc[flip, "tenure"] * 0.4).round()
    # billing history shrinks with tenure; the price rise only affects the current bill
    ratio = (new_tenure / out.loc[flip, "tenure"].where(out.loc[flip, "tenure"] > 0)).fillna(1.0)
    out.loc[flip, "TotalCharges"] = out.loc[flip, "TotalCharges"] * ratio
    out.loc[flip, "tenure"] = new_tenure
    newpay = rng.random(len(out)) < 0.10
    out.loc[newpay, "PaymentMethod"] = "UPI autopay"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Feature/prediction drift report vs. training reference")
    ap.add_argument("--current", required=True, help="CSV of current traffic (raw input columns)")
    ap.add_argument("--profile", default=str(config.ARTIFACT_DIR / "reference_profile.json"))
    ap.add_argument("--out", default=str(config.REPORT_DIR / "drift_report.json"))
    ap.add_argument("--no-score", action="store_true", help="skip prediction-drift (do not load model)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    profile = json.loads(Path(args.profile).read_text())
    cur = pd.read_csv(args.current)
    scores = None
    if not args.no_score:
        from src.serving.model_service import ModelService
        scores = ModelService.load().predict_frame(cur)["churn_probability"].to_numpy()
    report = compare(profile, cur, scores)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    s = report["summary"]
    log.info("Drift overall=%s alerts=%d warns=%d retrain_recommended=%s -> %s",
             s["overall"], s["n_alert"], s["n_warn"], s["retrain_recommended"], args.out)
    return 2 if s["overall"] == "ALERT" else 0


if __name__ == "__main__":
    sys.exit(main())
