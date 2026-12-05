"""Model fitting, hyper-parameter tuning, threshold selection and artifact export.

Run:  python -m src.train
Produces in artifacts/:
    preprocessor.joblib        fitted ColumnTransformer (fit on TRAIN only)
    model.joblib               fitted LightGBM classifier
    baseline_logreg.joblib     fitted Logistic Regression pipeline (baseline)
    baseline_dummy.joblib      prior-probability DummyClassifier (baseline)
    model_metadata.json        version, threshold, input contract, metrics, lineage
    reference_profile.json     training distribution used for drift monitoring
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline

from src import config
from src.data_pipeline import load_splits, xy
from src.features import build_preprocessor, heuristic_churn_score
from src.metrics import classification_report_dict, cost_optimal_threshold, f1_optimal_threshold
from src.monitoring.drift import build_reference_profile

log = logging.getLogger("train")

SEARCH_SPACE = {
    "num_leaves": [7, 15, 31],
    "learning_rate": [0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400, 800],
    "min_child_samples": [20, 50, 100],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}
N_SEARCH_ITER = 30


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def tune_lightgbm(Xtr, ytr, Xva, yva, pos_weight: float):
    """Random search scored on validation PR-AUC (training data never sees val labels)."""
    results = []
    best = (None, -1.0)
    for i, params in enumerate(ParameterSampler(SEARCH_SPACE, N_SEARCH_ITER, random_state=config.RANDOM_STATE)):
        m = LGBMClassifier(
            **params, subsample_freq=1, scale_pos_weight=pos_weight,
            random_state=config.RANDOM_STATE, n_jobs=2, verbose=-1,
        )
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        results.append({**params, "val_pr_auc": round(float(ap), 4)})
        if ap > best[1]:
            best = (params, ap)
    return best[0], pd.DataFrame(results).sort_values("val_pr_auc", ascending=False)


def run() -> dict:
    t0 = time.perf_counter()
    train_df, val_df, test_df = load_splits()
    Xtr, ytr = xy(train_df)
    Xva, yva = xy(val_df)

    # ---- imbalance: weighted loss, weight = negatives / positives on TRAIN
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    log.info("Train rows=%d churn_rate=%.3f scale_pos_weight=%.3f", len(ytr), ytr.mean(), pos_weight)

    # ---- leak-free preprocessing: fit on train ONLY, transform val
    pre = build_preprocessor(scale_numeric=False).fit(Xtr)
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    feature_names = [str(f) for f in pre.get_feature_names_out()]

    # ---- baselines
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    logreg = Pipeline([
        ("pre", build_preprocessor(scale_numeric=True)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)),
    ]).fit(Xtr, ytr)

    # ---- main model: tuned, class-weighted LightGBM
    best_params, tuning = tune_lightgbm(Ztr, ytr, Zva, yva, pos_weight)
    log.info("Best params: %s", best_params)
    model = LGBMClassifier(
        **best_params, subsample_freq=1, scale_pos_weight=pos_weight,
        random_state=config.RANDOM_STATE, n_jobs=2, verbose=-1,
    ).fit(Ztr, ytr)
    # Ablation: identical model without the weighted loss term.
    unweighted = clone(model).set_params(scale_pos_weight=1.0).fit(Ztr, ytr)

    # ---- threshold selection on VALIDATION (never on test)
    val_scores = {
        "dummy_prior": dummy.predict_proba(Xva)[:, 1],
        "heuristic_rules": heuristic_churn_score(Xva),
        "logreg_balanced": logreg.predict_proba(Xva)[:, 1],
        "lgbm_unweighted": unweighted.predict_proba(Zva)[:, 1],
        "lgbm_weighted": model.predict_proba(Zva)[:, 1],
    }
    thresholds, val_metrics = {}, {}
    for name, s in val_scores.items():
        t_cost, _ = cost_optimal_threshold(yva, s)
        t_f1, _ = f1_optimal_threshold(yva, s)
        thresholds[name] = {"cost_optimal": t_cost, "f1_optimal": t_f1}
        val_metrics[name] = classification_report_dict(yva, s, t_cost)
    threshold = thresholds["lgbm_weighted"]["cost_optimal"]
    log.info("Operating threshold (cost-optimal on val) = %.4f", threshold)

    # ---- serialize
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.set_params(n_jobs=1)  # single-row online scoring is fastest single-threaded
    joblib.dump(pre, config.ARTIFACT_DIR / "preprocessor.joblib", compress=3)
    joblib.dump(model, config.ARTIFACT_DIR / "model.joblib", compress=3)
    joblib.dump(logreg, config.ARTIFACT_DIR / "baseline_logreg.joblib", compress=3)
    joblib.dump(dummy, config.ARTIFACT_DIR / "baseline_dummy.joblib", compress=3)
    joblib.dump(unweighted, config.ARTIFACT_DIR / "ablation_lgbm_unweighted.joblib", compress=3)

    profile = build_reference_profile(train_df, val_scores["lgbm_weighted"])
    profile["score"]["positive_rate_at_threshold"] = float((val_scores["lgbm_weighted"] >= threshold).mean())
    (config.ARTIFACT_DIR / "reference_profile.json").write_text(json.dumps(profile))

    category_vocab = {c: sorted(Xtr[c].dropna().astype(str).unique().tolist()) for c in config.CATEGORICAL}
    numeric_ranges = {
        c: {"min": float(Xtr[c].min()), "max": float(Xtr[c].max()),
            "p001": float(Xtr[c].quantile(0.001)), "p999": float(Xtr[c].quantile(0.999)),
            "median": float(Xtr[c].median())}
        for c in config.RAW_NUMERIC + config.BINARY_NUMERIC
    }
    metadata = {
        "model_name": config.MODEL_NAME,
        "model_version": config.MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM (class-weighted binary log-loss)",
        "best_params": best_params,
        "scale_pos_weight": pos_weight,
        "threshold": threshold,
        "threshold_policy": f"minimise expected cost on validation; C_FN={config.COST_FN}, C_FP={config.COST_FP}",
        "thresholds_all_models": thresholds,
        "input_columns": config.MODEL_INPUT_COLUMNS,
        "feature_names_out": feature_names,
        "category_vocab": category_vocab,
        "numeric_ranges": numeric_ranges,
        "train_prior_churn_rate": float(ytr.mean()),
        "validation_metrics": val_metrics,
        "lineage": {
            "data_source": config.DATA_URL,
            "train_csv_sha256_16": _sha256(config.PROCESSED_DIR / "train.csv"),
            "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(test_df)),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        },
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    (config.ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(config.REPORT_DIR / "tuning_results.csv", index=False)
    log.info("Artifacts written to %s in %.1fs", config.ARTIFACT_DIR, metadata["training_seconds"])
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    md = run()
    print(json.dumps({k: md["validation_metrics"][k]["pr_auc"] for k in md["validation_metrics"]}, indent=2))
