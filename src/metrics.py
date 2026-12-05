"""Metric helpers shared by training (model/threshold selection) and evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


def expected_cost(y_true, y_pred, c_fn=config.COST_FN, c_fp=config.COST_FP) -> float:
    """Average business cost per customer for hard predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((c_fn * fn + c_fp * fp) / len(y_true))


def recall_at_precision(y_true, scores, min_precision=config.TARGET_PRECISION) -> float:
    """Highest recall achievable while keeping precision >= min_precision."""
    prec, rec, _ = precision_recall_curve(y_true, scores)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def cost_optimal_threshold(y_true, scores, c_fn=config.COST_FN, c_fp=config.COST_FP):
    """Scan candidate thresholds and return the one minimising expected cost."""
    grid = np.unique(np.round(np.quantile(scores, np.linspace(0, 1, 401)), 6))
    costs = [expected_cost(y_true, (scores >= t).astype(int), c_fn, c_fp) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def f1_optimal_threshold(y_true, scores):
    grid = np.unique(np.round(np.quantile(scores, np.linspace(0, 1, 401)), 6))
    f1s = [f1_score(y_true, (scores >= t).astype(int), average="macro") for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])


def classification_report_dict(y_true, scores, threshold: float) -> dict:
    """All metrics used in this project for one model at one operating threshold."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(scores)) > 1 else 0.5,
        f"recall_at_p{int(config.TARGET_PRECISION * 100)}": recall_at_precision(y_true, scores),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_churn": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "expected_cost_per_customer": expected_cost(y_true, y_pred),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if scores.min() >= 0 and scores.max() <= 1:
        out["brier"] = float(brier_score_loss(y_true, scores))
    return out


def bootstrap_ci(y_true, scores, metric=average_precision_score, n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap confidence interval for a ranking metric."""
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        vals.append(metric(y_true[idx], scores[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
