"""Held-out test evaluation: metrics, bootstrap CIs, PR/ROC curves, confusion matrix,
threshold-vs-cost curve and feature importance.

Run:  python -m src.evaluate      (after python -m src.train)
Outputs reports/metrics.json and reports/figures/*.png
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from src import config  # noqa: E402
from src.data_pipeline import load_splits, xy  # noqa: E402
from src.features import heuristic_churn_score  # noqa: E402
from src.metrics import bootstrap_ci, classification_report_dict, expected_cost  # noqa: E402

log = logging.getLogger("evaluate")

# Reference categorical palette (validated order) + neutral for the trivial baseline.
PALETTE = {
    "lgbm_weighted": "#257de0",
    "logreg_balanced": "#f47230",
    "heuristic_rules": "#00b894",
    "lgbm_unweighted": "#6a4ce2",
    "dummy_prior": "#9c9c9c",
}
LABELS = {
    "dummy_prior": "Dummy (prior)",
    "heuristic_rules": "Heuristic rules",
    "logreg_balanced": "LogReg (balanced)",
    "lgbm_unweighted": "LightGBM (unweighted)",
    "lgbm_weighted": "LightGBM (weighted) *",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 150,
    })


def score_all(X, Z, arts) -> dict:
    return {
        "dummy_prior": arts["dummy"].predict_proba(X)[:, 1],
        "heuristic_rules": heuristic_churn_score(X),
        "logreg_balanced": arts["logreg"].predict_proba(X)[:, 1],
        "lgbm_unweighted": arts["unweighted"].predict_proba(Z)[:, 1],
        "lgbm_weighted": arts["model"].predict_proba(Z)[:, 1],
    }


def run() -> dict:
    _style()
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((config.ARTIFACT_DIR / "model_metadata.json").read_text())
    arts = {k: joblib.load(config.ARTIFACT_DIR / f) for k, f in {
        "pre": "preprocessor.joblib", "model": "model.joblib", "logreg": "baseline_logreg.joblib",
        "dummy": "baseline_dummy.joblib", "unweighted": "ablation_lgbm_unweighted.joblib"}.items()}

    _, val_df, test_df = load_splits()
    Xte, yte = xy(test_df)
    Zte = arts["pre"].transform(Xte)
    scores = score_all(Xte, Zte, arts)

    results = {}
    for name, s in scores.items():
        thr = meta["thresholds_all_models"][name]["cost_optimal"]
        r = classification_report_dict(yte, s, thr)
        r["pr_auc_95ci"] = bootstrap_ci(yte, s, average_precision_score)
        r["roc_auc_95ci"] = bootstrap_ci(yte, s, roc_auc_score)
        # Same model at the naive 0.5 threshold, to show why tuning matters.
        r["at_threshold_0.5"] = {k: v for k, v in classification_report_dict(yte, s, 0.5).items()
                                 if k in ("precision", "recall", "f1_macro", "expected_cost_per_customer")}
        results[name] = r

    # ---------------- figures
    # 1) PR curves
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for name in ["lgbm_weighted", "logreg_balanced", "heuristic_rules", "lgbm_unweighted"]:
        p, r, _ = precision_recall_curve(yte, scores[name])
        ax.plot(r, p, lw=2 if name == "lgbm_weighted" else 1.4, color=PALETTE[name],
                label=f"{LABELS[name]}  AP={results[name]['pr_auc']:.3f}")
    ax.axhline(yte.mean(), color=PALETTE["dummy_prior"], lw=1.2, ls="--",
               label=f"Dummy prior  AP={results['dummy_prior']['pr_auc']:.3f}")
    ax.axhline(config.TARGET_PRECISION, color=TEXT2, lw=0.8, ls=":")
    ax.text(0.01, config.TARGET_PRECISION + 0.015, "precision = 0.60 target", color=TEXT2, fontsize=7)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "pr_curves.png"); plt.close(fig)

    # 2) ROC curves
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for name in ["lgbm_weighted", "logreg_balanced", "heuristic_rules"]:
        f, t, _ = roc_curve(yte, scores[name])
        ax.plot(f, t, lw=2 if name == "lgbm_weighted" else 1.4, color=PALETTE[name],
                label=f"{LABELS[name]}  AUC={results[name]['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=PALETTE["dummy_prior"], ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "roc_curves.png"); plt.close(fig)

    # 3) Confusion matrix at operating threshold
    cm = results["lgbm_weighted"]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(mat, cmap="Blues", vmin=0)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if v > mat.max() * 0.55 else TEXT)
    ax.set_xticks([0, 1], ["Pred: stay", "Pred: churn"]); ax.set_yticks([0, 1], ["True: stay", "True: churn"])
    ax.set_title(f"LightGBM @ t={results['lgbm_weighted']['threshold']:.3f}")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "confusion_matrix.png"); plt.close(fig)

    # 4) Cost vs threshold (validation — this is where the threshold was chosen)
    Xva, yva = xy(val_df)
    sva = arts["model"].predict_proba(arts["pre"].transform(Xva))[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    costs = [expected_cost(yva, (sva >= t).astype(int)) for t in grid]
    thr = meta["threshold"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(grid, costs, color=PALETTE["lgbm_weighted"], lw=2)
    ax.axvline(thr, color=PALETTE["logreg_balanced"], lw=1.2, ls="--")
    ax.axvline(0.5, color=TEXT2, lw=0.8, ls=":")
    ax.text(thr + 0.01, max(costs) * 0.95, f"chosen t={thr:.2f}", color=TEXT, fontsize=7)
    ax.text(0.51, max(costs) * 0.85, "naive t=0.50", color=TEXT2, fontsize=7)
    ax.set(xlabel="Decision threshold", ylabel="Expected cost / customer",
           title=f"Threshold vs. cost (val; C_FN={config.COST_FN:g}, C_FP={config.COST_FP:g})")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "threshold_cost.png"); plt.close(fig)

    # 5) Feature importance (gain), top 12, grouped back to raw feature names
    names = meta["feature_names_out"]
    gain = arts["model"].booster_.feature_importance(importance_type="gain")
    imp = pd.Series(gain, index=names)
    raw = imp.groupby(lambda n: n.split("__", 1)[1].rsplit("_", 1)[0] if n.startswith("cat__") else n.split("__", 1)[1]).sum()
    raw = (raw / raw.sum()).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.barh(raw.index, raw.values, color=PALETTE["lgbm_weighted"], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Share of total split gain", title="LightGBM feature importance (top 12)")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "feature_importance.png"); plt.close(fig)

    # Is the cost gap between the two best models real? Paired bootstrap on the test set.
    rng = np.random.default_rng(0)
    pa = (scores["lgbm_weighted"] >= meta["thresholds_all_models"]["lgbm_weighted"]["cost_optimal"]).astype(int)
    pb = (scores["logreg_balanced"] >= meta["thresholds_all_models"]["logreg_balanced"]["cost_optimal"]).astype(int)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(yte), len(yte))
        diffs.append(expected_cost(yte[i], pa[i]) - expected_cost(yte[i], pb[i]))
    paired = {"mean": float(np.mean(diffs)), "ci95": [float(x) for x in np.quantile(diffs, [0.025, 0.975])]}

    out = {"test_rows": int(len(yte)), "cost_diff_lgbm_minus_logreg": paired, "test_churn_rate": float(yte.mean()), "models": results,
           "feature_importance_top12": {k: round(float(v), 4) for k, v in raw.sort_values(ascending=False).items()}}
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    res = run()
    rows = []
    for k, r in res["models"].items():
        rows.append({"model": k, "PR-AUC": r["pr_auc"], "ROC-AUC": r["roc_auc"], "R@P60": r["recall_at_p60"],
                     "thr": r["threshold"], "P": r["precision"], "R": r["recall"], "F1m": r["f1_macro"],
                     "cost": r["expected_cost_per_customer"], "cost@0.5": r["at_threshold_0.5"]["expected_cost_per_customer"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
