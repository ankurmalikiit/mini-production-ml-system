"""Drift-monitoring demonstration.

Run:  python -m src.monitoring.drift_demo
1. Scores the held-out test set against the training reference (expected: no drift).
2. Builds a synthetic "next quarter" batch from the same customers with a 15% price
   rise, a shift to month-to-month contracts / shorter tenure, and a brand-new
   payment method, then scores it (expected: ALERT + retrain recommendation).
Writes reports/drift_{test,shifted}.json and reports/figures/drift_psi.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.monitoring.drift import compare, make_shifted_sample  # noqa: E402
from src.serving.model_service import ModelService  # noqa: E402


def main():
    profile = json.loads((config.ARTIFACT_DIR / "reference_profile.json").read_text())
    svc = ModelService.load()
    test = pd.read_csv(config.PROCESSED_DIR / "test.csv").drop(columns=[config.TARGET_COL])
    shifted = make_shifted_sample(test)
    shifted.to_csv(config.REPORT_DIR / "drift_demo_shifted.csv", index=False)
    reports = {}
    for name, df in (("test", test), ("shifted", shifted)):
        scores = svc.predict_frame(df, with_warnings=False)["churn_probability"].to_numpy()
        reports[name] = compare(profile, df, scores)
        (config.REPORT_DIR / f"drift_{name}.json").write_text(json.dumps(reports[name], indent=2))
        print(name, reports[name]["summary"], "prediction:", reports[name]["prediction_drift"])

    from src.evaluate import _style
    _style()
    feats = [r["feature"] for r in reports["shifted"]["features"]]
    a = {r["feature"]: r["psi"] for r in reports["test"]["features"]}
    b = {r["feature"]: r["psi"] for r in reports["shifted"]["features"]}
    feats = sorted(feats, key=lambda f: b[f])[-12:] + []
    labels = feats + ["model score"]
    va = [max(a[f], 1e-3) for f in feats] + [reports["test"]["prediction_drift"]["psi"]]
    vb = [max(b[f], 1e-3) for f in feats] + [reports["shifted"]["prediction_drift"]["psi"]]
    y = np.arange(len(labels)); h = 0.38
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.barh(y + h / 2, va, h * 0.9, color="#257de0", label="Held-out test (no shift)")
    ax.barh(y - h / 2, vb, h * 0.9, color="#f47230", label="Simulated shifted batch")
    ax.axvline(config.PSI_WARN, color="#666666", ls=":", lw=1)
    ax.axvline(config.PSI_ALERT, color="#191919", ls="--", lw=1)
    ax.text(config.PSI_WARN, len(labels) - 0.4, "warn 0.10 ", fontsize=6.5, color="#666666", ha="right")
    ax.text(config.PSI_ALERT, len(labels) - 0.4, " alert 0.25", fontsize=6.5, color="#191919")
    ax.set_yticks(y, labels, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_xscale("log")
    ax.set(xlabel="Population Stability Index (PSI, log scale; floor 0.001)", title="Feature & prediction drift vs. training reference")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "drift_psi.png"); plt.close(fig)


if __name__ == "__main__":
    main()
