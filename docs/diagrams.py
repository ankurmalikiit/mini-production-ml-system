"""Architecture and request-flow diagrams for the report (matplotlib, no extra deps).

Run: python docs/diagrams.py  -> reports/figures/architecture.png, request_flow.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "reports" / "figures"

INK, INK2 = "#191919", "#555555"
LANES = {  # light fills per subsystem, darker edge
    "offline": ("#e8f1fc", "#257de0"),
    "artifact": ("#fff3e0", "#d9822b"),
    "serving": ("#e6f7f2", "#00a37f"),
    "client": ("#f2f2f2", "#8a8a8a"),
    "monitor": ("#f0edfc", "#6a4ce2"),
}


def box(ax, x, y, w, h, title, body="", lane="offline", fs=7.2, to=0.022, bo=0.058):
    fill, edge = LANES[lane]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - to, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - bo, body, ha="center", va="top", fontsize=fs - 1.3, color=INK2, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, label="", color=INK2, ls="-", rad=0.0, lx=0, ly=0.012, fs=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", va="bottom",
                fontsize=fs, color=color, style="italic")


def lane(ax, x, y, w, h, label, key):
    fill, edge = LANES[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc="none", ec=edge, lw=0.8, ls=(0, (4, 3))))
    ax.text(x + 0.008, y + h - 0.008, label, ha="left", va="top", fontsize=6.8, color=edge, fontweight="bold")


def architecture():
    fig = plt.figure(figsize=(10, 5.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    MON = LANES["monitor"][1]

    lane(ax, 0.01, 0.70, 0.98, 0.285, "OFFLINE TRAINING PIPELINE  (src/data_pipeline.py, train.py, evaluate.py)", "offline")
    lane(ax, 0.01, 0.36, 0.98, 0.32, "SERVING  (src/serving/)", "serving")
    lane(ax, 0.01, 0.01, 0.98, 0.33, "MONITORING & FEEDBACK  (src/monitoring/, /metrics)", "monitor")

    # ---- offline row
    raw = box(ax, 0.025, 0.735, 0.13, 0.19, "Raw data", "IBM Telco CSV\n7,043 rows\n(auto-fetched)", "offline")
    clean = box(ax, 0.185, 0.735, 0.16, 0.19, "Clean + split", "type coercion\nstateless features\nstratified 70/15/15\nID-disjoint check", "offline")
    fit = box(ax, 0.375, 0.735, 0.19, 0.19, "Fit on TRAIN only", "imputers, clipper, one-hot\nbaselines + LightGBM\nscale_pos_weight = 2.77\n30-config random search", "offline")
    thr = box(ax, 0.595, 0.735, 0.15, 0.19, "Select on VAL", "best params by PR-AUC\ncost-optimal threshold\n(C_FN = 5, C_FP = 1)", "offline")
    ev = box(ax, 0.775, 0.735, 0.19, 0.19, "Evaluate on TEST", "PR-AUC + bootstrap CI\nRecall@P60, F1-macro\ncost, confusion matrix", "offline")
    for a, b in ((raw, clean), (clean, fit), (fit, thr), (thr, ev)):
        arrow(ax, (a[0] + a[2], a[1] + a[3] / 2), (b[0], b[1] + b[3] / 2))

    # ---- serving row
    crm = box(ax, 0.025, 0.525, 0.16, 0.12, "CRM / agent desktop", "real-time score at\ncustomer contact", "client")
    sched = box(ax, 0.025, 0.385, 0.16, 0.12, "Nightly scheduler", "cron / Airflow → scores\nCSV → retention list", "client")
    api = box(ax, 0.23, 0.525, 0.23, 0.12, "FastAPI service  (app.py)", "/predict · /predict/batch · /health\n/ready · /model/info · /metrics", "serving")
    cli = box(ax, 0.23, 0.385, 0.23, 0.12, "Batch CLI  (predict_batch.py)", "chunked · vectorised · IDs kept\natomic write · JSON run log", "serving")
    core = box(ax, 0.51, 0.42, 0.22, 0.2, "Inference core", "model_service.py + fast_path.py\nvalidate → engineer → transform\n(no fit) → LightGBM → threshold\nfallback: model → rules → prior", "serving")
    art = box(ax, 0.775, 0.42, 0.19, 0.2, "Artifact store", "preprocessor.joblib\nmodel.joblib\nmodel_metadata.json\nreference_profile.json", "artifact")
    arrow(ax, (crm[0] + crm[2], crm[1] + crm[3] / 2), (api[0], api[1] + api[3] / 2), "HTTPS")
    arrow(ax, (sched[0] + sched[2], sched[1] + sched[3] / 2), (cli[0], cli[1] + cli[3] / 2), "CSV")
    arrow(ax, (api[0] + api[2], api[1] + api[3] / 2), (core[0], core[1] + core[3] - 0.04))
    arrow(ax, (cli[0] + cli[2], cli[1] + cli[3] / 2), (core[0], core[1] + 0.04))
    arrow(ax, (art[0], art[1] + art[3] / 2), (core[0] + core[2], core[1] + core[3] / 2), "load once", ly=0.02)
    arrow(ax, (thr[0] + thr[2] / 2, thr[1]), (art[0] + 0.05, art[1] + art[3]), "serialize", lx=0.05, ly=-0.02)

    # ---- monitoring row
    prom = box(ax, 0.025, 0.045, 0.2, 0.2, "System metrics", "Prometheus scrape of /metrics:\np50/p95/p99, 4xx/5xx rate,\nfallback rate, input warnings\n→ alert rules", "monitor")
    drift = box(ax, 0.265, 0.045, 0.215, 0.2, "Drift job  (drift.py)", "daily on scored traffic:\nPSI per feature, KS on\nnumerics, score PSI vs\nreference_profile.json", "monitor")
    gate = box(ax, 0.52, 0.045, 0.21, 0.2, "Decision gate", "PSI ≥ 0.25 on ≥ 2 features\nor score-PSI ALERT\nor PR-AUC drop > 0.05\non matured labels", "monitor")
    retrain = box(ax, 0.775, 0.045, 0.19, 0.2, "Retrain + shadow", "re-run pipeline on fresh\nwindow → shadow vs prod\n→ promote new version", "monitor")
    arrow(ax, (api[0] + 0.03, cli[1]), (prom[0] + prom[2] - 0.05, prom[1] + prom[3]), "/metrics", color=MON, ls="--", lx=0.045, ly=0.0)
    arrow(ax, (cli[0] + cli[2] - 0.05, cli[1]), (drift[0] + drift[2] / 2 + 0.03, drift[1] + drift[3]), "scored traffic",
          color=MON, ls="--", lx=0.06)
    arrow(ax, (drift[0] + drift[2], drift[1] + drift[3] / 2), (gate[0], gate[1] + gate[3] / 2))
    arrow(ax, (gate[0] + gate[2], gate[1] + gate[3] / 2), (retrain[0], retrain[1] + retrain[3] / 2), "trigger")
    # feedback loop routed along the right margin
    ax.plot([0.965, 0.982, 0.982], [0.145, 0.145, 0.83], color=MON, lw=1.0, ls="--")
    arrow(ax, (0.982, 0.83), (0.966, 0.83), color=MON)
    ax.text(0.9915, 0.5, "new model version", rotation=90, fontsize=6, color=MON, style="italic", va="center")
    fig.savefig(FIG / "architecture.png", dpi=200)
    plt.close(fig)


def request_flow():
    fig = plt.figure(figsize=(10, 2.1))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("HTTP request", "JSON body,\nx-request-id", "client"),
        ("Pydantic schema", "types, ranges, required,\nextra=forbid", "serving"),
        ("Encode (fast path)", "impute (train median/mode)\nclip (train q0.1/q99.9)\none-hot (unseen → 0)", "serving"),
        ("LightGBM booster", "probability\nthreshold 0.42\nrisk band", "serving"),
        ("Response", "prob, label, warnings,\nscorer, version", "client"),
    ]
    w, gap, y, h = 0.165, 0.035, 0.36, 0.6
    xs = [0.012 + i * (w + gap) for i in range(len(steps))]
    for x, (t, b, ln) in zip(xs, steps):
        box(ax, x, y, w, h, t, b, ln, fs=7.4, to=0.07, bo=0.21)
    for i in range(len(xs) - 1):
        arrow(ax, (xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2))
    # failure branches
    ax.text(xs[1] + w / 2, 0.2, "malformed → 422 + error list", ha="center", fontsize=6.6, color="#c0392b")
    arrow(ax, (xs[1] + w / 2, y), (xs[1] + w / 2, 0.27), color="#c0392b")
    ax.text(xs[3] + w / 2, 0.2, "exception / not loaded → heuristic\nrules → prior; degraded=true", ha="center",
            fontsize=6.6, color="#d9822b", va="top")
    arrow(ax, (xs[3] + w / 2, y), (xs[3] + w / 2, 0.23), color="#d9822b")
    fig.savefig(FIG / "request_flow.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    request_flow()
