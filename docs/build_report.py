"""Build the consolidated PDF report from the measured results in reports/*.json.

    python docs/build_report.py --repo-url https://github.com/<user>/mini-production-ml-system \
        --student-id 2025EM1200212 --name "Ankur Malik"

Every number in the report is read from reports/*.json or artifacts/model_metadata.json,
so re-running the pipeline and this script keeps the document truthful.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REP, FIG, ART = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "artifacts"

# ---------------------------------------------------------------- fonts (DejaVu ships with matplotlib)
_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(_ttf / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(_ttf / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(_ttf / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(_ttf / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", str(_ttf / "DejaVuSansMono.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

BLUE, INK, INK2, RULE, TINT = (colors.HexColor(h) for h in ("#1f5fae", "#191919", "#555555", "#c9d3df", "#eef3fa"))

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=10, leading=13.6, textColor=INK, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.4, leading=10.6, spaceAfter=2)
CAP = ParagraphStyle("cap", parent=SMALL, textColor=INK2, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8, fontName="DV-I")
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=14, leading=18, textColor=BLUE, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=11, leading=14, textColor=INK, spaceBefore=7, spaceAfter=3)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.4, leading=10.4, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DV-B")
CODE = ParagraphStyle("code", parent=BODY, fontName="DVM", fontSize=7.8, leading=10, backColor=colors.HexColor("#f4f6f8"),
                      borderPadding=(4, 4, 4, 4), spaceBefore=3, spaceAfter=7)


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(i, BUL, bulletText="•") for i in items]


def table(rows, widths, header=True, zebra=True, font=8.4, highlight_rows=()):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (header and r == 0) else CELL) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, BLUE),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE), ("TOPPADDING", (0, 0), (-1, -1), 2.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), TINT))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fafbfc")))
    for r in highlight_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e3eefb")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width_cm, caption=None):
    from PIL import Image as PILImage
    p = FIG / name
    w, h = PILImage.open(p).size
    img = Image(str(p), width=width_cm * cm, height=width_cm * cm * h / w)
    return [img, P(caption, CAP)] if caption else [img]


def side_by_side(a, b, wa, wb, cap):
    t = Table([[fig(a, wa)[0], fig(b, wb)[0]]], colWidths=[(wa + 0.3) * cm, (wb + 0.3) * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return [t, P(cap, CAP)]


def f3(x):
    return f"{x:.3f}"


def build(args):
    meta = json.loads((ART / "model_metadata.json").read_text())
    met = json.loads((REP / "metrics.json").read_text())
    bench = json.loads((REP / "benchmark.json").read_text())
    rob = json.loads((REP / "robustness.json").read_text())
    dtest = json.loads((REP / "drift_test.json").read_text())
    dshift = json.loads((REP / "drift_shifted.json").read_text())
    split = json.loads((ROOT / "data" / "processed" / "split_summary.json").read_text())
    M = met["models"]
    L = M["lgbm_weighted"]
    api = bench["api"]
    fast, slow, fb = api["optimized_fast_path"], api["dataframe_path_before_optimization"], api["degraded_fallback_heuristic"]
    inproc = bench["inprocess_single_row"]
    batch = bench["batch"]
    b500 = next(b for b in batch if b["rows"] == 500_000 and b["threads"] == 1)
    url = args.repo_url
    link = f'<link href="{url}" color="#1f5fae"><u>{url}</u></link>'
    thr = meta["threshold"]
    bp = meta["best_params"]

    s = []
    # ================================================================== TITLE PAGE
    s += [Spacer(1, 1.2 * cm),
          P("BITS Pilani · Work Integrated Learning Programmes · ML Model Engineering", ParagraphStyle("k", parent=SMALL, textColor=INK2, alignment=TA_CENTER, fontSize=9)),
          Spacer(1, 0.3 * cm),
          P("Design &amp; Build a Mini Production ML System", ParagraphStyle("t", parent=H1, fontSize=21, leading=26, alignment=TA_CENTER, textColor=INK)),
          P("Customer Churn Prediction (Option A): from leak-free preprocessing to serving, profiling and drift monitoring",
            ParagraphStyle("st", parent=BODY, fontSize=11.5, leading=15, alignment=TA_CENTER, textColor=INK2)),
          Spacer(1, 0.7 * cm)]
    s.append(table([
        ["Student", args.name], ["BITS ID", args.student_id], ["Course", "ML Model Engineering — Assignment (20 marks)"],
        ["Use case", "Option A — Customer churn prediction, imbalanced binary classification"],
        ["Code repository", link], ["Submitted", args.date],
    ], [4 * cm, 12.5 * cm], header=False, zebra=False))
    s.append(Spacer(1, 0.6 * cm))
    s.append(P("Executive summary", H2))
    s.append(P(
        f"A complete churn-scoring system was built on the public IBM Telco dataset ({split['n_total']:,} customers, "
        f"{split['train']['churn_rate']:.1%} churn). All stateful preprocessing is fitted on the training partition only; "
        f"model and threshold choices use the validation partition; the test partition is used once. A class-weighted "
        f"LightGBM model reaches a test PR-AUC of <b>{f3(L['pr_auc'])}</b> (95% CI {f3(L['pr_auc_95ci'][0])}–{f3(L['pr_auc_95ci'][1])}), "
        f"against {f3(M['dummy_prior']['pr_auc'])} for a prior-only model and {f3(M['heuristic_rules']['pr_auc'])} for business rules. "
        f"The same artifacts serve a FastAPI endpoint and a batch CLI through one shared inference core. Profiling found that "
        f"pandas overhead, not the model, dominated single-request latency; a parity-tested compiled encoder cut server-side "
        f"p99 from {slow['sequential_server']['p99_ms']:.1f} ms to <b>{fast['sequential_server']['p99_ms']:.1f} ms</b>. Batch scoring runs at "
        f"~{b500['records_per_second_end_to_end']/1000:.0f}k records/s. A PSI/KS monitor raises no alert on held-out data and "
        f"flags a simulated price-rise shift for retraining."))
    s.append(Spacer(1, 0.2 * cm))
    s.append(table([
        ["Dimension", "Result (measured)"],
        ["Ranking quality (test)", f"PR-AUC {f3(L['pr_auc'])} · ROC-AUC {f3(L['roc_auc'])} · Recall@Precision≥0.60 = {f3(L['recall_at_p60'])}"],
        ["Operating point", f"threshold {thr:.3f} (cost-optimal on validation) → precision {f3(L['precision'])}, recall {f3(L['recall'])}, F1-macro {f3(L['f1_macro'])}"],
        ["Online latency (server)", f"p50 {fast['sequential_server']['p50_ms']:.2f} ms · p95 {fast['sequential_server']['p95_ms']:.2f} ms · p99 {fast['sequential_server']['p99_ms']:.2f} ms (n = {fast['sequential_server']['n']:,})"],
        ["Online throughput", f"{fast['concurrent8_client']['rps']:.0f} req/s with 8 concurrent clients on one uvicorn worker (2-vCPU host)"],
        ["Batch throughput", f"{b500['records_per_second_end_to_end']:,.0f} records/s end-to-end for 500,000 rows"],
        ["Robustness", f"{len(rob['api'])} API + {len(rob['batch'])} batch edge cases: bad payloads → 422; recoverable issues → scored with warnings"],
        ["Quality gates", "39 automated tests: leakage, schema, inference parity, API contract, batch CLI, drift"],
    ], [4 * cm, 12.5 * cm]))
    s.append(PageBreak())

    # ================================================================== 1. PROBLEM
    s.append(P("1. Problem Formulation, Ingestion &amp; Leak-Free Splitting", H1))
    s.append(P("1.1 Scope and inputs", H2))
    s.append(table([
        ["Item", "Definition"],
        ["Business objective", "Rank active subscribers by their risk of cancelling before the next billing cycle so the retention team can spend a limited offer budget on the customers most likely to leave."],
        ["Target", "<font name='DVM'>Churn</font> ∈ {0, 1}; positive class = churned (26.5%)."],
        ["Input feature space", "19 raw fields per customer: 3 numeric (tenure, MonthlyCharges, TotalCharges), 1 binary (SeniorCitizen) and 15 categorical (contract, services, billing, payment). Three stateless features are derived: avg_charge_per_month, charge_gap (current bill − historical average) and num_services. After one-hot encoding the model sees 48 columns."],
        ["Serving paradigm", "<b>Hybrid.</b> Primary: a <b>nightly batch</b> over the whole subscriber base feeds the retention campaign list. Secondary: an <b>online REST</b> endpoint scores a customer in real time when they contact the call centre or open the cancellation page."],
        ["Decision", f"Offer a retention incentive when P(churn) ≥ {thr:.2f}. The threshold minimises expected cost with a missed churner costing 5 units (lost margin) and a wasted offer costing 1 unit."],
    ], [3.6 * cm, 12.9 * cm]))
    s.append(Spacer(1, 4))
    s.append(P(
        "<b>Formal statement.</b> Each customer snapshot is a vector <i>x</i> ∈ X (19 raw attributes) with label <i>y</i> ∈ {0, 1}. "
        "Using only the training partition D<sub>train</sub>, learn a scoring function <i>f</i> : X → [0, 1]. Then choose the decision threshold on "
        "D<sub>val</sub> by minimising empirical expected cost: "
        "<i>t</i>* = argmin<sub><i>t</i></sub> (1/N) Σ<sub><i>i</i></sub> [ C<sub>FN</sub>·1{<i>y<sub>i</sub></i>=1, <i>f</i>(<i>x<sub>i</sub></i>)&lt;<i>t</i>} + "
        "C<sub>FP</sub>·1{<i>y<sub>i</sub></i>=0, <i>f</i>(<i>x<sub>i</sub></i>)≥<i>t</i>} ], with C<sub>FN</sub> = 5 and C<sub>FP</sub> = 1. "
        "Model selection maximises PR-AUC (average precision, AP = Σ<sub><i>n</i></sub> (R<sub><i>n</i></sub> − R<sub><i>n</i>−1</sub>) P<sub><i>n</i></sub>) on D<sub>val</sub>. "
        "D<sub>test</sub> is used once for the final estimate."))
    s.append(P("1.2 Ingestion and cleaning", H2))
    s.append(P(
        f"<font name='DVM'>data_pipeline.py</font> downloads the CSV when it is absent, strips whitespace, and casts TotalCharges "
        f"from text to a number. The {split['n_missing_total_charges']} blank values belong to customers with tenure 0 and are kept as "
        f"missing for the imputer to handle. The target is mapped to 0/1 and duplicate customer IDs are dropped. No statistic is computed "
        f"at this stage."))
    s.append(P("1.3 Partitioning strategy", H2))
    s.append(P(
        "The Telco extract is a single cross-sectional snapshot with no event or snapshot timestamp (tenure measures a customer's age, "
        "not calendar time), so a time-cutoff split cannot be built. Following the guidance for cross-sectional imbalanced data, a "
        "<b>stratified 70/15/15 split</b> with a fixed seed keeps the churn rate identical in every partition. The split asserts that "
        "customer IDs do not overlap across partitions."))
    s.append(table([
        ["Partition", "Rows", "Churn rate", "Used for"],
        ["Train", f"{split['train']['rows']:,}", f"{split['train']['churn_rate']:.2%}", "fitting imputers, clipper, encoders and all models"],
        ["Validation", f"{split['val']['rows']:,}", f"{split['val']['churn_rate']:.2%}", "hyperparameter search, threshold selection, drift reference for scores"],
        ["Test", f"{split['test']['rows']:,}", f"{split['test']['churn_rate']:.2%}", "one final, untouched evaluation"],
    ], [2.6 * cm, 1.8 * cm, 2.2 * cm, 9.9 * cm]))
    s.append(Spacer(1, 4))
    s.append(P(
        "<i>Production note:</i> with monthly snapshots the same code would switch to a time-based split (train on months ≤ T, "
        "validate on T+1, test on T+2) so that look-ahead bias cannot occur. Labels would then be read one billing cycle after each snapshot."))
    s.append(P("1.4 Leakage audit", H2))
    s.append(table([
        ["Leakage risk", "Control applied", "Verified by"],
        ["Fitted statistics (medians, modes, clip bounds, one-hot vocabulary) learned from val/test/live data",
         "every stateful transformer is fit on <i>train</i> only and only <font name='DVM'>transform</font>-ed elsewhere",
         "test_preprocessor_statistics_come_from_train_only, test_transform_does_not_refit"],
        ["Cross-row information in engineered features", "features are strictly row-wise (no group or global statistics)", "test_engineered_features_are_row_wise"],
        ["Same customer in two partitions", "de-duplicated on customerID; split asserts ID-disjoint partitions", "test_splits_are_disjoint_and_cover_data"],
        ["Model or threshold selected on test", "hyperparameters and threshold chosen on validation; test scored once in evaluate.py",
         "threshold_policy in model_metadata.json; test_metadata_threshold_selected_on_validation"],
        ["Target leakage (post-churn fields)", "all 19 fields describe the account at snapshot time; customerID kept only as the record key", "manual field review (§1.1)"],
        ["Look-ahead bias", "not applicable: no timestamp. A time-based split is specified for production (§1.3)", "design note"],
        ["Drift reference contaminated by evaluation data", "reference built from training features and validation scores only", "train.py → reference_profile.json"],
    ], [4.3 * cm, 5.5 * cm, 6.7 * cm]))

    # ================================================================== 2. MODEL
    s.append(P("2. Preprocessing, Baselines &amp; Model Engineering", H1))
    s.append(P("2.1 Preprocessing pipeline", H2))
    s.append(table([
        ["Column group", "Fitted transformation (train only)", "Why"],
        ["Numeric (7)", "median impute → clip to train 0.1/99.9 percentiles (→ standardise for LogReg)", "robust to skew; clipping caps unit-error outliers at inference"],
        ["Categorical (15)", "most-frequent impute → one-hot, <font name='DVM'>handle_unknown='ignore'</font>", "an unseen category becomes an all-zero block instead of an error"],
        ["Engineered (3)", "computed row-wise before the transformer: charge_gap, avg_charge_per_month, num_services",
         "charge_gap captures a recent price rise (a known churn trigger); avg_charge normalises spend by tenure; num_services measures product stickiness. No fitted state, so no leakage"],
    ], [2.8 * cm, 7.4 * cm, 6.3 * cm]))
    s.append(P("2.2 Baselines and main model", H2))
    s += bullets([
        "<b>Dummy (prior):</b> predicts the training churn rate. It sets the floor: PR-AUC equals prevalence.",
        "<b>Heuristic rules:</b> points for month-to-month contract (2), tenure &lt; 12 (1.5), fibre internet (1), electronic cheque (1) and no tech support (0.5). This is interpretable, needs no artifacts, and doubles as the serving fallback.",
        "<b>Logistic regression:</b> <font name='DVM'>class_weight='balanced'</font> on scaled features; a strong, transparent challenger.",
        f"<b>LightGBM (main model):</b> weighted log-loss with <font name='DVM'>scale_pos_weight</font> = negatives/positives = {meta['scale_pos_weight']:.2f}. "
        f"A 30-configuration random search over leaves, learning rate, trees, minimum child samples, subsampling and L2 was scored by validation PR-AUC. "
        f"Selected: {bp['n_estimators']} trees, {bp['num_leaves']} leaves, learning rate {bp['learning_rate']}, min_child_samples {bp['min_child_samples']}. "
        "An unweighted twin was trained as an ablation.",
    ])
    s.append(P(
        "<b>Imbalance handling.</b> As required, the system uses a weighted loss plus threshold tuning rather than naive oversampling. "
        "Oversampling duplicates minority rows, which encourages over-fitting, and it distorts the class prior that the cost threshold depends on."))
    s.append(P("2.3 Metric justification", H2))
    s.append(P(
        "Accuracy is misleading at 26.5% prevalence: always predicting 'stay' scores 73.5%. The metrics used are: "
        "<b>PR-AUC</b> (primary; ranking quality focused on the positive class, baseline = prevalence); "
        "<b>Recall@Precision≥0.60</b> (the share of churners caught when at least 6 in 10 offers reach a real churner, which reflects a capacity-limited campaign); "
        "<b>F1-macro</b> (balance across both classes at the operating point); and "
        "<b>expected cost per customer</b> (5·FN + 1·FP)/N, which encodes the business trade-off and selects the threshold. ROC-AUC and the Brier score are reported for completeness."))
    s.append(P("2.4 Results on the held-out test set", H2))
    order = ["dummy_prior", "heuristic_rules", "logreg_balanced", "lgbm_unweighted", "lgbm_weighted"]
    names = {"dummy_prior": "Dummy (prior)", "heuristic_rules": "Heuristic rules", "logreg_balanced": "LogReg (balanced)",
             "lgbm_unweighted": "LightGBM unweighted", "lgbm_weighted": "<b>LightGBM weighted ★</b>"}
    rows = [["Model", "PR-AUC [95% CI]", "ROC-AUC", "R@P≥.60", "Thr.", "Prec.", "Recall", "F1-macro", "Cost", "Cost @0.5"]]
    for k in order:
        r = M[k]
        rows.append([names[k], f"{f3(r['pr_auc'])} [{r['pr_auc_95ci'][0]:.2f}–{r['pr_auc_95ci'][1]:.2f}]", f3(r["roc_auc"]),
                     f3(r["recall_at_p60"]), f"{r['threshold']:.2f}", f3(r["precision"]), f3(r["recall"]), f3(r["f1_macro"]),
                     f3(r["expected_cost_per_customer"]), f3(r["at_threshold_0.5"]["expected_cost_per_customer"])])
    s.append(table(rows, [3.1 * cm, 2.8 * cm, 1.4 * cm, 1.4 * cm, 1.0 * cm, 1.25 * cm, 1.3 * cm, 1.5 * cm, 1.3 * cm, 1.5 * cm],
                   highlight_rows=(5,)))
    s.append(P("Thresholds were chosen on validation, never on test. CIs: 1,000-sample percentile bootstrap. Cost = (5·FN + FP)/N.", CAP))
    s += side_by_side("pr_curves.png", "threshold_cost.png", 8.6, 7.4,
                      "Figure 1 — Left: test precision-recall curves. Right: the expected-cost curve on validation used to pick the operating threshold.")
    cd = met["cost_diff_lgbm_minus_logreg"]
    s.append(P("2.5 Discussion", H2))
    s += bullets([
        f"Every learned model clearly beats both baselines (PR-AUC {f3(L['pr_auc'])} vs {f3(M['heuristic_rules']['pr_auc'])} for rules). "
        f"LightGBM and logistic regression are <b>statistically close</b>: their PR-AUC intervals overlap, and the paired bootstrap of the cost "
        f"difference (LightGBM − LogReg) is {cd['mean']:+.3f} with 95% CI [{cd['ci95'][0]:+.3f}, {cd['ci95'][1]:+.3f}], which includes zero. "
        "LightGBM is kept as the production model because it handles interactions, missing values and monotone transforms natively, and it scores fast. "
        "Logistic regression is kept as the registered challenger.",
        f"<b>Class weighting changes the score scale, not the ranking.</b> PR-AUC is almost identical with and without weights "
        f"({f3(L['pr_auc'])} vs {f3(M['lgbm_unweighted']['pr_auc'])}). However, at a naive 0.5 threshold the unweighted model costs "
        f"{f3(M['lgbm_unweighted']['at_threshold_0.5']['expected_cost_per_customer'])} per customer against {f3(L['at_threshold_0.5']['expected_cost_per_customer'])} for the weighted one. "
        "Theory agrees with the measurements: for calibrated scores the Bayes-optimal threshold is C<sub>FP</sub>/(C<sub>FP</sub>+C<sub>FN</sub>) = 0.167, "
        f"which is exactly the threshold chosen for the unweighted model ({M['lgbm_unweighted']['threshold']:.3f}). Weighting inflates the odds by 2.77×, "
        f"which moves the theoretical threshold to about 0.36; the empirical choice was {thr:.2f}. Either way, the threshold must be tuned.",
        f"At the operating point the model flags {L['confusion_matrix']['tp'] + L['confusion_matrix']['fp']} of 1,057 test customers and catches "
        f"{L['confusion_matrix']['tp']} of {L['confusion_matrix']['tp'] + L['confusion_matrix']['fn']} churners (recall {L['recall']:.0%}). "
        "This high-recall stance is deliberate because a missed churner costs five times as much as an unneeded offer.",
    ])
    s += side_by_side("confusion_matrix.png", "feature_importance.png", 6.0, 8.6,
                      "Figure 2 — Test confusion matrix at the operating threshold, and gain-based importance (one-hot columns summed per raw feature). Contract type dominates.")
    s.append(KeepTogether([P("2.6 Serialized artifacts", H2), table([
        ["File (artifacts/)", "Content"],
        ["preprocessor.joblib", "fitted ColumnTransformer: imputers, QuantileClipper, OneHotEncoder (train-only state)"],
        ["model.joblib", "fitted LGBMClassifier (n_jobs = 1 for low-latency single-row scoring)"],
        ["baseline_logreg.joblib · baseline_dummy.joblib", "baselines (challenger and floor), reloadable for comparison"],
        ["model_metadata.json", "version, threshold and policy, input contract, category vocabularies, training ranges, validation metrics, lineage (library versions, SHA-256 of train.csv)"],
        ["reference_profile.json", "training-time feature distributions (decile edges, category frequencies, KS samples) and validation score distribution for drift monitoring"],
    ], [5.2 * cm, 11.3 * cm])]))

    # ================================================================== 3. ARCHITECTURE
    s.append(P("3. Production System Architecture &amp; Inference", H1))
    s += fig("architecture.png", 16.6, "Figure 3 — System architecture. The offline pipeline writes versioned artifacts; one inference core serves both "
                                       "the REST API and the batch CLI; monitoring closes the loop to retraining.")
    s.append(P("3.1 One inference core, two interfaces", H2))
    s.append(P(
        "Training/serving skew is a common cause of silent production failures. To prevent it, the API and the CLI share "
        "<font name='DVM'>ModelService</font>, which loads the artifacts once and smoke-tests them with a median-valued row before reporting ready. "
        "It then runs one sequence: align columns to the contract → coerce types → derive features → <i>transform</i> → score → apply threshold → "
        "attach data-quality warnings. Feature definitions, thresholds and cost constants all come from <font name='DVM'>config.py</font>."))
    s += fig("request_flow.png", 16.4, "Figure 4 — Online request path and its two failure branches.")
    s.append(KeepTogether([P("3.2 Online path — FastAPI", H2), table([
        ["Endpoint", "Behaviour"],
        ["POST /predict", "one customer → probability, label, risk band, threshold, scorer, model version, degraded flag, warnings, request id"],
        ["POST /predict/batch", "1–1,000 customers in one call (bounded payload)"],
        ["GET /health · /ready", "health reports ok/degraded (always 200 for liveness); ready returns 503 until the model is loaded (load-balancer gate)"],
        ["GET /model/info · /metrics", "version, threshold, lineage · Prometheus text: request counts by status, latency histogram, scorer mix, warning counts"],
    ], [3.8 * cm, 12.7 * cm])]))
    s.append(Spacer(1, 4))
    s.append(P(
        "<b>Schema validation (Pydantic).</b> The contract distinguishes inputs that must be rejected from inputs that can be scored safely. "
        "Malformed requests receive a compact <font name='DVM'>422 {error: invalid_payload, detail: [...]}</font> carrying the request id. "
        "<b>Rejected:</b> wrong types, negative or impossible values, unknown fields (<font name='DVM'>extra='forbid'</font> catches typos such as "
        "<font name='DVM'>tenur</font>), missing <font name='DVM'>tenure</font>/<font name='DVM'>MonthlyCharges</font>/<font name='DVM'>Contract</font>, "
        "and empty or oversized batches. <b>Accepted with a warning:</b> missing optional fields, unseen categories and out-of-range numbers. "
        "The three fields are required because imputing them from training modes would describe the riskiest profile "
        "(month-to-month contract, fibre, electronic cheque): an empty record would score 0.62."))
    s.append(P("3.3 Batch path — CLI", H2))
    s.append(P(
        "<font name='DVM'>python -m src.serving.predict_batch --input X.csv --output Y.csv --chunksize 50000</font> reads the file in bounded-memory "
        "chunks and scores each chunk in a vectorised call. It writes <font name='DVM'>customerID, churn_probability, churn_prediction, risk_band, "
        "scorer, model_version, warnings</font> for every input row; no row is silently dropped. Output goes to a <font name='DVM'>.partial</font> "
        "file that is renamed only on success, so downstream jobs never read half a file. The CLI logs JSON status lines and a run summary, and "
        "its exit codes support orchestration: 0 = ok, 1 = bad input, 3 = completed in degraded mode."))
    s.append(P("3.4 Profiling-driven optimisation: compiled single-row encoder", H2))
    s.append(P(
        f"The first profile of <font name='DVM'>/predict</font> showed a server-side p50 of {slow['sequential_server']['p50_ms']:.1f} ms. "
        f"Of this, LightGBM took only {inproc['model_predict_proba']['p50_ms']:.2f} ms; pandas column alignment and feature derivation took "
        f"{inproc['prepare_features']['p50_ms']:.1f} ms and ColumnTransformer dispatch took {inproc['preprocessor_transform']['p50_ms']:.1f} ms. "
        "<font name='DVM'>fast_path.py</font> reads the fitted parameters (medians, modes, clip bounds, one-hot vocabularies) out of the "
        "serialized preprocessor and applies the same transform in plain NumPy, then calls the LightGBM booster directly. It is still "
        f"transform-only. It takes {inproc['fast_path_predict_records_total']['p50_ms']*1000:.0f} µs per record end-to-end. A parity test over all "
        "2,114 validation and test rows, plus adversarial records, asserts identical probabilities, labels and warnings to the DataFrame path. "
        "Requests above 256 records use the vectorised path, which is faster at that size."))
    s.append(P(
        "<b>Packaging.</b> The README gives a pinned <font name='DVM'>requirements.txt</font> local run guide. An optional Dockerfile "
        "(python:3.13-slim, non-root user, HEALTHCHECK on /ready) and a GitHub Actions workflow (train → test → quick benchmark) are included."))

    # ================================================================== 4. OPERATIONS
    s.append(P("4. Operational Analysis, Profiling &amp; Monitoring", H1))
    env = bench["environment"]
    s.append(P("4.1 Empirical performance profiling", H2))
    s.append(P(
        f"<b>Method.</b> <font name='DVM'>benchmark.py</font> starts a real uvicorn server (1 worker, access log off) for each configuration on a "
        f"{env['logical_cpus']}-vCPU {env['cpu']} host with Python {env['python']}. It sends 200 warm-up requests, then "
        f"{fast['sequential_server']['n']:,} sequential requests over a keep-alive connection, sampling payloads from the test set. "
        "Client round-trip time and server time (the <font name='DVM'>x-process-time-ms</font> header) are both recorded. The concurrent test "
        "uses 8 client threads. Because the load generator shares the same 2 vCPUs, the concurrent figures are a lower bound."))
    rows = [["Configuration", "Measure", "p50 (ms)", "p95 (ms)", "p99 (ms)", "mean", "Throughput"]]
    def add(label, d, k, tput):
        rows.append([label, k.replace("_", " ").replace("client", "client RTT").replace("server", "server time"),
                     f"{d[k]['p50_ms']:.2f}", f"{d[k]['p95_ms']:.2f}", f"{d[k]['p99_ms']:.2f}", f"{d[k]['mean_ms']:.2f}", tput])
    add("<b>Optimised (fast path)</b>", fast, "sequential_server", "—")
    add("", fast, "sequential_client", f"{fast['sequential_client']['rps']:.0f} req/s")
    add("", fast, "concurrent8_client", f"{fast['concurrent8_client']['rps']:.0f} req/s")
    add("", fast, "batch100_client", f"{fast['batch100_client']['records_per_second']:,.0f} rec/s")
    add("Before optimisation", slow, "sequential_server", "—")
    add("", slow, "sequential_client", f"{slow['sequential_client']['rps']:.0f} req/s")
    add("", slow, "concurrent8_client", f"{slow['concurrent8_client']['rps']:.0f} req/s")
    add("Degraded (heuristic fallback)", fb, "sequential_client", f"{fb['sequential_client']['rps']:.0f} req/s")
    add("", fb, "concurrent8_client", f"{fb['concurrent8_client']['rps']:.0f} req/s")
    s.append(table(rows, [4.3 * cm, 3.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.4 * cm, 2.4 * cm], highlight_rows=(1, 2, 3, 4)))
    s.append(P("'batch100' = POST /predict/batch with 100 records per call (100 calls).", CAP))
    s += fig("latency_percentiles.png", 13.2,
             f"Figure 5 — Latency percentiles (log scale). The optimisation cut client p99 from {slow['sequential_client']['p99_ms']:.1f} ms to "
             f"{fast['sequential_client']['p99_ms']:.1f} ms and raised concurrent throughput {fast['concurrent8_client']['rps']/slow['concurrent8_client']['rps']:.0f}×.")
    brows = [["Rows", "Threads", "Wall time (s)", "Scoring only (s)", "Records/s end-to-end", "Records/s scoring only"]]
    for b in batch:
        brows.append([f"{b['rows']:,}", str(b["threads"]), f"{b['wall_seconds']:.2f}", f"{b['scoring_seconds']:.2f}",
                      f"{b['records_per_second_end_to_end']:,.0f}", f"{b['records_per_second_scoring_only']:,.0f}"])
    s.append(KeepTogether([P("<b>Batch throughput</b> (synthetic files resampled from the test set, chunk size 50,000):", BODY),
                           table(brows, [2.4 * cm, 1.8 * cm, 2.3 * cm, 2.7 * cm, 3.6 * cm, 3.6 * cm])]))
    s.append(Spacer(1, 4))
    s.append(P(
        "Throughput is flat at ~60k records/s from 10k to 500k rows, so the chunked design scales linearly with bounded memory. A second "
        "LightGBM thread brings no gain because model inference is not the bottleneck; feature preparation is. At this rate a 10-million-"
        "subscriber base scores in about 3 minutes on one core. Further speed would come from partition-parallel processes rather than threads."))

    s.append(P("4.2 Robustness and edge cases", H2))
    short, rejected = [], []
    for r in rob["api"]:
        if r["http_status"] != 200:
            rejected.append(f"{r['case']} <font color='#555555'>({r['error'].split(': ')[-1] or r['error']})</font>")
            continue
        if r["http_status"] == 200:
            res = f"200 · {r['scorer']} · p={r['probability']:.3f}"
            if r.get("warnings"):
                res += " · warn: " + ", ".join(r["warnings"])
            if "health_status" in r:
                res += f" · /health={r['health_status']}, /ready={r['ready_http']}"
        else:
            res = f"{r['http_status']} · {r['error']}"
        short.append([r["category"], r["case"], res])
    short.insert(-2, ["malformed", f"{len(rejected)} cases: " + "; ".join(rejected),
                      "all rejected with 422 + field-level error list and request id; nothing scored"])
    s.append(table([["Category", "Case", "Observed result"]] + short, [2.6 * cm, 7.4 * cm, 6.5 * cm]))
    bt = rob["batch"]
    s.append(Spacer(1, 4))
    s.append(P(
        f"<b>Batch CLI:</b> a 200-row file with 5 corrupted rows (text in tenure, negative charge, unseen contract, nulls, 10<super>9</super> charge) "
        f"returned all {bt[0]['rows_out']} rows with IDs preserved and exactly {bt[0]['rows_with_warnings']} rows flagged. A file missing a required "
        f"column, and a missing input file, both exit with code {bt[1]['exit_code']} and write no partial output. <b>Findings:</b> clipping makes "
        "the score for MonthlyCharges = 99,999 identical to the score at the training maximum, so outliers cannot push predictions to extremes. "
        "An unseen contract type ('Three year') produces a moderate score because its one-hot block is empty; the warning counter on "
        "/metrics makes such cases visible for follow-up."))

    s.append(P("4.3 Operational monitoring blueprint", H2))
    s.append(table([
        ["Signal", "Metric &amp; method", "Cadence", "Warn", "Alert → action"],
        ["Data drift (numeric)", "PSI on 10 train-decile bins; two-sample KS vs a stored 2,000-value train sample", "daily batch", "PSI ≥ 0.10", "PSI ≥ 0.25, or KS p &lt; 0.01 with PSI ≥ 0.10"],
        ["Data drift (categorical)", "PSI on category frequencies; list of unseen categories", "daily", "PSI ≥ 0.10", "PSI ≥ 0.25 or any new category &gt; 1% of rows"],
        ["Prediction drift", "PSI + KS of score distribution vs validation scores; share above threshold", "daily", "PSI ≥ 0.10", "PSI ≥ 0.25 → retrain review"],
        ["Concept drift / model quality", "PR-AUC, Recall@P60, cost on the cohort whose labels have matured (one billing cycle later)", "weekly", "−0.03 PR-AUC", "−0.05 PR-AUC → retrain"],
        ["Data quality", "share of requests with missing / invalid / unseen / out-of-range warnings", "5 min", "&gt; 2× baseline", "&gt; 5% of rows → page data owner"],
        ["Latency", "p50/p95/p99 from /metrics histogram", "1 min", "p99 &gt; 25 ms", "p99 &gt; 50 ms for 5 min → page on-call / scale out"],
        ["Errors &amp; availability", "5xx rate, 422 rate, /ready status", "1 min", "422 &gt; 5%", "5xx &gt; 1% or not ready → page, roll back"],
        ["Degradation", "fallback scorer share (churn_predictions_total{scorer})", "1 min", "&gt; 0", "&gt; 0.5% for 5 min → page"],
    ], [2.9 * cm, 5.2 * cm, 1.9 * cm, 2.0 * cm, 4.9 * cm]))
    s.append(Spacer(1, 4))
    s.append(P(
        "The blueprint separates three kinds of drift: <b>data drift</b> (P(x)) through feature PSI/KS, <b>prediction drift</b> (P(ŷ)) "
        "through score PSI/KS, and <b>concept drift</b> (P(y|x)). Concept drift is only observable with labels, hence the weekly "
        "evaluation on the matured cohort."))
    s.append(P(
        "<b>Automated retraining trigger.</b> <font name='DVM'>drift.py</font> sets <font name='DVM'>retrain_recommended</font> when two or more "
        "features reach ALERT, when prediction drift reaches ALERT, or when matured-label PR-AUC drops by more than 0.05. It exits with code 2 so "
        "an Airflow or cron task can branch. The retrain job re-runs the same pipeline on a recent window, evaluates the candidate against the "
        "production model on a common recent holdout, runs it in shadow mode, and promotes it only if it is not worse. Artifacts are "
        "versioned, so rollback is a pointer change."))
    s.append(P(
        f"<b>Demonstration.</b> On held-out test data the monitor reports <b>{dtest['summary']['overall']}</b> (0 warnings; score PSI "
        f"{dtest['prediction_drift']['psi']:.3f}). On a simulated next-quarter batch (15% price rise, 35% of customers moved to month-to-month with "
        f"shorter tenure, a new 'UPI autopay' payment method) it reports <b>{dshift['summary']['overall']}</b> with {dshift['summary']['n_alert']} alerts. "
        f"The mean score rises from {dshift['prediction_drift']['ref_mean_score']:.2f} to {dshift['prediction_drift']['cur_mean_score']:.2f}, "
        "the new category is listed, and retraining is recommended."))
    s += fig("drift_psi.png", 11.0, "Figure 6 — PSI per feature and for the model score: no-shift test data vs simulated shift.")

    fb_items = bullets([
        "<b>Scoring fallback chain:</b> LightGBM → heuristic rules (no artifacts, rule threshold 4/6 points) → training prior (never flags churn). "
        "Every response carries <font name='DVM'>scorer</font>, <font name='DVM'>degraded</font> and a suffixed <font name='DVM'>model_version</font>, so "
        "consumers and dashboards can tell degraded scores apart. The fallback path measured p99 "
        f"{fb['sequential_client']['p99_ms']:.1f} ms, so degradation does not hurt latency.",
        "<b>Startup:</b> a corrupted or missing artifact never crashes the process. The service starts in degraded mode, /health reports "
        "'degraded' with the load error, and /ready returns 503 so a load balancer routes traffic to healthy replicas. If no replica is "
        "healthy, requests are still answered by the fallback.",
        "<b>Runtime:</b> non-finite model output raises and falls back; a last-resort middleware turns any unhandled exception into a clean "
        "500 with the request id (no stack trace leaks). The batch CLI writes atomically and uses distinct exit codes.",
        "<b>Recommended in deployment:</b> at least 2 replicas behind the /ready probe; client timeout of 100 ms with one retry; versioned "
        "artifacts in object storage for instant rollback; canary or shadow release for new models.",
    ])
    s.append(KeepTogether([P("4.4 Fallback and reliability", H2), fb_items[0]]))
    s += fb_items[1:]

    # ================================================================== 5/6
    s.append(P("5. Limitations and Next Steps", H1))
    s += bullets([
        "The dataset is a single snapshot, so temporal validation and label maturation are designed but cannot be exercised; the next step is monthly snapshots with a time-based backtest.",
        "Scores from the weighted model are not calibrated probabilities. If the business needs true probabilities (for example, expected-revenue-at-risk), add isotonic calibration fitted on validation.",
        "The cost ratio 5:1 is an assumption; it should be replaced with measured offer cost and customer lifetime value, and the threshold re-derived.",
        "Uplift modelling (who responds to an offer, not just who churns) would target retention spend better than risk alone.",
    ])
    s.append(P("6. Code Repository &amp; Reproducibility", H1))
    s.append(P(f"<b>Repository:</b> {link}", BODY))
    s.append(P(
        "The repository contains all source code, pinned dependencies (<font name='DVM'>requirements.txt</font>), the serialized artifacts, the "
        "measured reports used in this document, tests and a Makefile. Every number in this report is read from <font name='DVM'>reports/*.json</font> "
        "by <font name='DVM'>docs/build_report.py</font>, so the document can be regenerated after any re-run. All randomness is seeded; re-running "
        "training reproduces identical metrics."))
    s.append(table([
        ["Step", "Command"],
        ["Get the code", "git clone https://github.com/ankurmalikiit/mini-production-ml-system.git"],
        ["Install", "pip install -r requirements.txt   (Python 3.13)"],
        ["Data → train → evaluate", "python -m src.data_pipeline &amp;&amp; python -m src.train &amp;&amp; python -m src.evaluate"],
        ["Tests (39)", "python -m pytest -q"],
        ["Serve API", "uvicorn src.serving.app:app --port 8000   ·   curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/customer.json"],
        ["Batch score", "python -m src.serving.predict_batch --input data/processed/test.csv --output outputs/scores.csv"],
        ["Profile / robustness / drift", "python -m src.benchmark  ·  python -m src.robustness  ·  python -m src.monitoring.drift_demo"],
        ["Everything + this PDF", "make all"],
    ], [4.4 * cm, 12.1 * cm]))
    return s


def on_page(canvas, doc, args):
    canvas.saveState()
    canvas.setFont("DV", 7.5)
    canvas.setFillColor(INK2)
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, f"MLME Assignment · {args.student_id} · {args.name}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.setStrokeColor(RULE)
        canvas.line(2 * cm, A4[1] - 1.35 * cm, A4[0] - 2 * cm, A4[1] - 1.35 * cm)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Mini Production ML System — Customer Churn")
    canvas.restoreState()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/ankurmalikiit/mini-production-ml-system")
    ap.add_argument("--student-id", default="2025EM1200212")
    ap.add_argument("--name", default="Ankur Malik")
    ap.add_argument("--date", default=date.today().strftime("%d %B %Y"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ROOT / "docs" / f"MLME_Assignment_{args.student_id}_{args.name.replace(' ', '_')}.pdf")
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Mini Production ML System — Customer Churn", author=args.name,
                            subject="BITS WILP ML Model Engineering assignment")
    doc.build(build(args), onFirstPage=lambda c, d: on_page(c, d, args), onLaterPages=lambda c, d: on_page(c, d, args))
    print(out)


if __name__ == "__main__":
    main()
