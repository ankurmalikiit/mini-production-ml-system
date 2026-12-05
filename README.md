# Mini Production ML System — Telco Customer Churn

**Author:** Ankur Malik (2025EM1200212) · **Report:** [`docs/MLME_Assignment_2025EM1200212_Ankur_Malik.pdf`](docs/MLME_Assignment_2025EM1200212_Ankur_Malik.pdf)

End-to-end production ML system for **Option A: Customer Churn Prediction** (imbalanced binary classification),
built for the BITS Pilani WILP *ML Model Engineering* assignment.

Leak-free preprocessing → class-weighted LightGBM with cost-based threshold → serialized artifacts →
**FastAPI online service** *and* **batch CLI** sharing one inference core → measured latency/throughput →
robustness suite → PSI/KS drift monitoring with retrain triggers.

| | |
|---|---|
| Dataset | IBM Telco Customer Churn (7,043 customers, 26.5% churn) — public, fetched automatically |
| Model | LightGBM, `scale_pos_weight = 2.77`, threshold 0.42 chosen on validation by expected cost (C_FN = 5, C_FP = 1) |
| Test PR-AUC | **0.664** (95% CI 0.608–0.723) vs 0.265 dummy, 0.562 heuristic rules, 0.639 logistic regression |
| Online latency | server p50 **1.1 ms** / p95 1.7 ms / p99 2.1 ms; client RTT p99 3.3 ms; 666 RPS with 8 concurrent clients on 1 worker |
| Batch throughput | **~62,000 records/s** end-to-end (500k rows, 1 thread) |
| Tests | 39 pytest tests (pipeline leakage, schemas, inference parity, API, batch, drift) |

---

## 1. Quickstart

```bash
git clone https://github.com/ankurmalikiit/mini-production-ml-system.git && cd mini-production-ml-system
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions

python -m src.data_pipeline              # download + clean + stratified 70/15/15 split
python -m src.train                      # tune, fit, pick threshold, write artifacts/
python -m src.evaluate                   # test metrics + figures -> reports/
python -m pytest -q                      # 39 tests
```
Or simply `make all` (data → train → evaluate → test → batch → robustness → drift → benchmark → report).

## 2. Online serving (REST)

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# optional container:  docker build -t churn-api:1.0.0 . && docker run -p 8000:8000 churn-api:1.0.0
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + model status (`ok` / `degraded`) |
| GET | `/ready` | readiness for load balancers (503 if model not loaded) |
| POST | `/predict` | score one customer |
| POST | `/predict/batch` | score up to 1,000 customers |
| GET | `/model/info` | version, threshold, lineage |
| GET | `/metrics` | Prometheus text: requests, latency histogram, fallbacks, input warnings |

```bash
curl -s -X POST localhost:8000/predict       -H 'content-type: application/json' -d @examples/customer.json
curl -s -X POST localhost:8000/predict/batch -H 'content-type: application/json' -d @examples/batch_request.json
curl -s -X POST localhost:8000/predict       -H 'content-type: application/json' -d @examples/malformed.json   # -> 422
curl -s localhost:8000/health ; curl -s localhost:8000/metrics
```
```json
{"customerID":"7590-VHVEG","churn_probability":0.857,"churn_prediction":true,"risk_band":"high",
 "threshold":0.4197,"scorer":"model","model_version":"1.0.0","degraded":false,"warnings":[],"request_id":"…"}
```
Malformed input returns `422` with a compact error list, e.g. `{"error":"invalid_payload","detail":[{"loc":["body","tenure"],"type":"greater_than_equal"}]}`.

**Validation policy** — *reject* (422): wrong types, negative/impossible values, unknown fields, missing
`tenure`/`MonthlyCharges`/`Contract`, empty or >1,000-row batches. *Accept + warn*: missing optional fields
(imputed with training statistics), unseen categories (one-hot ignore), out-of-range numerics (clipped to
training 0.1/99.9 percentiles).

## 3. Batch scoring (CLI)

```bash
python -m src.serving.predict_batch --input data/processed/test.csv --output outputs/test_scores.csv \
       --chunksize 50000 --threads 1
```
Chunked, vectorized, keeps `customerID` on every row, writes atomically (`.partial` → rename), logs JSON
status lines and a run summary. Exit codes: `0` ok, `1` bad input, `3` completed in degraded mode.

## 4. Profiling, robustness, drift

```bash
python -m src.benchmark          # API p50/p95/p99 (3 server modes) + batch rec/s -> reports/benchmark.json
python -m src.robustness         # 21 API + 3 batch edge cases               -> reports/robustness.json
python -m src.monitoring.drift_demo                       # no-shift vs simulated shift
python -m src.monitoring.drift --current <new_batch.csv>  # production use; exit code 2 on ALERT
```

## 5. Results at a glance

| Precision-recall (test) | Latency percentiles | Drift monitor |
|---|---|---|
| ![PR](reports/figures/pr_curves.png) | ![Latency](reports/figures/latency_percentiles.png) | ![Drift](reports/figures/drift_psi.png) |

![Architecture](reports/figures/architecture.png)

Raw measurements: `reports/metrics.json`, `reports/benchmark.json`, `reports/robustness.json`, `reports/drift_*.json`.

## 6. Repository layout

```
mini-production-ml-system/
├── README.md  requirements.txt  Dockerfile  Makefile  .github/workflows/ci.yml
├── data/raw/                 Telco-Customer-Churn.csv (auto-downloaded by data_pipeline.py)
├── data/processed/           train/val/test.csv + split_summary.json
├── artifacts/                preprocessor.joblib, model.joblib, baseline_*.joblib,
│                             model_metadata.json, reference_profile.json
├── src/
│   ├── config.py             single source of truth: features, paths, costs, drift thresholds
│   ├── features.py           stateless feature engineering, QuantileClipper, preprocessor, heuristic rules
│   ├── data_pipeline.py      ingestion, cleaning, leak-free stratified split
│   ├── train.py              baselines, tuning, class weighting, threshold, export
│   ├── evaluate.py           test metrics, bootstrap CIs, PR/ROC, confusion matrix, importance
│   ├── metrics.py            PR-AUC, Recall@Precision, cost, threshold search
│   ├── benchmark.py          latency/throughput profiling
│   ├── robustness.py         edge-case evaluation
│   ├── serving/
│   │   ├── app.py            FastAPI service
│   │   ├── schemas.py        Pydantic request/response contracts
│   │   ├── model_service.py  shared inference core + fallback chain
│   │   ├── fast_path.py      compiled single-row encoder (parity-tested)
│   │   └── predict_batch.py  batch CLI
│   └── monitoring/
│       ├── drift.py          PSI + KS feature/prediction drift, alerting
│       └── drift_demo.py
├── examples/                 sample JSON payloads for curl
├── tests/                    pytest suite
├── reports/                  metrics.json, benchmark.json, robustness.json, drift_*.json, figures/
└── docs/build_report.py      regenerates the PDF report from reports/*
```

## 7. Reproducibility notes
* All randomness is seeded (`RANDOM_STATE = 42`); re-running `src.train` reproduces identical metrics.
* `artifacts/model_metadata.json` records library versions, the SHA-256 of the training file, the threshold
  policy and validation metrics for lineage.
* Benchmarks were measured on a 2-vCPU Intel Xeon @ 2.30 GHz VM, Python 3.13; absolute numbers will vary by host.
