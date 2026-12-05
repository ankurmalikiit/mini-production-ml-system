PY ?= python

.PHONY: setup data train evaluate test serve batch benchmark robustness drift report all docker

setup:      ## install pinned dependencies
	$(PY) -m pip install -r requirements.txt
data:       ## download + clean + leak-free split
	$(PY) -m src.data_pipeline
train:      ## tune, fit, choose threshold, serialize artifacts
	$(PY) -m src.train
evaluate:   ## test-set metrics + figures
	$(PY) -m src.evaluate
test:       ## unit + integration tests
	$(PY) -m pytest -q
serve:      ## run the REST API on :8000
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
batch:      ## score the held-out test file with the batch CLI
	$(PY) -m src.serving.predict_batch --input data/processed/test.csv --output outputs/test_scores.csv
benchmark:  ## latency percentiles + batch throughput
	$(PY) -m src.benchmark
robustness: ## edge-case evaluation
	$(PY) -m src.robustness
drift:      ## PSI/KS drift demo (no-shift vs simulated shift)
	$(PY) -m src.monitoring.drift_demo
report:     ## build the PDF report from reports/*.json
	$(PY) docs/build_report.py
all: data train evaluate test batch robustness drift benchmark report
docker:
	docker build -t churn-api:1.0.0 . && docker run --rm -p 8000:8000 churn-api:1.0.0
