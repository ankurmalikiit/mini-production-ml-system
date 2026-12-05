"""FastAPI online scoring service.

Run locally:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --workers 1
Endpoints:
    GET  /health         liveness + model status (200 even when degraded)
    GET  /ready          readiness for a load balancer (503 when model not loaded)
    POST /predict        score one customer
    POST /predict/batch  score up to 1000 customers
    GET  /model/info     version, threshold, lineage
    GET  /metrics        Prometheus text exposition (requests, latency, fallbacks)
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from src.serving.model_service import SCORER_MODEL, ModelService
from src.serving.schemas import BatchRequest, BatchResponse, CustomerFeatures, HealthResponse, PredictionResponse

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ACCESS_LOG = os.getenv("ACCESS_LOG", "1") == "1"
logging.basicConfig(level=LOG_LEVEL, format="%(message)s")
log = logging.getLogger("churn_api")

LATENCY_BUCKETS_MS = (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000)


class Telemetry:
    """Tiny in-process metrics registry (swap for prometheus_client in production)."""

    def __init__(self):
        self.requests = Counter()  # (path, status) -> n
        self.scorer = Counter()  # scorer -> n rows
        self.warnings = Counter()  # warning type -> n
        self.hist = Counter()  # bucket -> n
        self.lat_sum = 0.0
        self.lat_n = 0

    def observe(self, path, status, ms):
        self.requests[(path, status)] += 1
        self.lat_sum += ms
        self.lat_n += 1
        for b in LATENCY_BUCKETS_MS:
            if ms <= b:
                self.hist[b] += 1
        self.hist["+Inf"] += 1

    def render(self) -> str:
        lines = ["# TYPE churn_http_requests_total counter"]
        lines += [f'churn_http_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in self.requests.items()]
        lines.append("# TYPE churn_predictions_total counter")
        lines += [f'churn_predictions_total{{scorer="{k}"}} {n}' for k, n in self.scorer.items()]
        lines.append("# TYPE churn_input_warnings_total counter")
        lines += [f'churn_input_warnings_total{{type="{k}"}} {n}' for k, n in self.warnings.items()]
        lines.append("# TYPE churn_request_latency_ms histogram")
        lines += [f'churn_request_latency_ms_bucket{{le="{b}"}} {self.hist[b]}' for b in (*LATENCY_BUCKETS_MS, "+Inf")]
        lines += [f"churn_request_latency_ms_sum {self.lat_sum:.3f}", f"churn_request_latency_ms_count {self.lat_n}"]
        return "\n".join(lines) + "\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = ModelService.load(os.getenv("ARTIFACT_DIR"))
    app.state.telemetry = Telemetry()
    app.state.started = time.time()
    yield


app = FastAPI(title="Churn Scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 — last-resort guard, never leak a stack trace
        log.exception("unhandled error rid=%s", rid)
        response = JSONResponse(status_code=500, content={"request_id": rid, "error": "internal_error"})
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{ms:.3f}"
    request.app.state.telemetry.observe(request.url.path, response.status_code, ms)
    if ACCESS_LOG:
        log.info(json.dumps({"rid": rid, "method": request.method, "path": request.url.path,
                             "status": response.status_code, "latency_ms": round(ms, 3)}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"request_id": request.state.request_id, "error": "invalid_payload", "detail": errors}),
    )


def _score(request: Request, records: list[CustomerFeatures]) -> list[dict]:
    svc: ModelService = request.app.state.svc
    tel: Telemetry = request.app.state.telemetry
    res = svc.predict_records([r.model_dump() for r in records])
    out = []
    for rec, row in zip(records, res):
        for w in row["warnings"]:
            tel.warnings[w.split(":")[0]] += 1
        tel.scorer[row["scorer"]] += 1
        out.append({
            **row,
            "customerID": rec.customerID,
            "churn_probability": float(row["churn_probability"]),
            "churn_prediction": bool(row["churn_prediction"]),
            "threshold": svc.threshold,
            "degraded": row["scorer"] != SCORER_MODEL,
        })
    return out


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    svc: ModelService = request.app.state.svc
    return HealthResponse(
        status="ok" if svc.ready else "degraded", model_loaded=svc.ready, model_version=svc.version,
        uptime_seconds=round(time.time() - request.app.state.started, 1), load_error=svc.load_error,
    )


@app.get("/ready")
def ready(request: Request):
    svc: ModelService = request.app.state.svc
    return JSONResponse(status_code=200 if svc.ready else 503, content={"ready": svc.ready})


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures, request: Request):
    return {**_score(request, [payload])[0], "request_id": request.state.request_id}


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request):
    preds = _score(request, payload.instances)
    return {"request_id": request.state.request_id, "n": len(preds), "predictions": preds}


@app.get("/model/info")
def model_info(request: Request):
    return request.app.state.svc.info()


@app.get("/metrics", response_class=PlainTextResponse)
def metrics(request: Request):
    return request.app.state.telemetry.render()
