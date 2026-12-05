"""REST contract tests against the real FastAPI app (in-process)."""


def test_health_and_ready(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True
    assert client.get("/ready").status_code == 200


def test_predict_ok(client, valid_record):
    r = client.post("/predict", json=valid_record)
    assert r.status_code == 200
    j = r.json()
    assert j["customerID"] == "T-1" and 0 <= j["churn_probability"] <= 1
    assert j["scorer"] == "model" and j["degraded"] is False
    assert j["churn_prediction"] == (j["churn_probability"] >= j["threshold"])
    assert "x-request-id" in r.headers and "x-process-time-ms" in r.headers


def test_request_id_propagates(client, valid_record):
    r = client.post("/predict", json=valid_record, headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123" and r.json()["request_id"] == "abc123"


def test_malformed_payloads_rejected(client, valid_record):
    assert client.post("/predict", json={**valid_record, "tenure": -1}).status_code == 422
    assert client.post("/predict", json={**valid_record, "MonthlyCharges": "abc"}).status_code == 422
    assert client.post("/predict", content=b"{bad", headers={"content-type": "application/json"}).status_code == 422
    r = client.post("/predict", json={"tenure": 1})
    assert r.status_code == 422 and r.json()["error"] == "invalid_payload"


def test_batch(client, valid_record):
    r = client.post("/predict/batch", json={"instances": [valid_record, {**valid_record, "customerID": "T-2"}]})
    assert r.status_code == 200 and r.json()["n"] == 2
    assert [p["customerID"] for p in r.json()["predictions"]] == ["T-1", "T-2"]


def test_model_info_and_metrics(client, valid_record):
    client.post("/predict", json=valid_record)
    info = client.get("/model/info").json()
    assert info["ready"] and info["threshold"] > 0
    m = client.get("/metrics").text
    assert "churn_http_requests_total" in m and 'churn_predictions_total{scorer="model"}' in m
