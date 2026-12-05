"""Edge-case / robustness evaluation of the inference system.

Run:  python -m src.robustness
Exercises the real FastAPI app in-process (TestClient) and the batch CLI with
missing values, unseen categories, extreme outliers, malformed payloads, a
simulated model failure and corrupted artifacts. Writes reports/robustness.json.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src import config
from src.serving import predict_batch

VALID = {
    "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
    "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def _case(client, name, category, body=None, raw=None, path="/predict", headers=None):
    if raw is not None:
        r = client.post(path, content=raw, headers=headers or {"content-type": "application/json"})
    else:
        r = client.post(path, json=body)
    j = r.json()
    res = {"case": name, "category": category, "http_status": r.status_code}
    if r.status_code == 200 and "churn_probability" in j:
        res.update(probability=j["churn_probability"], scorer=j["scorer"], degraded=j["degraded"],
                   warnings=sorted({w.split(":")[0] for w in j["warnings"]}))
    elif r.status_code == 200:
        res.update(n=j.get("n"))
    else:
        res["error"] = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['type']}" for e in j.get("detail", []))[:120]
    return res


def api_cases() -> list[dict]:
    from src.serving.app import app
    out = []
    with TestClient(app) as c:
        out.append(_case(c, "Valid complete record", "baseline", VALID))
        minimal = {k: VALID[k] for k in ("tenure", "MonthlyCharges", "Contract")}
        out.append(_case(c, "Only the 3 required fields", "missing values", minimal))
        out.append(_case(c, "TotalCharges null (new customer)", "missing values", {**VALID, "TotalCharges": None}))
        out.append(_case(c, "Blank-string categorical", "missing values", {**VALID, "PaymentMethod": "  "}))
        out.append(_case(c, "Unseen Contract 'Three year'", "unseen category", {**VALID, "Contract": "Three year"}))
        out.append(_case(c, "Unseen PaymentMethod 'UPI autopay'", "unseen category", {**VALID, "PaymentMethod": "UPI autopay"}))
        hi = _case(c, "MonthlyCharges=99,999 (unit bug)", "extreme outlier", {**VALID, "MonthlyCharges": 99_999})
        meta = json.loads((config.ARTIFACT_DIR / "model_metadata.json").read_text())
        mx = meta["numeric_ranges"]["MonthlyCharges"]["max"]
        cap = _case(c, f"MonthlyCharges at training max ({mx})", "extreme outlier", {**VALID, "MonthlyCharges": mx})
        out += [hi, cap]
        out.append(_case(c, "tenure=1200 months", "extreme outlier", {**VALID, "tenure": 1200, "TotalCharges": 35000}))
        out.append(_case(c, "Negative tenure", "malformed", {**VALID, "tenure": -3}))
        out.append(_case(c, "String in numeric field", "malformed", {**VALID, "MonthlyCharges": "abc"}))
        out.append(_case(c, "Missing required field (Contract)", "malformed", {k: v for k, v in VALID.items() if k != "Contract"}))
        out.append(_case(c, "Unknown field (typo 'tenur')", "malformed", {**VALID, "tenur": 5}))
        out.append(_case(c, "SeniorCitizen=2", "malformed", {**VALID, "SeniorCitizen": 2}))
        out.append(_case(c, "Truncated JSON", "malformed", raw=b'{"tenure": 5, "Monthly'))
        out.append(_case(c, "Empty body", "malformed", raw=b""))
        out.append(_case(c, "JSON array instead of object", "malformed", raw=b"[1,2,3]"))
        out.append(_case(c, "Batch of 1,001 records", "malformed", {"instances": [VALID] * 1001}, path="/predict/batch"))
        out.append(_case(c, "Empty batch", "malformed", {"instances": []}, path="/predict/batch"))

        os.environ["FORCE_FALLBACK"] = "1"
        try:
            out.append(_case(c, "Model scoring raises (FORCE_FALLBACK)", "model failure", VALID))
        finally:
            os.environ.pop("FORCE_FALLBACK")

    # Corrupted artifacts: service must still start, report degraded, and serve fallback scores.
    tmp = Path(tempfile.mkdtemp())
    try:
        for f in config.ARTIFACT_DIR.iterdir():
            shutil.copy(f, tmp / f.name)
        (tmp / "model.joblib").write_bytes(b"this is not a pickle")
        os.environ["ARTIFACT_DIR"] = str(tmp)
        with TestClient(app) as c:
            h = c.get("/health").json()
            rd = c.get("/ready").status_code
            r = _case(c, "Corrupted model.joblib at startup", "model failure", VALID)
            r["health_status"], r["ready_http"] = h["status"], rd
            out.append(r)
    finally:
        os.environ.pop("ARTIFACT_DIR", None)
        shutil.rmtree(tmp)
    return out


def batch_cases() -> list[dict]:
    tmp = Path(tempfile.mkdtemp())
    out = []
    try:
        df = pd.read_csv(config.PROCESSED_DIR / "test.csv").head(200).drop(columns=[config.TARGET_COL])
        df = df.astype(object)
        df.loc[0, "tenure"] = "twelve"
        df.loc[1, "MonthlyCharges"] = -40
        df.loc[2, "Contract"] = "Three year"
        df.loc[3, ["gender", "Partner", "TotalCharges"]] = None
        df.loc[4, "MonthlyCharges"] = 1e9
        df.to_csv(tmp / "dirty.csv", index=False)
        s = predict_batch.run(str(tmp / "dirty.csv"), str(tmp / "out.csv"))
        res = pd.read_csv(tmp / "out.csv", keep_default_na=False)
        out.append({"case": "Batch file with 5 corrupted rows / 200", "category": "batch",
                    "rows_in": 200, "rows_out": s["rows"], "rows_with_warnings": s["rows_with_warnings"],
                    "ids_preserved": bool((res[config.ID_COL] == df[config.ID_COL]).all()),
                    "first_5_warnings": res["warnings"].head(5).tolist()})
        df.drop(columns=["Contract"]).to_csv(tmp / "nocontract.csv", index=False)
        code = predict_batch.main(["--input", str(tmp / "nocontract.csv"), "--output", str(tmp / "o2.csv")])
        out.append({"case": "Batch file missing required column", "category": "batch", "exit_code": code,
                    "output_written": (tmp / "o2.csv").exists()})
        code = predict_batch.main(["--input", str(tmp / "nope.csv"), "--output", str(tmp / "o3.csv")])
        out.append({"case": "Batch input file not found", "category": "batch", "exit_code": code})
    finally:
        shutil.rmtree(tmp)
    return out


def main():
    res = {"api": api_cases(), "batch": batch_cases()}
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "robustness.json").write_text(json.dumps(res, indent=2))
    for r in res["api"]:
        print(f"{r['http_status']}  {r['case']:<42} {r.get('scorer', ''):<20} {r.get('probability', '')} {r.get('warnings', r.get('error', ''))}")
    for r in res["batch"]:
        print(r)


if __name__ == "__main__":
    main()
