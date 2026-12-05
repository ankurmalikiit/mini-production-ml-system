import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def splits():
    from src.data_pipeline import load_splits
    return load_splits()


@pytest.fixture(scope="session")
def svc():
    from src.serving.model_service import ModelService
    s = ModelService.load()
    assert s.ready, "run `python -m src.train` before the tests"
    return s


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from src.serving.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def valid_record():
    return {
        "customerID": "T-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
    }


def records_from(df: pd.DataFrame) -> list[dict]:
    df = df.drop(columns=[config.TARGET_COL], errors="ignore")
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")
