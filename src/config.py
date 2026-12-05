"""Central configuration: paths, feature definitions and business constants.

Everything that both training and serving must agree on lives here, so the two
code paths can never silently diverge (a classic source of training/serving skew).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT_DIR / "artifacts"))
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# --------------------------------------------------------------------------- schema
ID_COL = "customerID"
TARGET_COL = "Churn"

RAW_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC = ["SeniorCitizen"]  # already 0/1 in source data
CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
# Row-wise (stateless) engineered features — safe to compute before splitting.
ENGINEERED_NUMERIC = ["avg_charge_per_month", "num_services", "charge_gap"]

NUMERIC_FEATURES = RAW_NUMERIC + BINARY_NUMERIC + ENGINEERED_NUMERIC
MODEL_INPUT_COLUMNS = RAW_NUMERIC + BINARY_NUMERIC + CATEGORICAL  # what a client sends

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# --------------------------------------------------------------------------- split
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the full data set

# --------------------------------------------------------------------------- business
# Cost model used for threshold selection. A missed churner (FN) loses roughly
# five months of margin; a false alarm (FP) costs one retention offer.
COST_FN = 5.0
COST_FP = 1.0
TARGET_PRECISION = 0.60  # operating point reported as Recall@Precision>=0.60

MODEL_NAME = "churn-lgbm"
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

# --------------------------------------------------------------------------- monitoring
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_PVALUE_ALERT = 0.01
