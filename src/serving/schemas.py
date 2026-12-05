"""Pydantic request/response contracts for the online churn-scoring API.

Validation policy (decided per failure type):
* Structurally malformed input -> HTTP 422 (reject): wrong types, unknown fields
  (typo protection), missing required fields, impossible values (negative tenure),
  empty/oversized batches.
* Recoverable data-quality issues -> score + warning (accept): missing optional
  fields (imputed with training statistics), categories never seen in training
  (one-hot "ignore"), values outside the training range (clipped to train quantiles).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH = 1000

YesNo = Optional[str]


class CustomerFeatures(BaseModel):
    """One subscriber snapshot. Field names match the source system (IBM Telco schema)."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
                "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
                "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85, "TotalCharges": 29.85,
            }
        },
    )

    customerID: Optional[str] = Field(None, max_length=64)

    # --- required: the minimum needed for a meaningful score (and for the heuristic fallback)
    tenure: float = Field(..., ge=0, le=1200, description="Months as a customer")
    MonthlyCharges: float = Field(..., ge=0, le=100_000)
    Contract: str = Field(..., min_length=1, max_length=64)

    # --- optional: imputed from training statistics when absent
    TotalCharges: Optional[float] = Field(None, ge=0, le=10_000_000)
    SeniorCitizen: Optional[Literal[0, 1]] = None
    gender: YesNo = Field(None, max_length=64)
    Partner: YesNo = Field(None, max_length=64)
    Dependents: YesNo = Field(None, max_length=64)
    PhoneService: YesNo = Field(None, max_length=64)
    MultipleLines: YesNo = Field(None, max_length=64)
    InternetService: YesNo = Field(None, max_length=64)
    OnlineSecurity: YesNo = Field(None, max_length=64)
    OnlineBackup: YesNo = Field(None, max_length=64)
    DeviceProtection: YesNo = Field(None, max_length=64)
    TechSupport: YesNo = Field(None, max_length=64)
    StreamingTV: YesNo = Field(None, max_length=64)
    StreamingMovies: YesNo = Field(None, max_length=64)
    PaperlessBilling: YesNo = Field(None, max_length=64)
    PaymentMethod: YesNo = Field(None, max_length=64)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[CustomerFeatures] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    customerID: Optional[str]
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: bool
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    scorer: Literal["model", "fallback_heuristic", "fallback_prior"]
    model_version: str
    degraded: bool
    warnings: list[str] = []


class PredictionResponse(Prediction):
    request_id: str


class BatchResponse(BaseModel):
    request_id: str
    n: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    load_error: Optional[str] = None


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: list | str | None = None
