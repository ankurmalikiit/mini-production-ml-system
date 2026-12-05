"""Inference core shared by the REST API and the batch CLI.

Keeping one scoring code path for both online and batch serving removes a whole
class of training/serving-skew bugs. Responsibilities:

1. Load serialized artifacts (preprocessor, model, metadata) once.
2. Coerce raw input -> engineered features -> transform (never fit) -> score.
3. Attach data-quality warnings (missing, unseen category, out-of-range).
4. Degrade gracefully: model failure -> heuristic rules -> training prior.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import engineer_features, heuristic_churn_score
from src.serving.fast_path import FastRowEncoder, heuristic_points

log = logging.getLogger("model_service")

SCORER_MODEL = "model"
SCORER_HEURISTIC = "fallback_heuristic"
SCORER_PRIOR = "fallback_prior"
FAST_PATH_MAX_RECORDS = 256  # above this the vectorised DataFrame path is faster


@dataclass
class ModelService:
    preprocessor: object | None
    model: object | None
    metadata: dict
    load_error: str | None = None
    loaded_at: float = field(default_factory=time.time)
    fast: FastRowEncoder | None = None
    booster: object | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifact_dir: str | Path | None = None) -> "ModelService":
        d = Path(artifact_dir or config.ARTIFACT_DIR)
        meta = {}
        try:
            meta = json.loads((d / "model_metadata.json").read_text())
            pre = joblib.load(d / "preprocessor.joblib")
            model = joblib.load(d / "model.joblib")
            # Smoke-test the artifacts with a median-valued row before declaring ready.
            svc = cls(pre, model, meta)
            svc._score_model(svc._prepare(pd.DataFrame([{}])))
            try:
                if os.getenv("DISABLE_FAST_PATH", "0") == "1":
                    raise RuntimeError("DISABLE_FAST_PATH=1")
                svc.fast = FastRowEncoder(pre, meta)
                svc.booster = model.booster_
            except Exception:  # noqa: BLE001 — fast path is an optimisation, never a dependency
                log.exception("fast path unavailable; using DataFrame path for all requests")
            log.info("Loaded model %s v%s from %s", meta.get("model_name"), meta.get("model_version"), d)
            return svc
        except Exception as exc:  # noqa: BLE001 — any load failure => degraded mode, never crash
            log.exception("Artifact load failed; starting in DEGRADED (fallback) mode")
            return cls(None, None, meta, load_error=f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ properties
    @property
    def ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    @property
    def version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    @property
    def prior(self) -> float:
        return float(self.metadata.get("train_prior_churn_rate", 0.265))

    # ------------------------------------------------------------------ internals
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align columns to the input contract and coerce types (no fitting!)."""
        X = df.reindex(columns=config.MODEL_INPUT_COLUMNS)
        for c in config.RAW_NUMERIC + config.BINARY_NUMERIC:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
            X.loc[X[c] < 0, c] = np.nan  # negative tenure/charges are impossible -> treat as missing
        for c in config.CATEGORICAL:
            X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
            X[c] = X[c].map(lambda v: (v.strip() or np.nan) if isinstance(v, str) else v)
        return engineer_features(X)

    def _score_model(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.preprocessor.transform(X)
        p = self.model.predict_proba(Z)[:, 1]
        if not np.all(np.isfinite(p)):
            raise ValueError("non-finite model output")
        return p

    def _warnings(self, raw: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
        """Vectorised per-row data-quality flags (semicolon-separated)."""
        w = pd.Series("", index=X.index, dtype=object)
        vocab = self.metadata.get("category_vocab", {})
        ranges = self.metadata.get("numeric_ranges", {})
        aligned = raw.reindex(columns=config.MODEL_INPUT_COLUMNS)
        missing = {c: (aligned[c].isna() | aligned[c].astype(str).str.strip().eq("")).to_numpy()
                   for c in config.MODEL_INPUT_COLUMNS}
        for c in config.MODEL_INPUT_COLUMNS:
            w = w + np.where(missing[c], f"missing:{c};", "")
        for c in config.CATEGORICAL:
            if c in vocab:
                unseen = X[c].notna() & ~X[c].isin(vocab[c])
                w = w + np.where(unseen, f"unseen_category:{c};", "")
        for c, r in ranges.items():
            v = X[c]
            w = w + np.where((v > r["max"]) | (v < r["min"]), f"out_of_range:{c};", "")
            # value present but not parseable / negative (it was imputed)
            w = w + np.where(~missing[c] & X[c].isna().to_numpy(), f"invalid_value:{c};", "")
        return w.str.rstrip(";")

    # ------------------------------------------------------------------ public API
    def predict_frame(self, df: pd.DataFrame, with_warnings: bool = True) -> pd.DataFrame:
        """Score a DataFrame of raw records. Never raises for bad data."""
        raw = df.reset_index(drop=True)
        X = self._prepare(raw)
        scorer = SCORER_MODEL
        force_fallback = os.getenv("FORCE_FALLBACK", "0") == "1"
        try:
            if force_fallback or not self.ready:
                raise RuntimeError("model unavailable" if not force_fallback else "FORCE_FALLBACK=1")
            proba = self._score_model(X)
        except Exception as exc:  # noqa: BLE001
            log.warning("Model scoring failed (%s); using heuristic fallback", exc)
            try:
                # Heuristic score is on a 0..1 rule scale; map onto the model's threshold
                # so that ">= 4 of 6 risk points" is predicted as churn.
                proba = heuristic_churn_score(X)
                scorer = SCORER_HEURISTIC
            except Exception:  # noqa: BLE001
                proba = np.full(len(X), self.prior)
                scorer = SCORER_PRIOR

        thr = self.threshold if scorer == SCORER_MODEL else (4.0 / 6.0 if scorer == SCORER_HEURISTIC else 1.1)
        out = pd.DataFrame({
            "churn_probability": np.round(proba, 6),
            "churn_prediction": proba >= thr,
            "risk_band": np.select([proba >= thr, proba >= thr / 2], ["high", "medium"], "low"),
            "scorer": scorer,
            "model_version": self.version if scorer == SCORER_MODEL else f"{self.version}+{scorer}",
        })
        if with_warnings:
            out["warnings"] = self._warnings(raw, X).to_numpy()
        return out

    def predict_records(self, records: list[dict]) -> list[dict]:
        """Low-latency path for small online requests (API). Same semantics as
        predict_frame; uses the compiled encoder when available."""
        force_fallback = os.getenv("FORCE_FALLBACK", "0") == "1"
        if self.fast is None or len(records) > FAST_PATH_MAX_RECORDS:
            res = self.predict_frame(pd.DataFrame(records))
            return [
                {**r, "warnings": [w for w in r["warnings"].split(";") if w]}
                for r in res.to_dict(orient="records")
            ]
        out = []
        for rec in records:
            X, warns = self.fast.encode(rec)
            scorer, thr = SCORER_MODEL, self.threshold
            try:
                if force_fallback:
                    raise RuntimeError("FORCE_FALLBACK=1")
                p = float(self.booster.predict(X)[0])
                if not math.isfinite(p):
                    raise ValueError("non-finite model output")
            except Exception as exc:  # noqa: BLE001
                log.warning("Model scoring failed (%s); using heuristic fallback", exc)
                p, scorer, thr = heuristic_points(rec), SCORER_HEURISTIC, 4.0 / 6.0
            out.append({
                "churn_probability": round(p, 6),
                "churn_prediction": p >= thr,
                "risk_band": "high" if p >= thr else ("medium" if p >= thr / 2 else "low"),
                "scorer": scorer,
                "model_version": self.version if scorer == SCORER_MODEL else f"{self.version}+{scorer}",
                "warnings": warns,
            })
        return out

    def info(self) -> dict:
        m = self.metadata
        return {
            "model_name": m.get("model_name"),
            "model_version": self.version,
            "ready": self.ready,
            "load_error": self.load_error,
            "threshold": self.threshold,
            "threshold_policy": m.get("threshold_policy"),
            "algorithm": m.get("algorithm"),
            "trained_at_utc": m.get("trained_at_utc"),
            "input_columns": m.get("input_columns"),
            "validation_pr_auc": m.get("validation_metrics", {}).get("lgbm_weighted", {}).get("pr_auc"),
            "lineage": m.get("lineage"),
        }
