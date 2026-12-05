"""Ingestion, cleaning and leak-free splitting.

Run:  python -m src.data_pipeline
Outputs data/processed/{train,val,test}.csv and data/processed/split_summary.json
"""
from __future__ import annotations

import json
import logging
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.features import engineer_features

log = logging.getLogger("data_pipeline")


def fetch_raw(force: bool = False) -> None:
    """Download the public IBM Telco churn dataset if it is not present."""
    if config.RAW_DATA_PATH.exists() and not force:
        return
    config.RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", config.DATA_URL)
    urllib.request.urlretrieve(config.DATA_URL, config.RAW_DATA_PATH)


def load_raw() -> pd.DataFrame:
    fetch_raw()
    return pd.read_csv(config.RAW_DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Type coercion and target encoding. No statistics are computed here."""
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        out[c] = out[c].str.strip()
    # TotalCharges is stored as text; 11 brand-new customers have a blank value.
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].replace("", pd.NA), errors="coerce")
    out = out.drop_duplicates(subset=config.ID_COL)
    out[config.TARGET_COL] = out[config.TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)
    return out


def split(df: pd.DataFrame):
    """Stratified 70/15/15 train/val/test split.

    The Telco snapshot is cross-sectional (no event timestamp), so a time cutoff
    is not possible; stratifying on the target keeps the 26.5% churn rate identical
    in every partition. Fixed seed => reproducible.
    """
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[config.TARGET_COL], random_state=config.RANDOM_STATE
    )
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val[config.TARGET_COL], random_state=config.RANDOM_STATE
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits():
    """Load the persisted partitions (run ``python -m src.data_pipeline`` first)."""
    parts = []
    for name in ("train", "val", "test"):
        p = config.PROCESSED_DIR / f"{name}.csv"
        if not p.exists():
            run()
        parts.append(pd.read_csv(p))
    return tuple(parts)


def xy(df: pd.DataFrame):
    """Split a partition into model features X (with engineered columns) and target y."""
    X = engineer_features(df.drop(columns=[config.TARGET_COL], errors="ignore"))
    y = df[config.TARGET_COL].to_numpy() if config.TARGET_COL in df else None
    return X, y


def run() -> dict:
    df = clean(load_raw())
    train, val, test = split(df)
    # Guard: partitions must be disjoint on the entity key.
    ids = [set(p[config.ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "ID leakage across splits"

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"n_total": int(len(df)), "n_missing_total_charges": int(df["TotalCharges"].isna().sum())}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(config.PROCESSED_DIR / f"{name}.csv", index=False)
        summary[name] = {"rows": int(len(part)), "churn_rate": round(float(part[config.TARGET_COL].mean()), 4)}
    (config.PROCESSED_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Split summary: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    print(json.dumps(run(), indent=2))
