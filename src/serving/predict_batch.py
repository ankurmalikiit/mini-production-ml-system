"""Production-style batch scoring CLI.

Example:
    python -m src.serving.predict_batch --input data/processed/test.csv \
        --output outputs/test_scores.csv --chunksize 50000

* Reads the input in chunks (bounded memory), scores each chunk vectorised.
* Keeps the record ID on every output row; never drops a row silently.
* Logs structured status lines and a final JSON run summary.
Exit codes: 0 success, 1 bad input (file/columns), 3 run completed in degraded (fallback) mode.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from src import config
from src.serving.model_service import SCORER_MODEL, ModelService

log = logging.getLogger("predict_batch")
REQUIRED = ["tenure", "MonthlyCharges", "Contract"]


def run(input_path: str, output_path: str, chunksize: int = 50_000, id_col: str = config.ID_COL,
        threads: int = 1, artifact_dir: str | None = None) -> dict:
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"input not found: {src_path}")
    svc = ModelService.load(artifact_dir)
    if svc.ready and threads > 1:
        svc.model.set_params(n_jobs=threads)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".partial")  # atomic publish at the end

    t0 = time.perf_counter()
    stats = {"rows": 0, "chunks": 0, "rows_fallback": 0, "rows_with_warnings": 0, "predicted_churn": 0}
    score_seconds = 0.0
    first = True
    for chunk in pd.read_csv(src_path, chunksize=chunksize, dtype={id_col: str}, low_memory=False):
        if first:
            missing = [c for c in REQUIRED if c not in chunk.columns]
            if missing:
                raise ValueError(f"input is missing required columns: {missing}")
            if id_col not in chunk.columns:
                log.warning("id column %r absent; using row number as record id", id_col)
        ids = chunk[id_col] if id_col in chunk.columns else pd.Series(range(stats["rows"], stats["rows"] + len(chunk)))
        ts = time.perf_counter()
        res = svc.predict_frame(chunk)
        score_seconds += time.perf_counter() - ts
        res.insert(0, id_col, ids.to_numpy())
        res.to_csv(tmp_path, mode="w" if first else "a", header=first, index=False)
        first = False
        stats["rows"] += len(res)
        stats["chunks"] += 1
        stats["rows_fallback"] += int((res["scorer"] != SCORER_MODEL).sum())
        stats["rows_with_warnings"] += int((res["warnings"] != "").sum())
        stats["predicted_churn"] += int(res["churn_prediction"].sum())
        log.info(json.dumps({"event": "chunk_scored", "chunk": stats["chunks"], "rows_total": stats["rows"]}))

    if first:  # empty file
        pd.DataFrame(columns=[id_col, "churn_probability", "churn_prediction"]).to_csv(tmp_path, index=False)
    tmp_path.replace(out_path)
    wall = time.perf_counter() - t0
    summary = {
        **stats,
        "input": str(src_path), "output": str(out_path), "model_version": svc.version,
        "threshold": svc.threshold, "degraded": stats["rows_fallback"] > 0,
        "wall_seconds": round(wall, 3), "scoring_seconds": round(score_seconds, 3),
        "records_per_second_end_to_end": round(stats["rows"] / wall, 1) if wall else None,
        "records_per_second_scoring_only": round(stats["rows"] / score_seconds, 1) if score_seconds else None,
    }
    log.info(json.dumps({"event": "run_complete", **summary}))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunksize", type=int, default=50_000)
    ap.add_argument("--id-col", default=config.ID_COL)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--artifact-dir", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        s = run(args.input, args.output, args.chunksize, args.id_col, args.threads, args.artifact_dir)
    except (FileNotFoundError, ValueError) as exc:
        log.error(json.dumps({"event": "run_failed", "error": str(exc)}))
        return 1
    print(json.dumps(s, indent=2))
    return 3 if s["degraded"] else 0


if __name__ == "__main__":
    sys.exit(main())
