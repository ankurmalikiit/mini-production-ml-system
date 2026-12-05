"""Empirical latency / throughput profiling.

Run:  python -m src.benchmark            (full run, ~1-2 min)
      python -m src.benchmark --quick    (smoke run)

Measures
  A. REST API latency (p50/p95/p99, mean, RPS) via real HTTP against uvicorn:
     sequential, concurrent (8 client threads), /predict/batch (100 rows),
     and the degraded path (FORCE_FALLBACK=1).
  B. In-process single-row latency breakdown (prepare / transform / predict).
  C. Batch CLI throughput (records/sec) for 10k / 100k / 500k rows, 1 vs 2 threads.
Writes reports/benchmark.json and reports/figures/latency_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import load_splits

BENCH_DIR = config.ROOT_DIR / "outputs" / "bench"


def pct(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": int(len(a)), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _start_server(extra_env: dict | None = None, workers: int = 1):
    port = _free_port()
    env = {**os.environ, "ACCESS_LOG": "0", "LOG_LEVEL": "WARNING", **(extra_env or {})}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.serving.app:app", "--host", "127.0.0.1", "--port", str(port),
         "--workers", str(workers), "--log-level", "warning", "--no-access-log"],
        cwd=config.ROOT_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/health", timeout=0.5).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("server did not start")


def _payloads(n: int, seed: int = 0) -> list[dict]:
    _, _, test = load_splits()
    rows = test.drop(columns=[config.TARGET_COL]).sample(n, replace=True, random_state=seed)
    rows = rows.astype(object).where(rows.notna(), None)
    return [{k: v for k, v in r.items()} for r in rows.to_dict(orient="records")]


def _timed_posts(url, payloads):
    lat, srv = [], []
    with httpx.Client(base_url=url, timeout=10) as c:
        for p in payloads:
            t = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - t) * 1000)
            assert r.status_code == 200, r.text
            srv.append(float(r.headers["x-process-time-ms"]))
    return lat, srv


def _api_suite(url, n_seq, n_conc, conc, seed, batch=True) -> dict:
    out = {}
    payloads = _payloads(max(n_seq, n_conc) + 200, seed=seed)
    _timed_posts(url, payloads[:200])  # warm-up
    client_ms, server_ms = _timed_posts(url, payloads[200:200 + n_seq])
    out["sequential_client"] = {**pct(client_ms), "rps": round(n_seq / (sum(client_ms) / 1000), 1)}
    out["sequential_server"] = pct(server_ms)

    chunks = [payloads[200:][i::conc][: n_conc // conc] for i in range(conc)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        lat = [x for res in ex.map(lambda ch: _timed_posts(url, ch)[0], chunks) for x in res]
    out[f"concurrent{conc}_client"] = {**pct(lat), "rps": round(len(lat) / (time.perf_counter() - t0), 1)}

    if batch:
        batch_ms = []
        with httpx.Client(base_url=url, timeout=30) as c:
            for i in range(100):
                start = (i * 37) % (len(payloads) - 100)
                t = time.perf_counter()
                r = c.post("/predict/batch", json={"instances": payloads[start:start + 100]})
                batch_ms.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200, r.text
        out["batch100_client"] = {**pct(batch_ms), "records_per_second": round(100 * 100 / (sum(batch_ms) / 1000), 1)}
    return out


def bench_api(n_seq: int, n_conc: int, conc: int) -> dict:
    """Three server configurations, each in its own uvicorn process (1 worker)."""
    modes = {
        "optimized_fast_path": ({}, True),
        "dataframe_path_before_optimization": ({"DISABLE_FAST_PATH": "1"}, True),
        "degraded_fallback_heuristic": ({"FORCE_FALLBACK": "1"}, False),
    }
    out = {}
    for i, (name, (env, batch)) in enumerate(modes.items()):
        proc, url = _start_server(env)
        try:
            out[name] = _api_suite(url, n_seq, n_conc, conc, seed=i, batch=batch)
            if name == "degraded_fallback_heuristic":
                r = httpx.post(url + "/predict", json=_payloads(1)[0]).json()
                assert r["scorer"] == "fallback_heuristic" and r["degraded"] is True
        finally:
            proc.terminate(); proc.wait()
    return out


def bench_inprocess(n: int) -> dict:
    from src.serving.model_service import ModelService
    svc = ModelService.load()
    rows = [pd.DataFrame([p]) for p in _payloads(n, seed=2)]
    for df in rows[:100]:
        svc.predict_frame(df)
    recs = [df.iloc[0].to_dict() for df in rows]
    fast = []
    for r in recs:
        t = time.perf_counter(); svc.predict_records([r]); fast.append((time.perf_counter() - t) * 1000)
    prep, trans, pred, total = [], [], [], []
    for df in rows:
        t0 = time.perf_counter(); X = svc._prepare(df)
        t1 = time.perf_counter(); Z = svc.preprocessor.transform(X)
        t2 = time.perf_counter(); svc.model.predict_proba(Z)
        t3 = time.perf_counter(); svc.predict_frame(df)
        t4 = time.perf_counter()
        prep.append((t1 - t0) * 1000); trans.append((t2 - t1) * 1000); pred.append((t3 - t2) * 1000); total.append((t4 - t3) * 1000)
    return {"prepare_features": pct(prep), "preprocessor_transform": pct(trans),
            "model_predict_proba": pct(pred), "predict_frame_total_incl_warnings": pct(total),
            "fast_path_predict_records_total": pct(fast)}


def bench_batch(sizes: list[int]) -> list[dict]:
    from src.serving.predict_batch import run
    _, _, test = load_splits()
    base = test.drop(columns=[config.TARGET_COL])
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for n in sizes:
        df = base.sample(n, replace=True, random_state=n).reset_index(drop=True)
        df[config.ID_COL] = [f"SYN-{i:07d}" for i in range(n)]
        inp = BENCH_DIR / f"synthetic_{n}.csv"
        df.to_csv(inp, index=False)
        for threads in (1, 2):
            s = run(str(inp), str(BENCH_DIR / f"scores_{n}_t{threads}.csv"), chunksize=50_000, threads=threads)
            results.append({"rows": n, "threads": threads, "wall_seconds": s["wall_seconds"],
                            "scoring_seconds": s["scoring_seconds"],
                            "records_per_second_end_to_end": s["records_per_second_end_to_end"],
                            "records_per_second_scoring_only": s["records_per_second_scoring_only"]})
        inp.unlink()
    return results


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def plot(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.evaluate import _style
    _style()
    api = res["api"]
    groups = [("optimized_fast_path", "sequential_server", "Server-side\n(sequential)"),
              ("optimized_fast_path", "sequential_client", "Client RTT\n(sequential)"),
              ("optimized_fast_path", "concurrent8_client", "Client RTT\n(8 concurrent)"),
              ("degraded_fallback_heuristic", "sequential_client", "Fallback path\n(sequential)"),
              ("dataframe_path_before_optimization", "sequential_client", "Before optimisation\n(sequential)")]
    x = np.arange(len(groups)); w = 0.26
    colors = {"p50_ms": "#257de0", "p95_ms": "#f47230", "p99_ms": "#00b894"}
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for i, (m, col) in enumerate(colors.items()):
        vals = [api[g][k][m] for g, k, _ in groups]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=col, label=m.replace("_ms", ""))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6, color="#191919")
    ax.set_yscale("log")
    ax.set_xticks(x, [lab for _, _, lab in groups], fontsize=7)
    ax.set(ylabel="Latency (ms, log scale)", title="/predict latency percentiles (1 uvicorn worker)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "latency_percentiles.png"); plt.close(fig)

    b = pd.DataFrame(res["batch"])
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    for t, col in ((1, "#257de0"), (2, "#f47230")):
        d = b[b.threads == t]
        ax.plot(d.rows, d.records_per_second_end_to_end, marker="o", ms=5, lw=2, color=col, label=f"{t} thread(s)")
    ax.set_xscale("log")
    ax.set_ylim(0, b.records_per_second_end_to_end.max() * 1.15)
    ax.set(xlabel="Rows in input file (log scale)", ylabel="Records / second (end-to-end)", title="Batch CLI throughput")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIGURE_DIR / "batch_throughput.png"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n_seq, n_conc, sizes, n_inproc = (2000, 2000, [10_000, 100_000, 500_000], 1000)
    if a.quick:
        n_seq, n_conc, sizes, n_inproc = (200, 200, [10_000], 200)
    res = {
        "environment": {"cpu": _cpu_name(), "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                        "os": platform.platform(), "server": "uvicorn, 1 worker, access log off",
                        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z")},
        "api": bench_api(n_seq, n_conc, conc=8),
        "inprocess_single_row": bench_inprocess(n_inproc),
        "batch": bench_batch(sizes),
    }
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    plot(res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
