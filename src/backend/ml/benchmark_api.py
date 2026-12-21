"""Load test of the REST API: model load time, latency, throughput and memory usage.

The service must be running (uvicorn or docker compose). Usage:

    python src/backend/ml/benchmark_api.py --url http://localhost:8000 --n 200 --workers 8
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import psutil
from _common import ROOT, load_split

from app.services.predictor import load_predictor


def find_api_process() -> psutil.Process | None:
    """Find the Uvicorn process serving the API.

    Returns:
        The matching process with the largest resident memory (the worker,
        not the reloader), or None if the API is not running locally.
    """
    found = []
    for p in psutil.process_iter(["cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "uvicorn" in cmd and "app.main:app" in cmd:
            found.append(p)
    return max(found, key=lambda p: p.memory_info().rss, default=None)


def measure_load_time(backend: str, model_dir: str) -> float:
    """Measure how long the service takes to load the model at startup.

    Args:
        backend: Model backend, ``"transformer"`` or ``"tfidf"``.
        model_dir: Directory with the trained model.

    Returns:
        Load time in seconds.
    """
    start = time.perf_counter()
    load_predictor(backend, ROOT / model_dir, 256)
    return time.perf_counter() - start


def main() -> None:
    """Run sequential and parallel requests and save ``reports/benchmark.json``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backend", default="transformer")
    ap.add_argument("--model-dir", default="models/mbert")
    args = ap.parse_args()
    load_s = measure_load_time(args.backend, args.model_dir)

    texts = load_split("test")["text"].tolist()
    payloads = [{"body": texts[i % len(texts)]} for i in range(args.n)]
    url = f"{args.url}/v1/tickets/classify"
    with httpx.Client(timeout=30) as c:
        c.post(url, json=payloads[0])  # warm-up
        lat = []
        for p in payloads:
            s = time.perf_counter()
            r = c.post(url, json=p)
            r.raise_for_status()
            lat.append((time.perf_counter() - s) * 1000)

    def one(p):
        """Send one request from a worker thread.

        Args:
            p: Request payload.

        Returns:
            HTTP status code.
        """
        with httpx.Client(timeout=30) as c2:
            return c2.post(url, json=p).status_code

    s = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as ex:
        codes = list(ex.map(one, payloads))
    par_s = time.perf_counter() - s

    proc = find_api_process()
    res = {
        "load_s": round(load_s, 1),
        "n": args.n,
        "p50_ms": round(float(np.percentile(lat, 50)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "mean_ms": round(float(np.mean(lat)), 1),
        "rps_sequential": round(args.n / (sum(lat) / 1000), 1),
        "rps_parallel": round(args.n / par_s, 1),
        "parallel_errors": sum(c != 200 for c in codes),
        "rss_mb": round(proc.memory_info().rss / 2**20, 0) if proc else None,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (ROOT / "reports" / "benchmark.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
