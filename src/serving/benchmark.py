"""Latency / throughput / RSS benchmark against a running API.

Usage: python -m src.serving.benchmark --pid <uvicorn pid> [--n 100] [--url http://127.0.0.1:8000]
   or: python -m src.serving.benchmark --spawn   (starts uvicorn itself, calls each endpoint once,
       benchmarks, then stops the server)
Sequential requests per endpoint (after 3 warm-up calls); RSS sampled from `ps` of the server pid.
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time

import httpx

CASES = {
    "health": ("GET", "/health", None),
    "extract": ("POST", "/extract", {"text": "Chop the onion and saute in olive oil with garlic."}),
    "substitute": ("POST", "/substitute", {"ingredient": "butter", "k": 5}),
    "retrieve": ("POST", "/retrieve", {"ingredients": ["chicken", "garlic", "lemon"], "k": 5}),
}


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout
    return int(out.strip() or 0) / 1024


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int)
    ap.add_argument("--spawn", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    if a.spawn:
        return spawn_and_run(a)
    if not a.pid:
        ap.error("--pid or --spawn required")
    run(a)


def spawn_and_run(a) -> None:
    port = a.url.rsplit(":", 1)[1]
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.api:app", "--port", port,
                            "--log-level", "warning"])
    try:
        for _ in range(60):
            try:
                httpx.get(a.url + "/health", timeout=2)
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        a.pid = srv.pid
        with httpx.Client(base_url=a.url, timeout=300) as c:
            for name, (m, path, body) in CASES.items():
                r = c.request(m, path, json=body)
                print(name, r.status_code, r.text[:160])
        run(a)
    finally:
        srv.terminate()
        srv.wait(30)


def run(a) -> None:
    peak = rss_mb(a.pid)
    print(f"{'endpoint':<11}{'p50 ms':>9}{'p95 ms':>9}{'req/s':>9}")
    with httpx.Client(base_url=a.url, timeout=120) as c:
        for name, (m, path, body) in CASES.items():
            for _ in range(3):
                c.request(m, path, json=body).raise_for_status()
            lat = []
            t0 = time.perf_counter()
            for _ in range(a.n):
                t = time.perf_counter()
                c.request(m, path, json=body).raise_for_status()
                lat.append((time.perf_counter() - t) * 1000)
                peak = max(peak, rss_mb(a.pid))
            wall = time.perf_counter() - t0
            q = statistics.quantiles(lat, n=100)
            print(f"{name:<11}{statistics.median(lat):>9.1f}{q[94]:>9.1f}{a.n / wall:>9.1f}")
    print(f"peak server RSS: {peak:.0f} MB")


if __name__ == "__main__":
    main()
