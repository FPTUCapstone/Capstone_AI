"""Đo độ trễ 2 endpoint với dữ liệu mẫu.

    python scripts/benchmark.py --base-url http://localhost:8000 --key <AI_API_KEY> --runs 5

Mục tiêu: giải thích < 10 giây, xếp hạng < 5 giây (lần đầu chậm hơn vì cache embedding trống).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"/v1/rank-pois": 5.0, "/v1/explain-itinerary": 10.0}
SAMPLES = {"/v1/rank-pois": "rank_request.json", "/v1/explain-itinerary": "explain_request.json"}


def bench(client: httpx.Client, path: str, runs: int) -> bool:
    body = json.loads((ROOT / "samples" / SAMPLES[path]).read_text(encoding="utf-8"))
    times: list[float] = []
    for i in range(runs):
        t0 = time.perf_counter()
        resp = client.post(path, json=body)
        elapsed = time.perf_counter() - t0
        if resp.status_code != 200:
            print(f"{path} run {i + 1}: HTTP {resp.status_code} {resp.text[:200]}")
            return False
        times.append(elapsed)
    target = TARGETS[path]
    median = statistics.median(times)
    ok = median < target
    print(
        f"{path}: first={times[0]:.2f}s median={median:.2f}s max={max(times):.2f}s "
        f"target<{target:.0f}s -> {'OK' if ok else 'SLOW'}"
    )
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--key", required=True)
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()

    with httpx.Client(
        base_url=args.base_url, headers={"X-TripMate-Ai-Key": args.key}, timeout=120
    ) as client:
        results = [bench(client, path, args.runs) for path in TARGETS]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
