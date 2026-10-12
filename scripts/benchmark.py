"""Đo độ trễ thật của service AI trên máy sẽ dùng để demo.

Cách dùng (service đang chạy, model đã tải; cần httpx: pip install -r requirements-dev.txt):
    python scripts/benchmark.py --url http://localhost:8000 --key <AI_API_KEY> --runs 10
Không có Python trên máy: chạy trong image của service, xem mục "Đo độ trễ" trong README.

Ngưỡng cần đạt để khớp cấu hình hiện tại của BE:
- /v1/explain-itinerary: dưới 10 giây (AiExplanation__TimeoutSeconds).
- /v1/rank-pois: dưới 5 giây (Personalization:ProviderTimeout, biến môi trường Personalization__ProviderTimeout).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
# Mẫu nhỏ và mẫu cỡ BE (60 ứng viên; lịch trình cả ngày 8 và 12 mục, tạo bằng scripts/make_backend_samples.py).
CASES = [
    ("/v1/rank-pois", ROOT / "samples" / "rank_request.json", 5.0),
    ("/v1/rank-pois", ROOT / "samples" / "rank_request_60.json", 5.0),
    ("/v1/explain-itinerary", ROOT / "samples" / "explain_request.json", 10.0),
    ("/v1/explain-itinerary", ROOT / "samples" / "explain_request_8.json", 10.0),
    ("/v1/explain-itinerary", ROOT / "samples" / "explain_request_12.json", 10.0),
]


def summarize(latencies: list[float], failures: int, cold_start: float | None, limit: float) -> dict:
    """Kết luận cho một endpoint. Chỉ đạt khi không lần nào lỗi, p95 (nearest-rank) và lần đầu đều dưới ngưỡng.

    Lần đầu (nạp model, cache trống) được báo riêng nhưng vẫn tính vào kết luận, vì người dùng đầu tiên gặp đúng nó.
    """
    ordered = sorted(latencies)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else None
    ok = (
        failures == 0
        and p95 is not None
        and p95 < limit
        and cold_start is not None
        and cold_start < limit
    )
    return {
        "ok": ok,
        "p95": p95,
        "median": statistics.median(ordered) if ordered else None,
        "max": ordered[-1] if ordered else None,
        "cold_start": cold_start,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--key", required=True)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, headers={"X-TripMate-Ai-Key": args.key}, timeout=60) as client:
        ready = client.get("/ready")
        print(f"/ready -> {ready.status_code} {ready.text}")
        for path, sample, limit in CASES:
            body = json.loads(sample.read_text(encoding="utf-8"))
            latencies: list[float] = []
            failures = 0
            cold_start: float | None = None
            last = None
            for run in range(args.runs + 1):  # lần 0: khởi động (nạp model, cache trống), báo riêng
                started = time.perf_counter()
                response = client.post(path, json=body)
                elapsed = time.perf_counter() - started
                if response.status_code != 200:
                    failures += 1
                    print(f"  {path} run {run}: HTTP {response.status_code} {response.text[:200]}")
                elif run == 0:
                    cold_start = elapsed
                else:
                    latencies.append(elapsed)
                last = response
            result = summarize(latencies, failures, cold_start, limit)
            verdict = "OK" if result["ok"] else f"KHÔNG ĐẠT (ngưỡng {limit:.0f}s, mọi lần phải thành công)"
            def fmt(value: float | None) -> str:
                return "-" if value is None else f"{value:.2f}s"
            print(
                f"{path} ({sample.name}): lần đầu {fmt(result['cold_start'])}, median {fmt(result['median'])}, "
                f"p95 {fmt(result['p95'])}, max {fmt(result['max'])}, lỗi {failures}/{args.runs + 1} -> {verdict}"
            )
            if last is not None and last.status_code == 200:
                print(json.dumps(last.json(), ensure_ascii=False, indent=2)[:1500])


if __name__ == "__main__":
    main()
