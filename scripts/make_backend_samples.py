"""Tạo mẫu cỡ BE cho scripts/benchmark.py: samples/rank_request_60.json, explain_request_8.json, explain_request_12.json.

BE gửi tới /v1/rank-pois tối đa 60 ứng viên (PersonalizationRankingOptions.MaxProviderCandidates) và tới
/v1/explain-itinerary cả lịch trình trong ngày (AvailableMinutes tối đa 720). Mẫu cũ (15 ứng viên, 3 mục) quá nhỏ để đo
độ trễ thật, nên script này dựng mẫu lớn từ danh mục POI Đà Nẵng của training/llm, theo đúng luật xếp lịch của
training/llm/generate_inputs.py (đệm 10 phút, nghỉ 30 phút, giờ mở cửa), cố định theo seed.

Cách dùng (sau khi đổi danh mục POI hoặc luật xếp lịch; test kiểm tra mẫu trong repo khớp với script):
    python scripts/make_backend_samples.py
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.llm import generate_inputs as gi  # noqa: E402

SAMPLES = ROOT / "samples"
CITY = "Đà Nẵng"
SEED = 2026
RANK_CANDIDATES = 60
EXPLAIN_SIZES = (8, 12)
DAY_START = 7 * 60  # 07:00 giờ Việt Nam
DAY_MINUTES = 720
PREFERENCES = ["Bãi biển", "Ẩm thực", "Văn hóa"]


class _FullDayTrip(gi._Trip):
    """Một ngày 720 phút ở Đà Nẵng, nghỉ thường xuyên, chặng đi ngắn trong nội thành, số điểm tham quan cho trước."""

    candidate_pool = 60

    def __init__(self, rng: random.Random, catalog: list[dict[str, Any]], visits: int) -> None:
        super().__init__(rng, catalog, cities={CITY})
        self.start = DAY_START
        self.available = DAY_MINUTES
        self.end_limit = DAY_START + DAY_MINUTES
        self.rest_preference = "Frequent"
        self._visits = visits

    def target_visits(self) -> int:
        return self._visits

    def travel(self) -> int:
        return self.rng.randint(5, 15)


def _preference_tokens() -> list[str]:
    # Như ItineraryExplanationInput: chuẩn hóa, bỏ trùng, sắp xếp ordinal.
    return sorted({gi.normalize_preference_token(value) for value in PREFERENCES})


def rank_request(catalog: list[dict[str, Any]]) -> dict[str, Any]:
    pool = [poi for poi in catalog if poi["city"] == CITY and poi["group"] != "rest"]
    picked = gi._weighted_sample(random.Random(SEED), pool, RANK_CANDIDATES)
    return {
        "preferenceTokens": _preference_tokens(),
        "candidates": [
            {"poiId": poi["id"], "name": poi["name"], "categoryName": poi["categoryName"], "tagNames": poi["tagNames"]}
            for poi in picked
        ],
    }


def explain_request(catalog: list[dict[str, Any]], size: int) -> dict[str, Any]:
    """Lịch trình đầu tiên (theo seed, rồi số điểm tham quan) có đúng `size` mục và ít nhất một mục nghỉ."""
    for seed in range(SEED, SEED + 500):
        for visits in range(size, 0, -1):
            trip = _FullDayTrip(random.Random(seed), catalog, visits)
            items = trip.build()
            if items and len(items) == size and any(item["kind"] == "rest" for item in items):
                return {
                    "items": items,
                    "context": {
                        "preferenceTokens": _preference_tokens(),
                        "startAtUtc": gi._iso(trip.start),
                        "timeZoneId": gi.TIME_ZONE_ID,
                        "totalDurationMinutes": math.ceil(trip.final_arrival - trip.start),
                    },
                }
    raise RuntimeError(f"no {size}-item itinerary fits in {DAY_MINUTES} minutes")


def build_samples() -> dict[str, dict[str, Any]]:
    catalog = gi.load_all_catalogs()
    samples = {"rank_request_60.json": rank_request(catalog)}
    for size in EXPLAIN_SIZES:
        samples[f"explain_request_{size}.json"] = explain_request(catalog, size)
    return samples


def main() -> None:
    for name, body in build_samples().items():
        (SAMPLES / name).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"samples/{name}")


if __name__ == "__main__":
    main()
