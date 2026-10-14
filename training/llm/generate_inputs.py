"""Tạo đầu vào giải thích lịch trình giống hệt dữ liệu BE gửi tới /v1/explain-itinerary.

Mô phỏng ItineraryExplanationInput.Create và ItineraryScheduleEvaluator của Capstone_BE:
- giờ đến = giờ rời điểm trước + thời gian di chuyển + 10 phút đệm (TransitionBufferMinutes); đến sớm thì chờ mở cửa;
- về đích thêm 15 phút đệm (FinalReturnBufferMinutes); tổng thời gian không vượt quỹ thời gian của chuyến;
- nghỉ: Auto một lần sau 150 phút tham quan liên tục (chỉ khi có từ 300 phút), Frequent sau mỗi 120 phút;
  nghỉ 30 phút, tại một điểm nghỉ hợp lệ ("Suggested rest stop") hoặc nghỉ tự do không gắn POI ("Free/rest time");
- lý do xếp lịch: "Mandatory location" / "Suggested nearby location";
- tag và sở thích chuẩn hóa như TravelerPreferenceScoring.NormalizePreferenceToken (bỏ dấu, chữ thường, giữ chữ đ).

Đây chỉ là dữ liệu để huấn luyện và đánh giá model, không dùng cho nghiệp vụ.

Cách dùng:
    python training/llm/generate_inputs.py --count 50 --seed 2026 --prefix eval --output training/llm/work/eval_inputs.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_CATALOG = Path(__file__).resolve().parent / "poi_catalog.json"

TIME_ZONE_ID = "Asia/Ho_Chi_Minh"
UTC_OFFSET = timedelta(hours=7)
TRIP_DATE = datetime(2026, 10, 20)  # Thứ Ba, giống ngày dùng trong test của BE.
TRANSITION_BUFFER_MINUTES = 10
FINAL_RETURN_BUFFER_MINUTES = 15
REST_MINUTES = 30
AUTO_REST_THRESHOLD = 150
FREQUENT_REST_THRESHOLD = 120

MANDATORY_REASON = "Mandatory location"
SUGGESTED_REASON = "Suggested nearby location"
REST_STOP_REASON = "Suggested rest stop"
FREE_TIME_REASON = "Free/rest time"


def load_catalog(path: Path = DEFAULT_CATALOG) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["pois"]


def load_all_catalogs() -> list[dict[str, Any]]:
    """Mọi danh mục trong thư mục này (tự soạn và OpenStreetMap), dùng khi kiểm tra câu có nhắc POI khác không."""
    return [poi for path in sorted(DEFAULT_CATALOG.parent.glob("poi_catalog*.json")) for poi in load_catalog(path)]


def normalize_preference_token(value: str) -> str:
    """Giống TravelerPreferenceScoring.NormalizePreferenceToken của BE."""
    decomposed = unicodedata.normalize("NFD", value.strip())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


def normalize_tags(tags: list[str]) -> list[str]:
    """Giống ItineraryExplanationInput.NormalizeTags của BE: bỏ rỗng, bỏ trùng theo dạng chuẩn hóa, sắp xếp."""
    seen: dict[str, str] = {}
    for tag in tags:
        if tag and tag.strip():
            seen.setdefault(normalize_preference_token(tag), tag.strip())
    return [seen[key] for key in sorted(seen)]


def _is_rest_qualified(poi: dict[str, Any]) -> bool:
    """Giống ItineraryScheduleEvaluator.IsRestCategory của BE."""
    category = normalize_preference_token(poi["categoryName"])
    if category in {"cafe", "coffee shop", "restaurant", "rest area", "rest stop"}:
        return True
    return bool(poi["hasShelter"]) and category in {"beach", "natural attraction", "park", "theme park", "water park"}


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _iso(local_minutes: int) -> str:
    local = TRIP_DATE + timedelta(minutes=local_minutes)
    utc = (local - UTC_OFFSET).replace(tzinfo=timezone.utc)
    return utc.isoformat()


# Mỗi chuyến nằm gọn trong một điểm đến; Đà Nẵng và Hội An gần nhau nên có thể ghép trong một ngày.
DESTINATIONS: list[tuple[set[str], int]] = [
    ({"Đà Nẵng"}, 4),
    ({"Huế"}, 3),
    ({"Hội An"}, 3),
    ({"Đà Nẵng", "Hội An"}, 1),
]


HOLDOUT_MODES = ("include", "exclude", "only")
FOOD_FAMILIES = {"food", "cafe", "nightlife"}
MAX_FOOD_VISITS = 2


def _eligible(poi: dict[str, Any], holdout: str) -> bool:
    """holdout: "include" dùng mọi POI; "exclude" bỏ POI để dành cho đánh giá; "only" chỉ dùng POI đó."""
    held = bool(poi.get("holdout"))
    return {"include": True, "exclude": not held, "only": held}[holdout]


def _weighted_sample(rng: random.Random, pois: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Chọn không lặp theo trọng số visitWeight (mặc định 1), cố định theo seed (Efraimidis–Spirakis)."""
    keyed = [(rng.random() ** (1.0 / max(float(poi.get("visitWeight", 1.0)), 1e-6)), index) for index, poi in enumerate(pois)]
    keyed.sort(reverse=True)
    return [pois[index] for _, index in keyed[:count]]


class _Trip:
    # Lớp con (scripts/make_backend_samples.py) đổi hai giá trị này để dựng lịch trình cả ngày cỡ BE.
    candidate_pool = 12

    def __init__(
        self,
        rng: random.Random,
        catalog: list[dict[str, Any]],
        holdout: str = "include",
        cities: set[str] | None = None,
    ) -> None:
        self.rng = rng
        pool = [poi for poi in catalog if _eligible(poi, holdout)]
        options = [
            (group, weight)
            for group, weight in DESTINATIONS
            if (cities is None or group <= cities)
            and any(poi["city"] in group and poi["group"] != "rest" for poi in pool)
        ]
        if not options:
            raise ValueError(f"no POI is available for holdout mode {holdout!r}")
        cities = rng.choices([group for group, _ in options], weights=[weight for _, weight in options])[0]
        in_destination = [poi for poi in pool if poi["city"] in cities]
        self.visits = [poi for poi in in_destination if poi["group"] != "rest"]
        self.rest_stops = [poi for poi in in_destination if _is_rest_qualified(poi)]
        self.used_ids: set[int] = set()
        self.food_visits = 0
        self.start = rng.choice(range(7 * 60, 14 * 60 + 1, 15))
        self.available = rng.choice(range(180, 601, 30))
        self.rest_preference = rng.choices(["None", "Auto", "Frequent"], weights=[3, 4, 3])[0]
        self.end_limit = self.start + self.available
        self.items: list[dict[str, Any]] = []
        self.travel_to_next: list[int] = []

    def target_visits(self) -> int:
        return self.rng.randint(1, 6)

    def travel(self) -> int:
        return self.rng.randint(5, 40)

    def needs_rest(self, continuous: int, rests: int) -> bool:
        if self.rest_preference == "Auto":
            return self.available >= 300 and rests == 0 and continuous >= AUTO_REST_THRESHOLD
        if self.rest_preference == "Frequent":
            return continuous >= FREQUENT_REST_THRESHOLD
        return False

    def build(self) -> list[dict[str, Any]] | None:
        rng = self.rng
        candidates = _weighted_sample(rng, self.visits, self.candidate_pool)
        target_visits = self.target_visits()
        mandatory_budget = rng.choice([0, 0, 1, 1, 2, 3])
        now = self.start
        continuous = 0
        rests = 0
        visits = 0
        pending_travel = self.travel()

        for poi in candidates:
            if visits >= target_visits:
                break
            if poi["id"] in self.used_ids:
                continue
            is_food = poi.get("family") in FOOD_FAMILIES or normalize_preference_token(poi["categoryName"]) in {
                "cafe", "coffee shop", "restaurant", "quan ca phe", "nha hang", "quan an"
            }
            if is_food and self.food_visits >= MAX_FOOD_VISITS:
                continue
            arrival = max(now + pending_travel + TRANSITION_BUFFER_MINUTES, _minutes(poi["open"]))
            departure = arrival + poi["visitMinutes"]
            return_travel = self.travel()
            if departure > _minutes(poi["close"]) or departure + return_travel + FINAL_RETURN_BUFFER_MINUTES > self.end_limit:
                continue

            if self.items:
                self.travel_to_next.append(pending_travel)
            mandatory = mandatory_budget > 0 and rng.random() < 0.6
            mandatory_budget -= 1 if mandatory else 0
            self.items.append(self._visit(poi, arrival, departure, mandatory))
            self.used_ids.add(poi["id"])
            self.food_visits += 1 if is_food else 0
            visits += 1
            now = departure
            continuous += poi["visitMinutes"]
            pending_travel = return_travel

            if self.needs_rest(continuous, rests):
                rest = self._rest(now)
                if rest is not None:
                    item, travel_in, rest_departure = rest
                    self.travel_to_next.append(travel_in)
                    self.items.append(item)
                    now = rest_departure
                    rests += 1
                    continuous = 0
                    pending_travel = self.travel()

        if visits == 0:
            return None
        self.travel_to_next.append(None)  # type: ignore[arg-type]
        for item, travel in zip(self.items, self.travel_to_next):
            item["travelDurationToNextMinutes"] = travel
        self.final_arrival = now + pending_travel + FINAL_RETURN_BUFFER_MINUTES
        return self.items

    def _visit(self, poi: dict[str, Any], arrival: int, departure: int, mandatory: bool) -> dict[str, Any]:
        return {
            "sequenceNo": len(self.items) + 1,
            "poiId": poi["id"],
            "poiName": poi["name"],
            "categoryName": poi["categoryName"],
            "tagNames": normalize_tags(poi["tagNames"]),
            "kind": "visit",
            "isMandatory": mandatory,
            "plannedArrivalUtc": _iso(arrival),
            "plannedDepartureUtc": _iso(departure),
            "stayDurationMinutes": departure - arrival,
            "estimatedCost": poi["cost"],
            "travelDurationToNextMinutes": None,
            "cspRecommendationReason": MANDATORY_REASON if mandatory else SUGGESTED_REASON,
        }

    def _rest(self, now: int) -> tuple[dict[str, Any], int, int] | None:
        rng = self.rng
        open_stops = [
            poi
            for poi in self.rest_stops
            if poi["id"] not in self.used_ids
            and _minutes(poi["open"]) <= now
            and now + 60 <= _minutes(poi["close"])
        ]
        at_poi = bool(open_stops) and rng.random() < 0.5
        if at_poi:
            poi = rng.choice(open_stops)
            self.used_ids.add(poi["id"])
            travel_in = rng.randint(3, 15)
            arrival = now + travel_in + TRANSITION_BUFFER_MINUTES
            departure = arrival + REST_MINUTES
            if departure + FINAL_RETURN_BUFFER_MINUTES + 5 > self.end_limit:
                return None
            item = {
                "sequenceNo": len(self.items) + 1,
                "poiId": poi["id"],
                "poiName": poi["name"],
                "categoryName": poi["categoryName"],
                "tagNames": normalize_tags(poi["tagNames"]),
                "kind": "rest",
                "isMandatory": False,
                "plannedArrivalUtc": _iso(arrival),
                "plannedDepartureUtc": _iso(departure),
                "stayDurationMinutes": REST_MINUTES,
                "estimatedCost": None,
                "travelDurationToNextMinutes": None,
                "cspRecommendationReason": REST_STOP_REASON,
            }
            return item, travel_in, departure

        departure = now + REST_MINUTES
        if departure + FINAL_RETURN_BUFFER_MINUTES + 5 > self.end_limit:
            return None
        item = {
            "sequenceNo": len(self.items) + 1,
            "poiId": None,
            "poiName": None,
            "categoryName": None,
            "tagNames": [],
            "kind": "rest",
            "isMandatory": False,
            "plannedArrivalUtc": _iso(now),
            "plannedDepartureUtc": _iso(departure),
            "stayDurationMinutes": REST_MINUTES,
            "estimatedCost": None,
            "travelDurationToNextMinutes": None,
            "cspRecommendationReason": FREE_TIME_REASON,
        }
        # Nghỉ tự do không đổi vị trí: chặng sau tính từ điểm vừa rời, nên chặng tới mục nghỉ là 0 phút.
        return item, 0, departure


def _preferences(rng: random.Random, catalog: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[str]:
    roll = rng.random()
    if roll < 0.15:
        return []
    in_trip = [item["categoryName"] for item in items if item["categoryName"]] + [
        tag for item in items for tag in item["tagNames"]
    ]
    anywhere = [poi["categoryName"] for poi in catalog] + [tag for poi in catalog for tag in poi["tagNames"]]
    picks: list[str] = []
    for _ in range(rng.randint(1, 3)):
        pool = in_trip if in_trip and rng.random() < 0.7 else anywhere
        picks.append(rng.choice(pool))
    tokens = {normalize_preference_token(value) for value in picks if value.strip()}
    return sorted(tokens)


def generate_request(
    rng: random.Random,
    catalog: list[dict[str, Any]],
    holdout: str = "include",
    cities: set[str] | None = None,
) -> dict[str, Any]:
    if holdout not in HOLDOUT_MODES:
        raise ValueError(f"holdout must be one of {HOLDOUT_MODES}")
    for _ in range(1000):
        trip = _Trip(rng, catalog, holdout, cities)
        items = trip.build()
        if items:
            break
    else:
        raise RuntimeError("could not build an itinerary from this catalog")
    total = math.ceil(trip.final_arrival - trip.start)
    return {
        "items": items,
        "context": {
            "preferenceTokens": _preferences(rng, catalog, items),
            "startAtUtc": _iso(trip.start),
            "timeZoneId": TIME_ZONE_ID,
            "totalDurationMinutes": total,
        },
    }


def generate(
    count: int,
    seed: int,
    catalog: list[dict[str, Any]],
    prefix: str,
    holdout: str = "include",
    cities: set[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        {"id": f"{prefix}-{n:03d}", "request": generate_request(rng, catalog, holdout, cities)} for n in range(1, count + 1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, nargs="+", default=[DEFAULT_CATALOG])
    parser.add_argument("--holdout", choices=HOLDOUT_MODES, default="include")
    parser.add_argument("--cities", nargs="+", help="Only these destinations, for example: \"Đà Nẵng\" \"Hội An\"")
    args = parser.parse_args()

    catalog = [poi for path in args.catalog for poi in load_catalog(path)]
    rows = generate(args.count, args.seed, catalog, args.prefix, args.holdout, set(args.cities) if args.cities else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} requests -> {args.output}")


if __name__ == "__main__":
    main()
