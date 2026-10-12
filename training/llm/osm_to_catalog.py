"""Chuyển POI từ OpenStreetMap (kết quả Overpass) thành danh mục cho bộ tạo dữ liệu huấn luyện.

Dữ liệu © OpenStreetMap contributors, giấy phép ODbL 1.0 (https://www.openstreetmap.org/copyright). Seed POI của
Capstone_BE cũng lấy từ OpenStreetMap.

Với mỗi POI có tên: chọn danh mục theo tag OSM (tên tiếng Anh như seed của BE, hoặc tiếng Việt như dữ liệu nhập tay;
chọn cố định theo POI), tag mô tả (món ăn, tôn giáo, lịch sử...), giờ mở cửa (lấy từ opening_hours nếu là dạng đơn
giản, không thì theo loại), thời lượng và chi phí mẫu theo loại. Bỏ tên chung ("Cafe", "Chợ"), tên có chữ CJK (service
loại mọi câu có chữ CJK), tên trùng trong cùng thành phố và những loại không phải điểm đến. Khoảng 10% POI được đánh
dấu holdout: không dùng để huấn luyện, chỉ để đánh giá model với POI chưa từng gặp.

Truy vấn Overpass dùng để lấy dữ liệu: xem OVERPASS_QUERY và CITY_BOUNDING_BOXES.

Cách dùng:
    python training/llm/osm_to_catalog.py --input "Đà Nẵng=work/osm/danang.json" "Hội An=work/osm/hoian.json" \
        "Huế=work/osm/hue.json" --output training/llm/poi_catalog_osm.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.llm.generate_inputs import normalize_preference_token  # noqa: E402

ID_OFFSET = 100_000
HOLDOUT_SHARE = 10  # phần trăm

CITY_BOUNDING_BOXES = {
    "Đà Nẵng": "15.93,107.90,16.22,108.33",
    "Hội An": "15.82,108.25,15.93,108.55",
    "Huế": "16.33,107.45,16.60,107.75",
}

OVERPASS_QUERY = """[out:json][timeout:240];
(
  nwr["tourism"~"^(attraction|museum|viewpoint|gallery|theme_park|zoo|aquarium|artwork|picnic_site)$"]["name"]({bbox});
  nwr["historic"]["name"]({bbox});
  nwr["amenity"~"^(place_of_worship|marketplace|cafe|restaurant|food_court|ice_cream|bar|pub|fast_food)$"]["name"]({bbox});
  nwr["leisure"~"^(park|garden|water_park|nature_reserve|beach_resort)$"]["name"]({bbox});
  nwr["natural"~"^(beach|peak|waterfall|cave_entrance|cape|bay|spring|hot_spring)$"]["name"]({bbox});
  nwr["shop"~"^(mall|marketplace|craft|art|souvenir|gift)$"]["name"]({bbox});
  nwr["craft"]["name"]({bbox});
);
out center tags;"""


@dataclass(frozen=True)
class _Kind:
    en: str
    vi: str
    family: str
    minutes: tuple[int, int]
    cost: tuple[int, int] | None  # None: chưa biết chi phí
    hours: tuple[str, str]
    shelter: float  # xác suất có mái che
    weight: float  # trọng số khi chọn làm điểm tham quan; quán ăn, cà phê thấp để chiếm khoảng 35-40% số điểm


_FOOD = dict(family="food", shelter=1.0)
_KINDS: dict[tuple[str, str], _Kind] = {
    ("amenity", "cafe"): _Kind("Cafe", "Quán cà phê", "cafe", (30, 60), (25_000, 60_000), ("06:30", "22:00"), 1.0, 0.12),
    ("amenity", "restaurant"): _Kind("Restaurant", "Nhà hàng", minutes=(45, 90), cost=(60_000, 250_000), hours=("09:00", "22:00"), weight=0.2, **_FOOD),
    ("amenity", "fast_food"): _Kind("Street food", "Quán ăn", minutes=(30, 45), cost=(25_000, 60_000), hours=("07:00", "21:00"), weight=0.2, **_FOOD),
    ("amenity", "food_court"): _Kind("Food court", "Khu ẩm thực", minutes=(45, 75), cost=(50_000, 150_000), hours=("09:00", "22:00"), weight=0.15, **_FOOD),
    ("amenity", "ice_cream"): _Kind("Dessert shop", "Tiệm kem", minutes=(20, 40), cost=(20_000, 50_000), hours=("09:00", "22:00"), weight=0.08, **_FOOD),
    ("amenity", "bar"): _Kind("Bar", "Quán bar", "nightlife", (60, 120), (100_000, 250_000), ("17:00", "23:59"), 1.0, 0.08),
    ("amenity", "pub"): _Kind("Pub", "Quán pub", "nightlife", (60, 120), (100_000, 250_000), ("17:00", "23:59"), 1.0, 0.08),
    ("amenity", "marketplace"): _Kind("Market", "Chợ", "market", (45, 90), (0, 0), ("06:00", "18:00"), 1.0, 1.5),
    ("shop", "marketplace"): _Kind("Market", "Chợ", "market", (45, 90), (0, 0), ("06:00", "18:00"), 1.0, 1.5),
    ("tourism", "museum"): _Kind("Museum", "Bảo tàng", "museum", (60, 120), (20_000, 100_000), ("08:00", "17:00"), 1.0, 2.0),
    ("tourism", "attraction"): _Kind("Attraction", "Điểm tham quan", "attraction", (45, 120), (0, 150_000), ("07:00", "18:00"), 0.3, 2.0),
    ("tourism", "viewpoint"): _Kind("Viewpoint", "Điểm ngắm cảnh", "viewpoint", (20, 45), (0, 0), ("05:00", "19:00"), 0.0, 1.2),
    ("tourism", "gallery"): _Kind("Art gallery", "Phòng tranh", "art", (30, 60), (0, 50_000), ("08:30", "18:00"), 1.0, 1.0),
    ("tourism", "theme_park"): _Kind("Theme park", "Công viên giải trí", "theme", (150, 300), (150_000, 700_000), ("08:00", "22:00"), 1.0, 1.2),
    ("tourism", "zoo"): _Kind("Zoo", "Vườn thú", "theme", (90, 150), (50_000, 150_000), ("07:30", "17:00"), 0.3, 1.0),
    ("tourism", "aquarium"): _Kind("Aquarium", "Thủy cung", "theme", (60, 120), (100_000, 300_000), ("08:00", "20:00"), 1.0, 1.0),
    ("tourism", "artwork"): _Kind("Public art", "Tác phẩm nghệ thuật", "art", (15, 30), (0, 0), ("00:00", "23:59"), 0.0, 0.4),
    ("tourism", "picnic_site"): _Kind("Picnic area", "Khu dã ngoại", "park", (60, 120), (0, 0), ("06:00", "18:00"), 0.3, 0.6),
    ("historic", "tomb"): _Kind("Tomb", "Lăng mộ", "heritage", (60, 90), (0, 150_000), ("07:00", "17:30"), 0.3, 1.6),
    ("historic", "city_gate"): _Kind("City gate", "Cổng thành", "heritage", (15, 30), (0, 0), ("00:00", "23:59"), 0.0, 1.0),
    ("historic", "ruins"): _Kind("Ruins", "Phế tích", "heritage", (30, 60), (0, 0), ("07:00", "17:30"), 0.0, 1.0),
    ("historic", "memorial"): _Kind("Monument", "Đài tưởng niệm", "heritage", (20, 40), (0, 0), ("06:00", "18:00"), 0.0, 0.8),
    ("historic", "monument"): _Kind("Monument", "Đài tưởng niệm", "heritage", (20, 40), (0, 0), ("06:00", "18:00"), 0.0, 0.8),
    ("historic", "*"): _Kind("Historic site", "Di tích", "heritage", (30, 60), (0, 100_000), ("07:00", "17:30"), 0.3, 1.5),
    ("leisure", "park"): _Kind("Park", "Công viên", "park", (30, 60), (0, 0), ("05:00", "22:00"), 0.4, 1.0),
    ("leisure", "garden"): _Kind("Garden", "Vườn", "park", (30, 60), (0, 50_000), ("07:00", "18:00"), 0.3, 0.8),
    ("leisure", "water_park"): _Kind("Water park", "Công viên nước", "theme", (150, 240), (150_000, 350_000), ("08:30", "18:00"), 1.0, 1.0),
    ("leisure", "nature_reserve"): _Kind("Nature reserve", "Khu bảo tồn thiên nhiên", "nature", (90, 180), (0, 80_000), ("06:00", "17:30"), 0.0, 1.2),
    ("leisure", "beach_resort"): _Kind("Beach", "Bãi biển", "beach", (60, 180), (0, 0), ("05:00", "19:00"), 1.0, 1.0),
    ("natural", "beach"): _Kind("Beach", "Bãi biển", "beach", (60, 180), (0, 0), ("05:00", "19:00"), 0.5, 1.6),
    ("natural", "peak"): _Kind("Mountain", "Núi", "nature", (90, 180), (0, 0), ("05:30", "17:30"), 0.0, 1.2),
    ("natural", "waterfall"): _Kind("Waterfall", "Thác nước", "nature", (60, 120), (0, 50_000), ("07:00", "17:00"), 0.0, 1.2),
    ("natural", "cave_entrance"): _Kind("Cave", "Hang động", "nature", (30, 60), (0, 40_000), ("07:00", "17:00"), 1.0, 1.2),
    ("natural", "cape"): _Kind("Coastline", "Bờ biển", "nature", (30, 60), (0, 0), ("05:00", "19:00"), 0.0, 0.8),
    ("natural", "bay"): _Kind("Bay", "Vịnh", "nature", (30, 60), (0, 0), ("05:00", "19:00"), 0.0, 0.8),
    ("natural", "spring"): _Kind("Hot spring", "Suối khoáng nóng", "nature", (90, 180), (100_000, 400_000), ("08:00", "17:30"), 1.0, 0.8),
    ("natural", "hot_spring"): _Kind("Hot spring", "Suối khoáng nóng", "nature", (90, 180), (100_000, 400_000), ("08:00", "17:30"), 1.0, 0.8),
    ("shop", "mall"): _Kind("Shopping mall", "Trung tâm thương mại", "shop", (60, 120), None, ("09:00", "22:00"), 1.0, 0.6),
    ("shop", "gift"): _Kind("Souvenir shop", "Cửa hàng lưu niệm", "shop", (20, 45), None, ("08:00", "21:30"), 1.0, 0.4),
    ("shop", "souvenir"): _Kind("Souvenir shop", "Cửa hàng lưu niệm", "shop", (20, 45), None, ("08:00", "21:30"), 1.0, 0.4),
    ("shop", "art"): _Kind("Craft shop", "Cửa hàng thủ công", "craft", (30, 60), None, ("08:00", "21:00"), 1.0, 0.5),
    ("shop", "craft"): _Kind("Craft shop", "Cửa hàng thủ công", "craft", (30, 60), None, ("08:00", "21:00"), 1.0, 0.5),
    ("craft", "tailor"): _Kind("Tailor", "Tiệm may", "craft", (30, 60), None, ("08:00", "21:00"), 1.0, 0.5),
    ("craft", "*"): _Kind("Craft workshop", "Xưởng thủ công", "craft", (45, 90), (0, 100_000), ("08:00", "17:30"), 1.0, 0.8),
}

_WORSHIP = {
    "buddhist": _Kind("Pagoda", "Chùa", "worship", (30, 60), (0, 0), ("06:00", "18:00"), 0.3, 1.4),
    "christian": _Kind("Church", "Nhà thờ", "worship", (20, 45), (0, 0), ("06:00", "18:00"), 0.3, 1.2),
    "*": _Kind("Temple", "Đền", "worship", (30, 60), (0, 0), ("06:00", "18:00"), 0.3, 1.2),
}

# Thứ tự ưu tiên khi một POI có nhiều tag: loại cụ thể trước.
_PRIORITY = ("historic", "tourism", "natural", "leisure", "amenity", "shop", "craft")

_CUISINE = {
    "vietnamese": ("món Việt", "Vietnamese food"),
    "seafood": ("hải sản", "seafood"),
    "noodle": ("bún, mì", "noodles"),
    "coffee_shop": ("cà phê", "coffee"),
    "vegetarian": ("món chay", "vegetarian food"),
    "pizza": ("pizza", "pizza"),
    "burger": ("burger", "burgers"),
    "asian": ("món Á", "Asian food"),
    "regional": ("đặc sản địa phương", "local specialties"),
    "barbecue": ("đồ nướng", "barbecue"),
    "chicken": ("món gà", "chicken"),
    "sandwich": ("bánh mì", "banh mi"),
    "international": ("món quốc tế", "international food"),
    "italian": ("món Ý", "Italian food"),
    "japanese": ("món Nhật", "Japanese food"),
    "korean": ("món Hàn", "Korean food"),
    "thai": ("món Thái", "Thai food"),
    "indian": ("món Ấn", "Indian food"),
    "french": ("món Pháp", "French food"),
    "cake": ("bánh ngọt", "cakes"),
    "tea": ("trà", "tea"),
    "bubble_tea": ("trà sữa", "bubble tea"),
    "ice_cream": ("kem", "ice cream"),
    "dessert": ("tráng miệng", "desserts"),
}

_GENERIC_NAMES = {
    "cafe", "coffee", "ca phe", "quan ca phe", "cafe shop", "coffee shop", "restaurant", "nha hang", "quan an", "quan",
    "cho", "market", "chua", "pagoda", "temple", "den", "mieu", "church", "nha tho", "park", "cong vien", "beach",
    "bai bien", "bar", "pub", "shop", "tiem", "museum", "bao tang", "viewpoint", "tailor", "souvenir", "kem", "tra sua",
}
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_ALLOWED = re.compile(r"^[\w\s&'’.,()/:+#-]+$")
_SIMPLE_HOURS = re.compile(r"^(?:(?:Mo|Tu|We|Th|Fr|Sa|Su)[-,A-Za-z ]*\s+)?(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$")


def _hash(key: str, salt: str) -> int:
    return zlib.crc32(f"{salt}:{key}".encode())


def _pick(key: str, salt: str, low: int, high: int, step: int = 1) -> int:
    if high <= low:
        return low
    span = (high - low) // step
    return low + (_hash(key, salt) % (span + 1)) * step


def _kind(tags: dict[str, str]) -> _Kind | None:
    if tags.get("amenity") == "place_of_worship":
        return _WORSHIP.get(tags.get("religion", ""), _WORSHIP["*"])
    for key in _PRIORITY:
        value = tags.get(key)
        if value is None:
            continue
        kind = _KINDS.get((key, value)) or _KINDS.get((key, "*"))
        if kind is not None:
            return kind
    return None


def _hours(tags: dict[str, str], kind: _Kind, name: str) -> tuple[str, str]:
    match = _SIMPLE_HOURS.match(tags.get("opening_hours", "").strip())
    if match:
        open_h, open_m, close_h, close_m = (int(part) for part in match.groups())
        opening = f"{open_h:02d}:{open_m:02d}"
        closing = "23:59" if close_h >= 24 or (close_h, close_m) == (0, 0) else f"{close_h:02d}:{close_m:02d}"
        if opening < closing:
            return opening, closing
    lowered = normalize_preference_token(name).replace("đ", "d")
    if kind.family == "market" and ("dem" in lowered.split() or "night" in lowered):
        return "17:00", "22:30"
    return kind.hours


def _tags(tags: dict[str, str], kind: _Kind, name: str, english: bool) -> list[str]:
    found: list[tuple[str, str]] = []
    for cuisine in tags.get("cuisine", "").split(";"):
        if cuisine.strip() in _CUISINE:
            found.append(_CUISINE[cuisine.strip()])
    religion = tags.get("religion")
    if religion == "buddhist":
        found.append(("Phật giáo", "Buddhism"))
    elif religion == "christian":
        found.append(("Công giáo", "Christianity"))
    if "historic" in tags or kind.family == "heritage":
        found.append(("lịch sử", "history"))
    if "heritage" in tags or "unesco" in normalize_preference_token(name):
        found.append(("di sản", "heritage"))
    if tags.get("outdoor_seating") == "yes":
        found.append(("ngồi ngoài trời", "outdoor seating"))
    family_tags = {
        "viewpoint": ("ngắm cảnh", "views"),
        "beach": ("biển", "sea"),
        "park": ("dạo bộ", "walking"),
        "nightlife": ("về đêm", "nightlife"),
        "art": ("nghệ thuật", "art"),
        "nature": ("thiên nhiên", "nature"),
    }
    if kind.family in family_tags:
        found.append(family_tags[kind.family])
    if tags.get("craft") == "tailor":
        found.append(("may đo", "tailoring"))
    if kind.family == "shop":
        found.append(("mua sắm", "shopping"))
    unique: list[str] = []
    for vi, en in found:
        value = en if english else vi
        if value not in unique:
            unique.append(value)
    return unique[:3]


def _usable_name(name: str) -> bool:
    if len(name) < 3 or name.isdigit() or "http" in name.lower() or _CJK.search(name):
        return False
    if not _ALLOWED.match(name):
        return False
    return normalize_preference_token(name).replace("đ", "d") not in _GENERIC_NAMES


def convert(elements: list[dict[str, Any]], city: str) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()
    for element in sorted(elements, key=lambda e: (e["type"], e["id"])):
        tags = element.get("tags", {})
        kind = _kind(tags)
        local_name = " ".join(tags.get("name", "").split())
        if kind is None or not _usable_name(local_name):
            continue
        key = f"{element['type']}/{element['id']}"
        english = _hash(key, "category-language") % 100 < 60
        english_name = " ".join(tags.get("name:en", "").split())
        use_english_name = english and _usable_name(english_name) and _hash(key, "name-language") % 2 == 0
        name = english_name if use_english_name else local_name
        dedupe = normalize_preference_token(name)
        if dedupe in seen:
            continue
        seen.add(dedupe)

        if kind.cost is None:
            cost = None
        elif _hash(key, "cost-known") % 10 == 0:
            cost = None
        else:
            cost = _pick(key, "cost", kind.cost[0], kind.cost[1], 5_000)
        opening, closing = _hours(tags, kind, name)
        catalog.append(
            {
                "group": "osm",
                "city": city,
                "name": name,
                "categoryName": kind.en if english else kind.vi,
                "tagNames": _tags(tags, kind, name, english),
                "visitMinutes": _pick(key, "minutes", kind.minutes[0], kind.minutes[1], 15),
                "cost": cost,
                "open": opening,
                "close": closing,
                "hasShelter": _hash(key, "shelter") % 100 < kind.shelter * 100,
                "family": kind.family,
                "visitWeight": kind.weight,
                "holdout": _hash(key, "holdout") % 100 < HOLDOUT_SHARE,
                "osm": key,
            }
        )
    # ID tạm theo thứ tự trong thành phố; build() đánh lại ID duy nhất cho cả danh mục.
    for index, poi in enumerate(catalog):
        poi["id"] = ID_OFFSET + index + 1
    return catalog


def build(sources: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for city, path in sources:
        catalog.extend(convert(json.loads(path.read_text(encoding="utf-8"))["elements"], city))
    for index, poi in enumerate(catalog):
        poi["id"] = ID_OFFSET + index + 1
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help='"City=path/to/overpass.json"')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in args.input]
    catalog = build(sources)
    document = {
        "_comment": "Generated by training/llm/osm_to_catalog.py from OpenStreetMap data. "
        "© OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright). "
        "Durations, costs and default opening hours are sample values for training data only.",
        "pois": catalog,
    }
    lines = ["{", f'  "_comment": {json.dumps(document["_comment"])},', '  "pois": [']
    lines += [
        "    " + json.dumps(poi, ensure_ascii=False) + ("," if index < len(catalog) - 1 else "")
        for index, poi in enumerate(catalog)
    ]
    lines += ["  ]", "}"]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(catalog)} POIs -> {args.output}")


if __name__ == "__main__":
    main()
