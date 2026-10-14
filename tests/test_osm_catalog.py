"""Chuyển dữ liệu OpenStreetMap (Overpass) thành danh mục POI cho bộ tạo dữ liệu."""

from __future__ import annotations

import random

from training.llm import generate_inputs, osm_to_catalog

ELEMENTS = [
    {"type": "node", "id": 1, "lat": 16.06, "lon": 108.22,
     "tags": {"amenity": "cafe", "name": "Cộng Cà Phê", "cuisine": "coffee_shop", "opening_hours": "06:30-22:30"}},
    {"type": "node", "id": 2, "lat": 16.07, "lon": 108.21,
     "tags": {"amenity": "restaurant", "name": "Mì Quảng Bà Mua", "cuisine": "vietnamese;noodle;seafood"}},
    {"type": "way", "id": 3, "center": {"lat": 16.10, "lon": 108.27},
     "tags": {"amenity": "place_of_worship", "religion": "buddhist", "name": "Chùa Linh Ứng", "tourism": "attraction"}},
    {"type": "node", "id": 4, "lat": 16.04, "lon": 108.22,
     "tags": {"tourism": "museum", "name": "Bảo tàng Điêu khắc Chăm", "name:en": "Museum of Cham Sculpture"}},
    {"type": "node", "id": 5, "lat": 16.06, "lon": 108.25, "tags": {"natural": "beach", "name": "Bãi biển Mỹ Khê"}},
    {"type": "node", "id": 6, "lat": 16.06, "lon": 108.22, "tags": {"amenity": "cafe", "name": "Cafe"}},
    {"type": "node", "id": 7, "lat": 16.06, "lon": 108.22, "tags": {"amenity": "restaurant", "name": "서울식당"}},
    {"type": "node", "id": 8, "lat": 16.06, "lon": 108.22,
     "tags": {"amenity": "cafe", "name": "Cộng Cà Phê", "cuisine": "coffee_shop"}},
    {"type": "node", "id": 9, "lat": 16.06, "lon": 108.22, "tags": {"amenity": "marketplace", "name": "Chợ đêm Sơn Trà"}},
    {"type": "node", "id": 10, "lat": 16.06, "lon": 108.22, "tags": {"amenity": "parking", "name": "Bãi xe"}},
]


def _catalog() -> list[dict]:
    return osm_to_catalog.convert(ELEMENTS, city="Đà Nẵng")


def test_convert_keeps_named_tourist_and_local_places_with_generator_fields():
    catalog = _catalog()
    names = {poi["name"] for poi in catalog} | {poi.get("nameVi", "") for poi in catalog}
    assert "Mì Quảng Bà Mua" in names and "Chùa Linh Ứng" in names
    required = {"id", "group", "city", "name", "categoryName", "tagNames", "visitMinutes", "cost", "open", "close", "hasShelter"}
    for poi in catalog:
        assert required <= set(poi)
        assert poi["group"] == "osm" and poi["city"] == "Đà Nẵng"
        assert poi["visitMinutes"] > 0 and poi["open"] < poi["close"]


def test_convert_drops_generic_cjk_duplicate_and_unsupported_places():
    sources = {poi["osm"] for poi in _catalog()}
    assert "node/6" not in sources  # "Cafe": tên chung, không phải tên riêng
    assert "node/7" not in sources  # chữ Hàn: service loại mọi câu có chữ CJK
    assert "node/8" not in sources  # trùng tên trong cùng thành phố
    assert "node/10" not in sources  # bãi xe không phải điểm đến
    assert "way/3" in sources


def test_convert_maps_categories_tags_and_hours():
    by_source = {poi["osm"]: poi for poi in _catalog()}
    cafe, restaurant, pagoda, market = by_source["node/1"], by_source["node/2"], by_source["way/3"], by_source["node/9"]
    assert cafe["categoryName"] in {"Cafe", "Quán cà phê"}
    assert (cafe["open"], cafe["close"]) == ("06:30", "22:30")
    assert pagoda["categoryName"] in {"Pagoda", "Chùa"}
    assert set(restaurant["tagNames"]) & {"món Việt", "Vietnamese food", "hải sản", "seafood", "bún, mì", "noodles"}
    assert market["open"] == "17:00"  # chợ đêm


def test_convert_is_deterministic_and_marks_a_holdout_share():
    assert osm_to_catalog.convert(ELEMENTS, city="Đà Nẵng") == _catalog()
    many = [
        {"type": "node", "id": n, "lat": 16.0, "lon": 108.2, "tags": {"tourism": "attraction", "name": f"Điểm Tham Quan {n}"}}
        for n in range(1, 401)
    ]
    held = sum(poi["holdout"] for poi in osm_to_catalog.convert(many, city="Huế"))
    assert 20 <= held <= 60


def test_generator_can_use_osm_places_and_respects_the_holdout():
    catalog = generate_inputs.load_catalog() + osm_to_catalog.convert(
        [
            {"type": "node", "id": n, "lat": 16.0, "lon": 108.2,
             "tags": {"tourism": "attraction", "name": f"Điểm Tham Quan {n}"}}
            for n in range(1, 301)
        ],
        city="Huế",
    )
    held = {poi["id"] for poi in catalog if poi.get("holdout")}
    rng = random.Random(3)
    train = [generate_inputs.generate_request(rng, catalog, holdout="exclude") for _ in range(40)]
    unseen = [generate_inputs.generate_request(rng, catalog, holdout="only") for _ in range(10)]
    train_ids = {item["poiId"] for request in train for item in request["items"] if item["poiId"]}
    unseen_ids = {item["poiId"] for request in unseen for item in request["items"] if item["poiId"]}
    assert not train_ids & held
    assert unseen_ids and unseen_ids <= held
