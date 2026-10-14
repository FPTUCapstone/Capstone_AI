"""Kiểm tra bộ công cụ dữ liệu huấn luyện: tạo đầu vào giống BE, kiểm tra mẫu, chuyển sang định dạng chat."""

from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path

import pytest

from app.schemas import ExplanationRequest
from training.llm import build_dataset, generate_inputs, validate_dataset

CATALOG = generate_inputs.load_catalog(generate_inputs.DEFAULT_CATALOG)


def _requests(count: int = 40, seed: int = 7) -> list[dict]:
    return [row["request"] for row in generate_inputs.generate(count, seed, CATALOG, "t")]


# ---------- Tạo đầu vào ----------


def test_generate_is_deterministic_for_a_seed():
    assert generate_inputs.generate(10, 3, CATALOG, "t") == generate_inputs.generate(10, 3, CATALOG, "t")
    assert generate_inputs.generate(10, 3, CATALOG, "t") != generate_inputs.generate(10, 4, CATALOG, "t")


def test_generate_gives_unique_ids_with_the_prefix():
    rows = generate_inputs.generate(12, 1, CATALOG, "eval")
    assert [row["id"] for row in rows] == [f"eval-{n:03d}" for n in range(1, 13)]


def test_generated_requests_match_the_backend_contract():
    for request in _requests():
        parsed = ExplanationRequest.model_validate(request)
        assert parsed.context.time_zone_id == "Asia/Ho_Chi_Minh"
        assert [item.sequence_no for item in parsed.items] == list(range(1, len(parsed.items) + 1))
        assert any(item.kind == "visit" for item in parsed.items)


def test_generated_times_move_forward_and_fit_the_trip():
    for request in _requests():
        parsed = ExplanationRequest.model_validate(request)
        previous_departure = parsed.context.start_at_utc
        for item in parsed.items:
            assert item.planned_arrival_utc >= previous_departure
            assert item.planned_departure_utc > item.planned_arrival_utc
            minutes = (item.planned_departure_utc - item.planned_arrival_utc).total_seconds() / 60
            assert item.stay_duration_minutes == int(minutes)
            previous_departure = item.planned_departure_utc
        elapsed = (previous_departure - parsed.context.start_at_utc).total_seconds() / 60
        assert parsed.context.total_duration_minutes >= elapsed
        assert parsed.items[-1].travel_duration_to_next_minutes is None


def test_generated_items_follow_the_backend_conventions():
    reasons = {
        ("visit", True): "Mandatory location",
        ("visit", False): "Suggested nearby location",
    }
    for request in _requests(60):
        for item in request["items"]:
            if item["kind"] == "visit":
                assert item["cspRecommendationReason"] == reasons[("visit", item["isMandatory"])]
                assert item["poiId"] is not None and item["poiName"]
            elif item["poiId"] is None:
                assert item["poiName"] is None and item["categoryName"] is None and item["tagNames"] == []
                assert item["cspRecommendationReason"] == "Free/rest time"
                assert item["estimatedCost"] is None and not item["isMandatory"]
            else:
                assert item["cspRecommendationReason"] == "Suggested rest stop"
                assert item["estimatedCost"] is None and not item["isMandatory"]
            if item["kind"] == "rest":
                assert item["stayDurationMinutes"] == 30


def test_generated_tags_and_preferences_are_normalized_like_the_backend():
    for request in _requests(60):
        tokens = request["context"]["preferenceTokens"]
        assert tokens == sorted(set(tokens))
        assert all(token == generate_inputs.normalize_preference_token(token) for token in tokens)
        for item in request["items"]:
            keys = [generate_inputs.normalize_preference_token(tag) for tag in item["tagNames"]]
            assert keys == sorted(keys) and len(keys) == len(set(keys))


def test_generation_covers_rest_stops_seed_pois_and_mandatory_visits():
    requests = _requests(80)
    items = [item for request in requests for item in request["items"]]
    assert any(item["kind"] == "rest" and item["poiId"] is None for item in items)
    assert any(item["kind"] == "rest" and item["poiId"] is not None for item in items)
    assert any(item["isMandatory"] for item in items)
    assert any(item["poiId"] is not None and item["poiId"] < 200 for item in items)
    assert any(not request["context"]["preferenceTokens"] for request in requests)


def test_each_trip_stays_in_one_destination_and_all_destinations_are_covered():
    city_by_id = {poi["id"]: poi["city"] for poi in CATALOG}
    allowed = [{"Đà Nẵng"}, {"Huế"}, {"Hội An"}, {"Đà Nẵng", "Hội An"}]
    seen: set[str] = set()
    for request in _requests(90):
        cities = {city_by_id[item["poiId"]] for item in request["items"] if item["poiId"] is not None}
        assert any(cities <= group for group in allowed), cities
        seen |= cities
    assert seen == {"Đà Nẵng", "Huế", "Hội An"}


def test_generation_can_be_limited_to_some_cities():
    city_by_id = {poi["id"]: poi["city"] for poi in CATALOG}
    rows = generate_inputs.generate(60, 9, CATALOG, "t", cities={"Đà Nẵng", "Hội An"})
    seen = {city_by_id[item["poiId"]] for row in rows for item in row["request"]["items"] if item["poiId"] is not None}
    assert seen == {"Đà Nẵng", "Hội An"}


def test_a_rest_stop_is_never_a_place_already_visited_in_the_same_trip():
    for request in _requests(90):
        ids = [item["poiId"] for item in request["items"] if item["poiId"] is not None]
        assert len(ids) == len(set(ids))


def test_normalize_preference_token_matches_the_backend_rule():
    # BE: Trim, FormD, bỏ dấu kết hợp, ToLowerInvariant. Chữ đ không có dạng tách nên vẫn giữ.
    assert generate_inputs.normalize_preference_token("  Văn Hóa ") == "van hoa"
    assert generate_inputs.normalize_preference_token("Đèo") == "đeo"
    assert generate_inputs.normalize_preference_token("Natural attraction") == "natural attraction"


# ---------- Kiểm tra mẫu ----------


def _good_record() -> dict:
    request = _requests(1, seed=11)[0]
    texts = []
    for item in request["items"]:
        if item["kind"] == "rest":
            texts.append("Khoảng nghỉ ngắn giúp bạn thư giãn và lấy lại sức trước khi tiếp tục hành trình.")
        else:
            texts.append(f"{item['poiName']} là điểm dừng phù hợp để bạn trải nghiệm thêm trong chuyến đi này.")
    return {"id": "t-001", "request": request, "explanations": texts}


def _first_visit_index(record: dict) -> int:
    return next(i for i, item in enumerate(record["request"]["items"]) if item["kind"] == "visit")


def test_validator_accepts_a_good_record():
    assert validate_dataset.check_record(_good_record(), CATALOG) == []


def test_a_vietnamese_place_name_alone_passes_the_vietnamese_check():
    """Cùng giới hạn đã biết với app/explanation.py: một câu tiếng Anh mang tên POI tiếng Việt ("Visit Chợ Hàn for
    local food.") vẫn được coi là tiếng Việt. Bộ kiểm tra đã mask tên POI cho chiều "en" nhưng chưa cho chiều "vi";
    làm nốt là việc sau MVP (xem README)."""
    record = _good_record()
    index = _first_visit_index(record)
    name = record["request"]["items"][index]["poiName"]
    record["explanations"][index] = f"Visit {name} for local food."

    assert validate_dataset.check_record(record, CATALOG) == []


@pytest.mark.parametrize(
    "text",
    [
        "Bạn dùng bữa tại Mr. Son, nhà hàng được gợi ý ở gần, trước khi đi tiếp.",
        "Bạn ghé quán của Dr. Nguyen gần đó để nghỉ chân thật thong thả.",
    ],
)
def test_a_period_inside_a_name_or_abbreviation_is_not_a_sentence_break(text):
    # Kaggle v4: cả 6 câu "lỗi" của tập unseen đều do tên quán "Mr. Son" trong lịch trình.
    record = copy.deepcopy(_good_record())
    index = _first_visit_index(record)
    record["request"]["items"][index]["poiName"] = "Mr. Son"
    record["explanations"][index] = text

    problems = validate_dataset.check_record(record, CATALOG)

    assert not [p for p in problems if "one sentence" in p], problems


def test_two_sentences_after_a_name_with_a_period_are_still_rejected():
    record = copy.deepcopy(_good_record())
    index = _first_visit_index(record)
    record["request"]["items"][index]["poiName"] = "Mr. Son"
    record["explanations"][index] = "Bạn dùng bữa tại Mr. Son gần đó. Sau đó bạn đi tiếp thật thong thả."

    assert any("one sentence" in p for p in validate_dataset.check_record(record, CATALOG))


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda r, i: r["explanations"].pop(), "explanations for"),
        (lambda r, i: r["explanations"].__setitem__(i, "Điểm này rất đẹp 美丽."), "CJK"),
        (lambda r, i: r["explanations"].__setitem__(i, "Điểm dừng " + "rất thú vị " * 40 + "."), "longer than"),
        (lambda r, i: r["explanations"].__setitem__(i, "Đây là điểm đẹp. Bạn sẽ thích nơi này."), "one sentence"),
        (lambda r, i: r["explanations"].__setitem__(i, "Bạn đến đây lúc 23:41 để ngắm cảnh thật thong thả."), "time 23:41"),
        (lambda r, i: r["explanations"].__setitem__(i, "Vé vào cổng chỉ 60.000 đồng nên rất đáng để ghé thăm."), "money"),
        (lambda r, i: r["explanations"].__setitem__(i, "Sau đó bạn có thể ghé Đèo Hải Vân và Phố cổ Hội An gần đó."), "not in this itinerary"),
        (lambda r, i: r["explanations"].__setitem__(i, "This museum is a great stop for your trip today."), "Vietnamese"),
        (lambda r, i: r["explanations"].__setitem__(i, "Đây là điểm bắt buộc phải đến nên không thể bỏ qua được."), "decision"),
        (lambda r, i: r["explanations"].__setitem__(i, "Bạn có 999 phút để khám phá trọn vẹn không gian ở đây."), "999 phút"),
    ],
)
def test_validator_rejects_each_violation(mutate, expected):
    record = _good_record()
    record = copy.deepcopy(record)
    # Đảm bảo mẫu không vô tình nhắc tới hai POI dùng trong ca kiểm tra "không có trong lịch trình".
    used = {item["poiId"] for item in record["request"]["items"]}
    if {209, 210} & used:
        pytest.skip("sample itinerary already contains the POIs used by this case")
    mutate(record, _first_visit_index(record))
    problems = validate_dataset.check_record(record, CATALOG)
    assert any(expected in problem for problem in problems), problems


def test_validator_accepts_grounded_times_and_minutes():
    record = _good_record()
    index = _first_visit_index(record)
    item = ExplanationRequest.model_validate(record["request"]).items[index]
    arrival = validate_dataset.local_hhmm(item.planned_arrival_utc, "Asia/Ho_Chi_Minh")
    record["explanations"][index] = (
        f"Bạn ghé {item.poi_name} lúc {arrival} và có {item.stay_duration_minutes} phút để khám phá thoải mái."
    )
    assert validate_dataset.check_record(record, CATALOG) == []


def _good_record_en() -> dict:
    record = _good_record()
    record["id"] = "t-001-en"
    record["request"]["language"] = "en"
    texts = []
    for item in record["request"]["items"]:
        if item["kind"] == "rest":
            texts.append("This short break lets you relax and recharge before you continue the trip.")
        else:
            texts.append(f"{item['poiName']} is a good stop to explore a little more on this trip.")
    record["explanations"] = texts
    return record


def test_validator_accepts_a_good_english_record_with_vietnamese_names():
    record = _good_record_en()
    assert validate_dataset.check_record(record, CATALOG) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Đây là một điểm dừng rất thú vị trong chuyến đi của bạn.", "English"),
        ("Tickets cost 60,000 VND, so this stop is good value for you.", "money"),
        ("You can skip this stop if you are running late today.", "decision"),
        ("You will have 999 minutes to look around and enjoy it here.", "999 minutes"),
        ("Arrive here at 23:41 to enjoy the view in a calm moment.", "time 23:41"),
    ],
)
def test_validator_rejects_english_violations(text, expected):
    record = _good_record_en()
    index = _first_visit_index(record)
    record["explanations"][index] = text
    problems = validate_dataset.check_record(record, CATALOG)
    assert any(expected in problem for problem in problems), problems


def test_validator_does_not_treat_coffee_or_free_time_as_money():
    record = _good_record_en()
    index = _first_visit_index(record)
    record["explanations"][index] = "Enjoy a coffee break here and some free time to look around at your own pace."
    assert validate_dataset.check_record(record, CATALOG) == []


def test_validator_ignores_generic_place_words_from_a_large_catalog():
    record = _good_record()
    index = _first_visit_index(record)
    record["explanations"][index] = "Bạn ghé điểm này để dạo một vòng quanh khu chợ và ngắm bãi biển gần đó trong lịch trình."
    generic = [{"name": "Chợ", "id": 1}, {"name": "Bãi biển", "id": 2}, {"name": "Cafe", "id": 3}]
    assert validate_dataset.check_record(record, CATALOG + generic) == []


def test_validator_does_not_treat_a_city_name_as_another_poi():
    record = _good_record()
    index = _first_visit_index(record)
    record["explanations"][index] = "Điểm dừng này giúp bạn cảm nhận thêm nhịp sống của Hội An và Đà Nẵng trong chuyến đi."
    places_named_like_cities = [{"name": "Hội An", "id": 1}, {"name": "Da Nang", "id": 2}]
    assert validate_dataset.check_record(record, CATALOG + places_named_like_cities) == []


def test_load_all_catalogs_includes_every_catalog_file():
    names = {poi["name"] for poi in generate_inputs.load_all_catalogs()}
    assert {poi["name"] for poi in CATALOG} <= names


def test_validator_rejects_an_unknown_language():
    record = _good_record()
    record["request"]["language"] = "fr"
    assert any("language" in problem for problem in validate_dataset.check_record(record, CATALOG))


def test_local_hhmm_converts_utc_to_vietnam_time():
    value = datetime.fromisoformat("2026-10-20T01:30:00+00:00")
    assert validate_dataset.local_hhmm(value, "Asia/Ho_Chi_Minh") == "08:30"


# ---------- Ghép câu với đầu vào ----------


def test_merge_texts_builds_one_record_per_language(tmp_path):
    from training.llm import merge_texts

    inputs = [{"id": "x-001", "request": _requests(1, seed=5)[0]}]
    count = len(inputs[0]["request"]["items"])
    texts = {"x-001": {"vi": ["Câu tiếng Việt."] * count, "en": ["An English sentence."] * count}}
    records = merge_texts.merge(inputs, texts)

    assert [record["id"] for record in records] == ["x-001-vi", "x-001-en"]
    assert "language" not in records[0]["request"]
    assert records[1]["request"]["language"] == "en"
    assert records[1]["request"]["items"] == inputs[0]["request"]["items"]


def test_merge_texts_rejects_missing_or_extra_ids():
    from training.llm import merge_texts

    inputs = [{"id": "x-001", "request": _requests(1, seed=5)[0]}]
    with pytest.raises(ValueError, match="x-001"):
        merge_texts.merge(inputs, {})
    with pytest.raises(ValueError, match="x-999"):
        merge_texts.merge(inputs, {"x-001": {"vi": [], "en": []}, "x-999": {"vi": [], "en": []}})


# ---------- Định dạng chat ----------


def test_build_dataset_converts_a_record_into_chat_messages():
    record = _good_record()
    row = build_dataset.convert(json.dumps(record, ensure_ascii=False), 1)
    roles = [message["role"] for message in row["messages"]]
    assert roles == ["system", "user", "assistant"]
    produced = json.loads(row["messages"][2]["content"])["items"]
    assert [entry["friendlyExplanation"] for entry in produced] == record["explanations"]
    assert [entry["sequenceNo"] for entry in produced] == [item["sequenceNo"] for item in record["request"]["items"]]


def test_committed_datasets_are_valid():
    folder = Path(__file__).resolve().parents[1] / "training" / "llm" / "datasets"
    files = sorted(folder.glob("*.jsonl")) if folder.exists() else []
    for path in files:
        problems = validate_dataset.check_file(path, CATALOG)
        assert problems == [], f"{path.name}: {problems[:5]}"


def test_shuffle_is_not_used_without_a_seed():
    # Tạo đầu vào chỉ dùng random.Random(seed) riêng, không đụng tới random toàn cục.
    state = random.getstate()
    generate_inputs.generate(5, 1, CATALOG, "t")
    assert random.getstate() == state
