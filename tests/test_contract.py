"""Hợp đồng request với BE: mẫu đúng dạng BE gửi, giới hạn kích thước, timeZoneId và mốc thời gian.

Các giới hạn viết bằng số literal (không import hằng số của app), để hạ giới hạn bên service là test này hỏng.
"""

from __future__ import annotations

import copy
import json
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.prompts import _zone, build_user_prompt
from app.schemas import ExplanationRequest, RankingRequest
from tests.conftest import itinerary_payload
from tests.fake_ollama import FakeOllama

ROOT = Path(__file__).resolve().parents[1]
RANK = "/v1/rank-pois"
EXPLAIN = "/v1/explain-itinerary"
RANK_BODY = {
    "preferenceTokens": ["van hoa"],
    "candidates": [{"poiId": 1, "name": "Bảo tàng Đà Nẵng", "categoryName": "Bảo tàng", "tagNames": ["văn hóa"]}],
}


def be_norm(value: str) -> str:
    """Bản sao TravelerPreferenceScoring.NormalizePreferenceToken bên BE: NFD, bỏ dấu, chữ thường (giữ 'đ')."""
    decomposed = unicodedata.normalize("NFD", value.strip())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


def sample(name: str) -> dict:
    return json.loads((ROOT / "samples" / name).read_text(encoding="utf-8"))


def base(endpoint: str) -> dict:
    return itinerary_payload() if endpoint == EXPLAIN else copy.deepcopy(RANK_BODY)


def put(payload: dict, keys: tuple, value: Any) -> dict:
    target = payload
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return payload


# ---------- Mẫu và payload test đúng như BE gửi ----------


def test_rank_sample_tokens_are_normalized_like_the_backend() -> None:
    tokens = sample("rank_request.json")["preferenceTokens"]

    assert tokens == [be_norm(token) for token in tokens]
    assert len(set(tokens)) == len(tokens)  # BE dùng HashSet: không trùng, thứ tự tùy ý


@pytest.mark.parametrize(
    "payload", [sample("explain_request.json"), itinerary_payload()], ids=["explain_sample", "itinerary_payload"]
)
def test_explain_payloads_are_shaped_like_the_backend_input(payload: dict) -> None:
    # ItineraryExplanationInput: sở thích chuẩn hóa, bỏ trùng, sắp xếp ordinal; NormalizeTags xếp tag theo bản chuẩn hóa.
    tokens = payload["context"]["preferenceTokens"]
    assert tokens == sorted({be_norm(token) for token in tokens})
    for item in payload["items"]:
        assert item["tagNames"] == sorted(item["tagNames"], key=be_norm)


def test_samples_are_accepted_by_the_service(client: TestClient) -> None:
    rank_sample = sample("rank_request.json")

    response = client.post(RANK, json=rank_sample)

    assert response.status_code == 200, response.text
    assert [item["poiId"] for item in response.json()["ranked"]] == [c["poiId"] for c in rank_sample["candidates"]]
    assert client.post(EXPLAIN, json=sample("explain_request.json")).status_code == 200


# ---------- Số lượng phần tử ----------


def _candidates(count: int) -> list[dict]:
    return [{"poiId": n, "name": f"POI {n}", "categoryName": "Bảo tàng", "tagNames": ["văn hóa"]} for n in range(1, count + 1)]


def _items(count: int) -> dict:
    payload = itinerary_payload()
    template = payload["items"][0]
    payload["items"] = [dict(copy.deepcopy(template), sequenceNo=n, poiId=1000 + n) for n in range(1, count + 1)]
    return payload


@pytest.mark.parametrize(("count", "status"), [(200, 200), (201, 422)])
def test_ranking_accepts_at_most_200_candidates(client: TestClient, count: int, status: int) -> None:
    response = client.post(RANK, json={"preferenceTokens": ["van hoa"], "candidates": _candidates(count)})

    assert response.status_code == status, response.text


@pytest.mark.parametrize(("count", "status"), [(50, 200), (51, 422)])
def test_explanation_accepts_at_most_50_items(client: TestClient, count: int, status: int) -> None:
    assert client.post(EXPLAIN, json=_items(count)).status_code == status


def test_ranking_truncates_oversized_token_and_tag_lists(client: TestClient, fake: FakeOllama) -> None:
    # BE không giới hạn số sở thích/tag; quá 50 thì cắt bớt thay vì 422 làm cả lô rơi về điểm gốc.
    body = {
        "preferenceTokens": [f"so thich {n}" for n in range(51)],
        "candidates": [{"poiId": 1, "name": "Chợ Hàn", "tagNames": [f"tag {n}" for n in range(51)]}, {"poiId": 2, "name": "Mỹ Khê"}],
    }

    response = client.post(RANK, json=body)

    assert response.status_code == 200, response.text
    assert [item["poiId"] for item in response.json()["ranked"]] == [1, 2]
    assert fake.embedded_texts == 1 + 50 + 2  # câu sở thích + 50 sở thích đầu + 2 POI


def test_token_and_tag_lists_keep_their_first_50_entries() -> None:
    ranking = RankingRequest.model_validate(
        {"preferenceTokens": [f"t{n}" for n in range(60)], "candidates": [{"poiId": 1, "name": "A", "tagNames": [f"x{n}" for n in range(60)]}]}
    )
    payload = itinerary_payload()
    payload["context"]["preferenceTokens"] = [f"t{n}" for n in range(60)]
    payload["items"][0]["tagNames"] = [f"x{n}" for n in range(60)]
    explanation = ExplanationRequest.model_validate(payload)

    assert ranking.preference_tokens == explanation.context.preference_tokens == [f"t{n}" for n in range(50)]
    assert ranking.candidates[0].tag_names == explanation.items[0].tag_names == [f"x{n}" for n in range(50)]


# ---------- Độ dài từng chuỗi ----------

STRING_LIMITS = [
    # (endpoint, đường dẫn trong payload, giới hạn, giá trị là danh sách chuỗi)
    (EXPLAIN, ("items", 0, "poiName"), 400, False),
    (EXPLAIN, ("items", 0, "categoryName"), 200, False),
    (EXPLAIN, ("items", 0, "tagNames"), 120, True),
    (EXPLAIN, ("items", 0, "cspRecommendationReason"), 1000, False),
    (EXPLAIN, ("context", "preferenceTokens"), 1000, True),
    (RANK, ("candidates", 0, "name"), 400, False),
    (RANK, ("candidates", 0, "categoryName"), 200, False),
    (RANK, ("candidates", 0, "tagNames"), 120, True),
    (RANK, ("preferenceTokens",), 1000, True),
]
LIMIT_IDS = [f"{endpoint.rsplit('/', 1)[-1]}-{keys[-1]}" for endpoint, keys, _, _ in STRING_LIMITS]


@pytest.mark.parametrize(("endpoint", "keys", "limit", "is_list"), STRING_LIMITS, ids=LIMIT_IDS)
def test_each_string_field_has_a_length_limit(endpoint: str, keys: tuple, limit: int, is_list: bool) -> None:
    model = ExplanationRequest if endpoint == EXPLAIN else RankingRequest

    def payload(length: int) -> dict:
        value = "x" * length
        return put(base(endpoint), keys, [value] if is_list else value)

    model.model_validate(payload(limit))
    with pytest.raises(ValidationError):
        model.model_validate(payload(limit + 1))


@pytest.mark.parametrize(
    ("endpoint", "keys", "limit", "is_list"), [STRING_LIMITS[0], STRING_LIMITS[-1]], ids=[LIMIT_IDS[0], LIMIT_IDS[-1]]
)
def test_oversized_string_is_rejected_with_422_before_calling_ollama(
    client: TestClient, fake: FakeOllama, endpoint: str, keys: tuple, limit: int, is_list: bool
) -> None:
    value = "x" * (limit + 1)

    response = client.post(endpoint, json=put(base(endpoint), keys, [value] if is_list else value))

    assert response.status_code == 422
    assert fake.embed_calls == 0 and fake.chat_calls == 0


def test_largest_payload_the_backend_can_send_is_accepted(client: TestClient) -> None:
    # Giới hạn domain bên BE: tên POI 200, danh mục 100, tag 60, lý do xếp lịch 500, InterestTagsJson nvarchar(1000)
    # (một sở thích dài nhất 996 ký tự: ["…"]).
    long_token = ("am thuc " * 125)[:996]
    tokens = sorted([long_token, *(f"so thich {n}" for n in range(49))])
    name, category = ("Bảo tàng Điêu khắc Chăm " * 9)[:200], ("Bảo tàng " * 13)[:100]
    tags = [f"{n:02d} " + "đ" * 57 for n in range(50)]

    explain = itinerary_payload()
    explain["context"]["preferenceTokens"] = tokens
    explain["items"][0].update(poiName=name, categoryName=category, tagNames=tags, cspRecommendationReason="r" * 500)
    rank = {"preferenceTokens": tokens, "candidates": [{"poiId": 1, "name": name, "categoryName": category, "tagNames": tags}]}

    assert client.post(EXPLAIN, json=explain).status_code == 200
    response = client.post(RANK, json=rank)
    assert response.status_code == 200, response.text
    assert [item["poiId"] for item in response.json()["ranked"]] == [1]


# ---------- Mốc thời gian và múi giờ ----------


@pytest.mark.parametrize(
    ("keys", "naive"),
    [
        (("context", "startAtUtc"), "2026-10-20T01:00:00"),
        (("items", 0, "plannedArrivalUtc"), "2026-10-20T01:30:00"),
        (("items", 0, "plannedDepartureUtc"), "2026-10-20T02:30:00"),
    ],
    ids=["startAtUtc", "plannedArrivalUtc", "plannedDepartureUtc"],
)
def test_naive_timestamps_are_rejected_with_422(client: TestClient, fake: FakeOllama, keys: tuple, naive: str) -> None:
    # BE gửi DateTimeOffset nên luôn có offset; giờ không múi giờ sẽ bị hiểu theo giờ máy chủ.
    assert client.post(EXPLAIN, json=put(itinerary_payload(), keys, naive)).status_code == 422
    assert fake.chat_calls == 0


@pytest.mark.parametrize(
    "zone",
    ["Tokyo Standard Time", "America", "Not/AZone", "", "A" * 65],
    ids=["windows-id", "directory", "unknown", "empty", "too-long"],
)
def test_unknown_time_zone_is_rejected_with_422(client: TestClient, fake: FakeOllama, zone: str) -> None:
    # Đoán sai múi giờ thì giờ trong lời giải thích lệch; 422 để BE dùng câu dự phòng.
    payload = itinerary_payload()
    payload["context"]["timeZoneId"] = zone

    assert client.post(EXPLAIN, json=payload).status_code == 422
    assert fake.chat_calls == 0


def test_time_zone_is_trimmed_and_used_for_local_times() -> None:
    payload = itinerary_payload()
    payload["context"]["timeZoneId"] = " Asia/Tokyo "
    payload["items"][0]["plannedArrivalUtc"] = "2026-10-12T01:00:00Z"

    request = ExplanationRequest.model_validate(payload)

    assert request.context.time_zone_id == "Asia/Tokyo"
    assert '"den":"10:00"' in build_user_prompt(request)


@pytest.mark.parametrize("zone", ["America", "Tokyo Standard Time", "", "../etc"])
def test_prompt_builder_still_falls_back_to_vietnam_time_for_direct_callers(zone: str) -> None:
    assert _zone(zone).key == "Asia/Ho_Chi_Minh"
