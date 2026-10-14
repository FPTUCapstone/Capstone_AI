"""Những chi tiết hợp đồng mà BE (patch 0003) kiểm tra từng chữ.

- TripMateAiExplanationProvider.TryParseResult dùng HasExactProperties: gốc response phải có đúng khóa "items",
  mỗi mục đúng {sequenceNo, poiId, friendlyExplanation}. Thêm một khóa bất kỳ là BE coi như InvalidResponse và
  mọi lời giải thích rơi về bản dự phòng.
- TripMateAiHeaders.ApiKey = "X-TripMate-Ai-Key". Test dùng chuỗi literal, không import API_KEY_HEADER của app,
  để đổi tên header bên service là test này hỏng.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import API_KEY_HEADER
from tests.conftest import TEST_KEY, itinerary_payload

BE_API_KEY_HEADER = "X-TripMate-Ai-Key"  # TripMateAiHeaders.ApiKey bên BE; giữ literal, không import
RANK_BODY = {"preferenceTokens": ["biển"], "candidates": [{"poiId": 1, "name": "Mỹ Khê"}]}


def test_explain_response_root_has_only_items(client: TestClient) -> None:
    response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 200, response.text
    assert set(response.json()) == {"items"}


def test_explain_items_have_exactly_the_keys_the_backend_reads(client: TestClient) -> None:
    payload = itinerary_payload()

    response = client.post("/v1/explain-itinerary", json=payload)

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [set(item) for item in items] == [{"sequenceNo", "poiId", "friendlyExplanation"}] * len(payload["items"])
    assert [item["sequenceNo"] for item in items] == [item["sequenceNo"] for item in payload["items"]]
    assert [item["poiId"] for item in items] == [item["poiId"] for item in payload["items"]]  # mục nghỉ: null
    assert all(isinstance(item["friendlyExplanation"], str) and item["friendlyExplanation"] for item in items)


@pytest.mark.parametrize("path", ["/v1/rank-pois", "/v1/explain-itinerary"])
def test_the_literal_header_the_backend_sends_is_accepted(client: TestClient, path: str) -> None:
    body = RANK_BODY if "rank" in path else itinerary_payload()
    client.headers.pop(API_KEY_HEADER)  # bỏ header mặc định của fixture, chỉ còn header literal của BE
    assert client.post(path, json=body).status_code == 401

    response = client.post(path, json=body, headers={BE_API_KEY_HEADER: TEST_KEY})

    assert response.status_code == 200, response.text
