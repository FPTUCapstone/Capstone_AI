"""Bình minh/hoàng hôn trong lời giải thích chỉ được nhắc khi mục nằm đúng khung giờ (app/daylight.py)."""

from __future__ import annotations

import json
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app import daylight
from app.explanation import DaylightMismatchError, parse_model_output
from app.prompts import build_user_prompt
from app.schemas import ExplanationRequest
from tests.conftest import itinerary_payload
from tests.fake_ollama import FakeOllama

ZONE = ZoneInfo("Asia/Ho_Chi_Minh")


def _payload(arrival: str, departure: str, tags: list[str] | None = None, name: str = "Bãi biển Mỹ Khê") -> dict:
    """Lịch trình mẫu, mục đầu là một bãi biển với giờ địa phương (UTC+7) cho trước."""
    payload = itinerary_payload()
    first = payload["items"][0]
    first["poiName"] = name
    first["categoryName"] = "Bãi biển"
    first["tagNames"] = tags if tags is not None else ["biển", "bình minh", "ngắm hoàng hôn"]
    first["plannedArrivalUtc"] = f"2026-10-20T{arrival}:00+07:00"
    first["plannedDepartureUtc"] = f"2026-10-20T{departure}:00+07:00"
    return payload


def _request(*args, **kwargs) -> ExplanationRequest:
    return ExplanationRequest.model_validate(_payload(*args, **kwargs))


def _output(request: ExplanationRequest, first: str) -> str:
    texts = [first] + ["Bạn có một khoảng nghỉ ngắn trong lịch trình."] * (len(request.items) - 1)
    return json.dumps(
        {
            "items": [
                {"sequenceNo": item.sequence_no, "poiId": item.poi_id, "friendlyExplanation": text}
                for item, text in zip(request.items, texts)
            ]
        },
        ensure_ascii=False,
    )


def _tags(prompt: str) -> list[str]:
    return json.loads(prompt[prompt.index("{") :])["cacMuc"][0].get("dacDiem", [])


# ---------- Nhận diện ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Bạn ngắm bình minh trên biển.", {daylight.SUNRISE}),
        ("Ban ngam binh minh tren bien.", {daylight.SUNRISE}),  # model viết thiếu dấu
        ("Đón mặt trời mọc rồi ở lại tới hoàng hôn.", {daylight.SUNRISE, daylight.SUNSET}),
        ("Watch the sunset here.", {daylight.SUNSET}),
        ("A calm spot at dawn.", {daylight.SUNRISE}),
        ("Bạn tham quan bảo tàng vào buổi sáng.", set()),
        ("Head downtown for dinner.", set()),  # "down" không phải "dawn"/"sundown"
    ],
)
def test_mentions_are_detected_in_both_languages(text: str, expected: set[str]) -> None:
    assert daylight.mentioned(text) == expected


def test_a_place_name_is_not_a_mention() -> None:
    text = "Bạn ăn trưa tại Quán Bình Minh lúc 11:30."

    assert daylight.mentioned(text) == {daylight.SUNRISE}
    assert daylight.mentioned(text, ignore=("Quán Bình Minh",)) == set()


@pytest.mark.parametrize(
    ("arrival", "departure", "expected"),
    [
        ("05:30", "06:30", {daylight.SUNRISE}),
        ("07:00", "08:00", {daylight.SUNRISE}),  # chạm đúng mép khung
        ("07:01", "08:00", set()),
        ("11:44", "12:30", set()),
        ("16:00", "17:00", {daylight.SUNSET}),  # rời đi đúng lúc khung mở
        ("15:00", "16:59", set()),
        ("17:30", "18:30", {daylight.SUNSET}),
        ("19:01", "20:00", set()),
        ("06:00", "18:00", {daylight.SUNRISE, daylight.SUNSET}),
    ],
)
def test_window_follows_the_local_stay(arrival: str, departure: str, expected: set[str]) -> None:
    assert daylight.within(_request(arrival, departure).items[0], ZONE) == expected


def test_window_uses_the_request_time_zone_not_utc() -> None:
    payload = _payload("05:30", "06:30")
    payload["items"][0]["plannedArrivalUtc"] = "2026-10-19T22:30:00+00:00"  # 05:30 ngày 20 giờ Việt Nam
    payload["items"][0]["plannedDepartureUtc"] = "2026-10-19T23:30:00+00:00"

    assert daylight.within(ExplanationRequest.model_validate(payload).items[0], ZONE) == {daylight.SUNRISE}


def test_overnight_stay_reaches_the_next_morning() -> None:
    payload = _payload("22:00", "23:00")
    payload["items"][0]["plannedDepartureUtc"] = "2026-10-21T06:00:00+07:00"

    assert daylight.within(ExplanationRequest.model_validate(payload).items[0], ZONE) == {daylight.SUNRISE}


# ---------- Đầu vào: tag trong prompt ----------


def test_midday_prompt_drops_sunrise_and_sunset_tags() -> None:
    assert _tags(build_user_prompt(_request("11:44", "12:30"))) == ["biển"]


def test_dawn_prompt_keeps_the_sunrise_tag_only() -> None:
    assert _tags(build_user_prompt(_request("05:30", "06:30"))) == ["biển", "bình minh"]


def test_evening_prompt_keeps_the_sunset_tag_only() -> None:
    assert _tags(build_user_prompt(_request("17:15", "18:15"))) == ["biển", "ngắm hoàng hôn"]


def test_prompt_omits_tags_when_every_tag_is_dropped() -> None:
    prompt = build_user_prompt(_request("11:44", "12:30", tags=["bình minh"]))

    assert "dacDiem" not in json.loads(prompt[prompt.index("{") :])["cacMuc"][0]


def test_prompt_keeps_the_place_name_even_when_it_says_sunrise() -> None:
    prompt = build_user_prompt(_request("11:44", "12:30", name="Quán Bình Minh"))

    assert "Quán Bình Minh" in prompt


# ---------- Đầu ra: câu của model ----------


def test_sunrise_sentence_at_midday_is_rejected() -> None:
    request = _request("11:44", "12:30")

    with pytest.raises(DaylightMismatchError):
        parse_model_output(_output(request, "Bạn ghé Bãi biển Mỹ Khê để ngắm bình minh."), request)


def test_sunset_sentence_in_the_morning_is_rejected() -> None:
    request = _request("08:00", "09:00")

    with pytest.raises(DaylightMismatchError):
        parse_model_output(_output(request, "Bạn ghé Bãi biển Mỹ Khê để ngắm hoàng hôn."), request)


def test_sunrise_sentence_at_dawn_is_accepted() -> None:
    request = _request("05:30", "06:30")

    result = parse_model_output(_output(request, "Bạn ghé Bãi biển Mỹ Khê để ngắm bình minh."), request)

    assert "bình minh" in result.items[0].friendly_explanation


def test_sunset_sentence_in_the_evening_is_accepted() -> None:
    request = _request("17:15", "18:15")

    result = parse_model_output(_output(request, "Bạn ghé Bãi biển Mỹ Khê để ngắm hoàng hôn."), request)

    assert "hoàng hôn" in result.items[0].friendly_explanation


def test_place_name_with_sunrise_does_not_reject_the_sentence() -> None:
    request = _request("11:44", "12:30", name="Quán Bình Minh")

    result = parse_model_output(_output(request, "Bạn ăn trưa tại Quán Bình Minh lúc 11:44."), request)

    assert result.items[0].friendly_explanation == "Bạn ăn trưa tại Quán Bình Minh lúc 11:44."


def test_item_next_to_a_sunset_stop_may_refer_to_it() -> None:
    payload = _payload("15:00", "16:00")
    payload["items"][1]["plannedArrivalUtc"] = "2026-10-20T17:15:00+07:00"
    payload["items"][1]["plannedDepartureUtc"] = "2026-10-20T18:15:00+07:00"
    request = ExplanationRequest.model_validate(payload)

    result = parse_model_output(_output(request, "Bạn tắm biển trước khi đón hoàng hôn ở chặng sau."), request)

    assert len(result.items) == 3


# ---------- Qua API ----------


def test_api_retries_with_a_daylight_hint_then_succeeds(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["sunrise", "ok"]

    response = client.post("/v1/explain-itinerary", json=_payload("11:44", "12:30"))

    assert response.status_code == 200, response.text
    assert fake.chat_calls == 2
    assert "Không nhắc bình minh hay hoàng hôn" in fake.last_chat_body["messages"][-1]["content"]


def test_api_english_retry_hint_is_in_english(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["sunset", "ok"]
    payload = _payload("08:00", "09:00")
    payload["language"] = "en"

    assert client.post("/v1/explain-itinerary", json=payload).status_code == 200
    assert "Do not mention sunrise or sunset" in fake.last_chat_body["messages"][-1]["content"]


def test_other_failures_do_not_get_the_daylight_hint(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["cjk", "ok"]

    client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert "bình minh" not in fake.last_chat_body["messages"][-1]["content"]


def test_api_returns_422_when_the_model_keeps_mentioning_sunrise(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "sunrise"

    response = client.post("/v1/explain-itinerary", json=_payload("11:44", "12:30"))

    assert response.status_code == 422
    assert response.json() == {"detail": "The model output was invalid."}
