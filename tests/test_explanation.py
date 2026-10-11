import pytest
from fastapi.testclient import TestClient

from app.explanation import parse_explanations
from app.main import create_app
from tests.fake_ollama import FakeOllama, explain_reply

FULL = explain_reply((1, "một"), (2, "hai"), (3, "ba"), (4, "bốn"))


def _post(settings, fake, body):
    with TestClient(create_app(settings, fake), headers={"X-TripMate-Ai-Key": "test-key"}) as c:
        return c.post("/v1/explain-itinerary", json=body)


def test_parse_ok():
    assert parse_explanations(explain_reply((1, "x")), {1}) == {1: "x"}


def test_parse_strips_think_block_and_prose():
    raw = '<think>hmm</think>Đây là kết quả: ' + explain_reply((1, "x")) + " xong"
    assert parse_explanations(raw, {1}) == {1: "x"}


@pytest.mark.parametrize(
    "raw",
    ["not json", "[]", '{"items": "x"}', explain_reply((1, "x")), explain_reply((1, " "), (2, "y"))],
)
def test_parse_rejects_bad_output(raw):
    with pytest.raises(ValueError):
        parse_explanations(raw, {1, 2})


def test_ignores_unknown_sequence_numbers():
    assert parse_explanations(explain_reply((1, "x"), (99, "z")), {1}) == {1: "x"}


def test_retries_once_then_succeeds(settings, explain_body):
    fake = FakeOllama(["garbage", FULL])
    r = _post(settings, fake, explain_body)
    assert r.status_code == 200
    assert len(fake.chat_calls) == 2
    assert "Lần trả lời trước không hợp lệ" in fake.chat_calls[1][1]


def test_gives_502_after_retries_exhausted(settings, explain_body):
    r = _post(settings, FakeOllama(["garbage", "still garbage"]), explain_body)
    assert r.status_code == 502


def test_prompt_converts_utc_to_vietnam_time(settings, explain_body):
    fake = FakeOllama([FULL])
    _post(settings, fake, explain_body)
    user = fake.chat_calls[0][1]
    assert "08:30-09:30" in user  # 01:30Z -> 8:30 giờ VN
    assert "[nghỉ]" in user


def test_rest_item_has_null_poi_id(settings, explain_body):
    items = _post(settings, FakeOllama([FULL]), explain_body).json()["items"]
    assert items[2]["poiId"] is None
    assert [i["sequenceNo"] for i in items] == [1, 2, 3, 4]


def test_unknown_timezone_falls_back(settings, explain_body):
    explain_body["context"]["timeZoneId"] = "Mars/Olympus"
    fake = FakeOllama([FULL])
    assert _post(settings, fake, explain_body).status_code == 200
    assert "08:30-09:30" in fake.chat_calls[0][1]


def test_empty_items_is_422(settings, explain_body):
    explain_body["items"] = []
    assert _post(settings, FakeOllama(), explain_body).status_code == 422
