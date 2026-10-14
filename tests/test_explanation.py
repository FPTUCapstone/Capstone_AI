from __future__ import annotations

from fastapi.testclient import TestClient

from app.prompts import build_messages, build_user_prompt, response_schema
from app.schemas import ExplanationRequest
from tests.conftest import itinerary_payload
from tests.fake_ollama import FakeOllama


def explain(client: TestClient, payload: dict | None = None):
    return client.post("/v1/explain-itinerary", json=payload or itinerary_payload())


def test_returns_one_vietnamese_explanation_per_item_with_input_ids(client: TestClient) -> None:
    response = explain(client)

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [(i["sequenceNo"], i["poiId"]) for i in items] == [(1, 12), (2, None), (3, 28)]
    assert all(set(i) == {"sequenceNo", "poiId", "friendlyExplanation"} for i in items)
    assert all(0 < len(i["friendlyExplanation"]) <= 500 for i in items)


def test_asks_ollama_for_structured_json_without_thinking(client: TestClient, fake: FakeOllama) -> None:
    explain(client)

    body = fake.last_chat_body
    assert body["think"] is False
    assert body["stream"] is False
    assert body["format"]["properties"]["items"]["minItems"] == 3
    assert body["model"] == "qwen3:1.7b"


def test_misnumbered_items_are_aligned_by_position(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "misnumbered"

    items = explain(client).json()["items"]

    assert [i["sequenceNo"] for i in items] == [1, 2, 3]


def test_chinese_output_is_rejected_and_retried(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["cjk", "ok"]

    response = explain(client)

    assert response.status_code == 200
    assert fake.chat_calls == 2
    assert "Lưu ý: lần trước" in fake.last_chat_body["messages"][-1]["content"]


def test_think_block_is_stripped(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "with_think"

    assert explain(client).status_code == 200


def test_persistently_invalid_output_returns_422_so_backend_does_not_retry(
    client: TestClient, fake: FakeOllama
) -> None:
    fake.chat_mode = "missing_item"

    response = explain(client)

    assert response.status_code == 422
    assert response.json() == {"detail": "The model output was invalid."}
    assert fake.chat_calls == 2


def test_non_json_model_output_returns_422(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "not_json"

    assert explain(client).status_code == 422


def test_overlong_explanations_are_trimmed_to_500_characters(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "too_long"

    items = explain(client).json()["items"]

    assert all(len(i["friendlyExplanation"]) <= 500 for i in items)
    assert all(i["friendlyExplanation"].endswith(".") for i in items)


def test_prompt_uses_local_time_and_vietnamese_labels() -> None:
    prompt = build_user_prompt(ExplanationRequest.model_validate(itinerary_payload()))

    assert '"den":"08:30"' in prompt  # 01:30 UTC = 08:30 giờ Việt Nam
    assert "Bảo tàng Điêu khắc Chăm" in prompt
    assert "nghỉ ngơi" in prompt


def test_response_schema_pins_the_item_count() -> None:
    schema = response_schema(4)

    assert schema["properties"]["items"]["minItems"] == 4
    assert schema["properties"]["items"]["maxItems"] == 4


def test_prompt_restores_diacritics_of_accentless_preferences() -> None:
    payload = itinerary_payload()
    payload["context"]["preferenceTokens"] = ["am thuc", "van hoa"]  # đúng như BE gửi sau khi chuẩn hóa

    prompt = build_user_prompt(ExplanationRequest.model_validate(payload))

    assert '"soThich":["ẩm thực","văn hóa"]' in prompt


# ---------- Tiếng Anh (language = "en") ----------


def _english_payload() -> dict:
    payload = itinerary_payload()
    payload["language"] = "en"
    return payload


def test_language_defaults_to_vietnamese_when_the_backend_does_not_send_it() -> None:
    assert ExplanationRequest.model_validate(itinerary_payload()).language == "vi"


def test_english_request_uses_an_english_prompt_with_the_same_data() -> None:
    request = ExplanationRequest.model_validate(_english_payload())
    system, user = build_messages(request)

    assert "Write only in English" in system
    assert "tiếng Việt" not in system
    assert '"arrival":"08:30"' in user  # giờ địa phương như bản tiếng Việt
    assert '"kind":"rest"' in user and '"name":"Free time"' in user
    assert "Bảo tàng Điêu khắc Chăm" in user  # tên riêng giữ nguyên


def test_vietnamese_prompt_is_unchanged_by_the_language_option() -> None:
    system, user = build_messages(ExplanationRequest.model_validate(itinerary_payload()))

    assert "Chỉ viết bằng tiếng Việt" in system
    assert '"den":"08:30"' in user


def test_api_explains_in_english(client: TestClient, fake: FakeOllama) -> None:
    response = explain(client, _english_payload())

    assert response.status_code == 200, response.text
    assert "Write only in English" in fake.last_chat_body["messages"][0]["content"]


def test_api_rejects_an_unsupported_language(client: TestClient) -> None:
    payload = itinerary_payload()
    payload["language"] = "fr"

    assert explain(client, payload).status_code == 422


def test_english_retry_hint_is_in_english(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["cjk", "ok"]

    assert explain(client, _english_payload()).status_code == 200
    assert "Note: the previous output was invalid" in fake.last_chat_body["messages"][-1]["content"]
