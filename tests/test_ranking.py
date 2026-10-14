from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app import ranking
from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from app.ranking import RankingService, cosine, normalize_text
from app.schemas import RankingRequest
from tests.conftest import TEST_KEY
from tests.fake_ollama import FakeOllama, fake_embedding

CANDIDATES = [
    {"poiId": 1, "name": "Bảo tàng Điêu khắc Chăm", "categoryName": "Bảo tàng", "tagNames": ["văn hóa", "lịch sử"]},
    {"poiId": 2, "name": "Bãi biển Mỹ Khê", "categoryName": "Bãi biển", "tagNames": ["biển", "tắm biển"]},
    {"poiId": 3, "name": "Chợ Hàn", "categoryName": "Chợ", "tagNames": ["ẩm thực", "mua sắm"]},
]

# Đúng dạng BE gửi (TravelerPreferenceScoring.NormalizePreferenceToken): bỏ dấu, chữ thường.
MIXED = ["am thuc", "leo nui", "chup anh"]


def rank(client: TestClient, tokens: list[str], candidates: list[dict] | None = None) -> dict:
    response = client.post(
        "/v1/rank-pois",
        json={"preferenceTokens": tokens, "candidates": candidates if candidates is not None else CANDIDATES},
    )
    assert response.status_code == 200, response.text
    return response.json()


def scores(client: TestClient, tokens: list[str], candidates: list[dict] | None = None) -> dict[int, float]:
    return {item["poiId"]: item["aiScore"] for item in rank(client, tokens, candidates)["ranked"]}


def poi(poi_id: int, name: str, category: str, tags: list[str]) -> dict:
    return {"poiId": poi_id, "name": name, "categoryName": category, "tagNames": tags}


@pytest.fixture
def semantic_only_client(settings: Settings, fake: FakeOllama) -> Iterator[TestClient]:
    """Tắt điểm cộng khớp từ khóa, chỉ còn điểm ngữ nghĩa."""
    no_boost = dataclasses.replace(settings, ranking_lexical_boost=0.0)
    http = httpx.AsyncClient(transport=fake.transport(), base_url=no_boost.ollama_base_url)
    with TestClient(create_app(no_boost, http_client=http)) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        yield test_client


def test_returns_one_score_per_candidate_in_range_and_in_input_order(client: TestClient) -> None:
    ranked = rank(client, ["văn hóa", "lịch sử"])["ranked"]

    assert [item["poiId"] for item in ranked] == [1, 2, 3]
    assert all(0.0 <= item["aiScore"] <= 1.0 for item in ranked)


def test_matching_poi_scores_higher_and_gets_a_reason(client: TestClient) -> None:
    ranked = {item["poiId"]: item for item in rank(client, ["văn hóa", "lịch sử"])["ranked"]}

    assert ranked[1]["aiScore"] > ranked[2]["aiScore"]
    assert ranked[1]["aiScore"] > ranked[3]["aiScore"]
    assert ranked[1]["reason"].startswith("Khớp sở thích")


def test_one_strong_preference_is_not_diluted_by_others(client: TestClient) -> None:
    ranked = scores(client, ["ẩm thực", "leo núi", "chụp ảnh"])

    assert ranked[3] > max(ranked[1], ranked[2])


def test_one_strong_preference_keeps_its_full_semantic_score(semantic_only_client: TestClient) -> None:
    # Lấy max theo từng sở thích: thêm sở thích không liên quan không làm giảm điểm của Chợ Hàn.
    alone = scores(semantic_only_client, ["am thuc"])[3]

    assert alone > 0.0
    assert scores(semantic_only_client, MIXED)[3] == alone


def test_a_poi_score_does_not_depend_on_the_other_candidates(client: TestClient) -> None:
    # aiScore là ánh xạ tuyến tính cố định, không chuẩn hóa theo request (BE dùng giá trị tuyệt đối).
    # Dùng sở thích có dấu: khôi phục dấu dựa vào tag của cả request, ở đây chỉ kiểm phần chấm điểm.
    tokens = ["ẩm thực", "leo núi", "chụp ảnh"]
    in_pool = scores(client, tokens)

    for candidate in CANDIDATES:
        assert scores(client, tokens, [candidate]) == {candidate["poiId"]: in_pool[candidate["poiId"]]}


def test_without_preferences_every_poi_gets_a_neutral_score(client: TestClient, fake: FakeOllama) -> None:
    ranked = rank(client, ["  ", ""])["ranked"]

    assert {item["aiScore"] for item in ranked} == {0.5}
    assert fake.embed_calls == 0


def test_empty_candidate_list_returns_empty_result(client: TestClient) -> None:
    assert rank(client, ["biển"], candidates=[]) == {"ranked": []}


def test_poi_embeddings_are_cached_between_requests(client: TestClient, fake: FakeOllama) -> None:
    rank(client, ["biển"])
    first = fake.embedded_texts
    rank(client, ["biển"])

    assert first == 1 + 1 + len(CANDIDATES)
    assert fake.embedded_texts == first  # lần hai lấy hết từ cache


def test_successful_embedding_batches_are_cached_before_a_later_batch_times_out(settings: Settings) -> None:
    embedded_batches: list[list[str]] = []
    timeouts: list[float] = []

    async def embed_with_one_timeout(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        inputs = json.loads(request.content)["input"]
        embedded_batches.append(inputs)
        timeouts.append(request.extensions["timeout"]["read"])
        if len(embedded_batches) == 2:
            raise httpx.ReadTimeout("slow", request=request)
        await asyncio.sleep(0.01)
        return httpx.Response(200, json={"embeddings": [fake_embedding(text) for text in inputs]})

    candidates = [poi(index, f"POI {index}", "Danh mục", [f"tag {index}"]) for index in range(1, 36)]
    http = httpx.AsyncClient(transport=httpx.MockTransport(embed_with_one_timeout), base_url=settings.ollama_base_url)
    with TestClient(create_app(settings, http_client=http)) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        payload = {"preferenceTokens": ["biển"], "candidates": candidates}

        first = test_client.post("/v1/rank-pois", json=payload)
        second = test_client.post("/v1/rank-pois", json=payload)

    assert first.status_code == 504
    assert second.status_code == 200, second.text
    assert len(embedded_batches) == 3
    assert len(embedded_batches[0]) == 32
    assert embedded_batches[2] == embedded_batches[1]
    assert timeouts[1] < timeouts[0]


def test_embedding_dimensions_must_match_across_batches(settings: Settings) -> None:
    calls = 0

    async def embed_with_different_dimensions(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        inputs = json.loads(request.content)["input"]
        dimension = 2 if calls == 1 else 3
        return httpx.Response(200, json={"embeddings": [[1.0] * dimension for _ in inputs]})

    candidates = [poi(index, f"POI {index}", "Danh mục", [f"tag {index}"]) for index in range(1, 36)]
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(embed_with_different_dimensions), base_url=settings.ollama_base_url
    )
    with TestClient(create_app(settings, http_client=http), raise_server_exceptions=False) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        response = test_client.post(
            "/v1/rank-pois", json={"preferenceTokens": ["biển"], "candidates": candidates}
        )

    assert response.status_code == 502


def test_scores_are_deterministic(client: TestClient) -> None:
    assert rank(client, ["biển", "ẩm thực"]) == rank(client, ["biển", "ẩm thực"])


def test_normalize_text_strips_vietnamese_diacritics() -> None:
    assert normalize_text("  Ẩm  Thực Đà Nẵng ") == "am thuc da nang"


def test_accentless_preferences_from_backend_are_restored_from_poi_tags(client: TestClient) -> None:
    # BE gửi sở thích đã bỏ dấu ("van hoa"); service dùng lại bản có dấu từ tag của POI.
    ranked = {item["poiId"]: item for item in rank(client, ["van hoa", "am thuc"])["ranked"]}

    assert ranked[1]["reason"] == "Khớp sở thích: văn hóa"
    assert ranked[3]["reason"] == "Khớp sở thích: ẩm thực"


def test_a_preference_that_cannot_be_restored_still_gets_a_valid_ranking(client: TestClient) -> None:
    # Không tag/danh mục nào là "chụp ảnh": sở thích giữ nguyên dạng không dấu khi embed.
    ranked = rank(client, ["chup anh"])["ranked"]

    assert [item["poiId"] for item in ranked] == [1, 2, 3]
    assert all(0.0 <= item["aiScore"] <= 1.0 for item in ranked)
    assert not any((item["reason"] or "").startswith("Khớp sở thích") for item in ranked)


# ---------- Khớp từ khóa theo nguyên từ ----------


@pytest.mark.parametrize(
    ("token", "candidates"),
    [
        # "cho" được khôi phục thành "chợ" nhờ POI 2, nhưng "trò chơi" không có chữ "chợ".
        ("cho", [poi(1, "Công viên Châu Á", "Công viên giải trí", ["trò chơi"]), poi(2, "Chợ Hàn", "Chợ", ["chợ"])]),
        # Không khôi phục được: sở thích không dấu chỉ khớp khi trùng nguyên một tag/danh mục/tên.
        ("hoa", [poi(1, "Bảo tàng Đà Nẵng", "Bảo tàng", ["văn hóa"])]),
        ("song", [poi(1, "Cầu Rồng", "Công trình", ["sống ảo"]), poi(2, "Du thuyền", "Du thuyền", ["sông"])]),
        ("tra", [poi(1, "Bán đảo Sơn Trà", "Thiên nhiên", ["rừng", "ngắm cảnh"])]),
        ("bien", [poi(1, "Khu du lịch Biên Hòa", "Khu du lịch", ["vui chơi"]), poi(2, "Mỹ Khê", "Bãi biển", ["biển"])]),
    ],
    ids=["cho-tro-choi", "hoa-van-hoa", "song-song-ao", "tra-son-tra", "bien-bien-hoa"],
)
def test_accentless_homograph_is_not_a_lexical_match(client: TestClient, token: str, candidates: list[dict]) -> None:
    ranked = rank(client, [token], candidates)["ranked"]

    assert not (ranked[0]["reason"] or "").startswith("Khớp sở thích")
    for decoy in ranked[1:]:  # POI mồi có đúng chữ đó: vẫn khớp
        assert decoy["reason"].startswith("Khớp sở thích")


def test_restored_preference_still_matches_a_word_inside_a_tag(client: TestClient) -> None:
    candidates = [poi(1, "Chùa Linh Ứng", "Chùa", ["tâm linh", "ngắm biển"]), poi(2, "Mỹ Khê", "Bãi biển", ["biển"])]

    ranked = rank(client, ["bien"], candidates)["ranked"]

    assert ranked[0]["reason"] == "Khớp sở thích: biển"


# ---------- Chấm điểm không chặn event loop ----------


class InstantEmbedder:
    """Client embed giả trả vector ngay, không qua HTTP."""

    async def embed(self, model: str, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        return [fake_embedding(text) for text in texts]


def _rank_directly(settings: Settings) -> tuple[int, int]:
    service = RankingService(InstantEmbedder(), settings)
    request = RankingRequest.model_validate({"preferenceTokens": MIXED, "candidates": CANDIDATES})

    async def run() -> tuple[int, int]:
        response = await service.rank(request)
        return threading.get_ident(), len(response.ranked)

    return asyncio.run(run())


def test_scoring_runs_off_the_event_loop_thread(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    threads: set[int] = set()
    original = ranking._lexical_matches

    def spy(*args):
        threads.add(threading.get_ident())
        return original(*args)

    monkeypatch.setattr(ranking, "_lexical_matches", spy)

    loop_thread, count = _rank_directly(settings)

    assert count == len(CANDIDATES)
    assert threads and loop_thread not in threads


def test_each_vector_is_normalized_once(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    original = ranking._unit

    def counting(vector):
        nonlocal calls
        calls += 1
        return original(vector)

    monkeypatch.setattr(ranking, "_unit", counting)

    _rank_directly(settings)

    assert calls == 1 + len(MIXED) + len(CANDIDATES)  # câu sở thích + từng sở thích + từng POI


def test_cosine_of_parallel_orthogonal_and_zero_vectors() -> None:
    assert cosine([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 2.0]) == 0.0
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_accentless_preferences_reach_the_embedding_model_with_their_accents(client, fake) -> None:
    # Bài đo GPU 2026-10-12: BE gửi "bien", "am thuc"; không POI nào có tag trùng chữ, nên trước đây model embedding
    # nhận chữ không dấu và xếp hạng gần như ngẫu nhiên.
    candidates = [{"poiId": 1, "name": "Holiday Beach Club", "categoryName": "Bar", "tagNames": ["nightlife"]}]
    response = client.post("/v1/rank-pois", json={"preferenceTokens": ["bien", "am thuc"], "candidates": candidates})

    assert response.status_code == 200, response.text
    embedded = " ".join(fake.last_embed_body["input"])
    assert "biển" in embedded and "ẩm thực" in embedded
