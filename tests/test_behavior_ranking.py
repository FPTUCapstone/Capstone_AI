"""Hồ sơ hành vi trong xếp hạng (UC-10 mục 6, ticket 02): POI du khách đã thích kéo điểm các POI giống nó lên,
POI đã bỏ kéo xuống; không có hồ sơ thì kết quả phải y hệt trước khi thêm tính năng."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import ranking
from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from app.ranking import NEUTRAL_SCORE, RankingService
from app.schemas import RankingRequest
from tests.conftest import TEST_KEY
from tests.fake_ollama import FakeOllama
from tests.test_ranking import InstantEmbedder

RANK = "/v1/rank-pois"

CANDIDATES = [
    {"poiId": 1, "name": "Bảo tàng Điêu khắc Chăm", "categoryName": "Bảo tàng", "tagNames": ["văn hóa", "lịch sử"]},
    {"poiId": 2, "name": "Bãi biển Mỹ Khê", "categoryName": "Bãi biển", "tagNames": ["biển", "tắm biển"]},
    {"poiId": 3, "name": "Chợ Hàn", "categoryName": "Chợ", "tagNames": ["ẩm thực", "mua sắm"]},
    {"poiId": 4, "name": "Chùa Linh Ứng", "categoryName": "Chùa", "tagNames": ["tâm linh", "ngắm biển"]},
]
TOKENS = ["van hoa", "bien"]

# Chụp từ code trước khi thêm `behavior` (commit 5fa28b4) với FakeOllama và floor 0.30 / ceiling 0.75 / boost 0.10.
GOLDEN = [
    {"poiId": 1, "aiScore": 0.1034, "reason": "Khớp sở thích: văn hóa"},
    {"poiId": 2, "aiScore": 1.0, "reason": "Khớp sở thích: biển"},
    {"poiId": 3, "aiScore": 0.0, "reason": None},
    {"poiId": 4, "aiScore": 0.0, "reason": "Khớp sở thích: biển"},
]

# POI trong hồ sơ hành vi nằm ngoài danh sách ứng viên (đúng ý đồ của spec §3.3).
LIKED_MUSEUM = {"poiId": 101, "name": "Bảo tàng Đà Nẵng", "categoryName": "Bảo tàng", "tagNames": ["lịch sử", "văn hóa"], "weight": 1.0}
DISLIKED_PAGODA = {"poiId": 102, "name": "Chùa Quán Thế Âm", "categoryName": "Chùa", "tagNames": ["tâm linh"], "weight": 0.7}


@pytest.fixture
def settings(settings: Settings) -> Settings:
    # Ghim các hệ số để golden không đổi khi mặc định đổi.
    return dataclasses.replace(
        settings,
        ranking_similarity_floor=0.30,
        ranking_similarity_ceiling=0.75,
        ranking_lexical_boost=0.10,
        behavior_adjust_weight=0.5,
    )


def rank(client: TestClient, tokens: list[str], behavior: dict | None = None, candidates: list[dict] | None = None) -> list[dict]:
    body: dict = {"preferenceTokens": tokens, "candidates": candidates if candidates is not None else CANDIDATES}
    if behavior is not None:
        body["behavior"] = behavior
    response = client.post(RANK, json=body)
    assert response.status_code == 200, response.text
    return response.json()["ranked"]


def scores(ranked: list[dict]) -> dict[int, float]:
    return {item["poiId"]: item["aiScore"] for item in ranked}


def reasons(ranked: list[dict]) -> dict[int, str | None]:
    return {item["poiId"]: item["reason"] for item in ranked}


def behavior(liked: list[dict] = (), disliked: list[dict] = ()) -> dict:
    return {"liked": list(liked), "disliked": list(disliked)}


# ---------- Không có hồ sơ: y hệt trước ----------


@pytest.mark.parametrize("payload", [None, {"liked": [], "disliked": []}], ids=["absent", "empty"])
def test_without_behavior_the_ranking_is_byte_for_byte_the_old_one(client: TestClient, payload: dict | None) -> None:
    assert rank(client, TOKENS, payload) == GOLDEN


def test_behavior_null_is_accepted_and_ignored(client: TestClient) -> None:
    response = client.post(RANK, json={"preferenceTokens": TOKENS, "candidates": CANDIDATES, "behavior": None})

    assert response.status_code == 200, response.text
    assert response.json()["ranked"] == GOLDEN


# ---------- Thích / bỏ ----------


def test_a_liked_museum_raises_another_museum(client: TestClient) -> None:
    # Sở thích "biển": bảo tàng không khớp gì nên điểm gốc là 0; hồ sơ thích bảo tàng kéo nó lên.
    plain = scores(rank(client, ["bien"]))
    liked = scores(rank(client, ["bien"], behavior(liked=[LIKED_MUSEUM])))

    assert plain[1] == 0.0
    assert liked[1] > plain[1]
    # Bảo tàng được kéo lên nhiều hơn một POI khác loại (chợ).
    assert liked[1] - plain[1] > liked[3] - plain[3]


def test_a_disliked_pagoda_lowers_another_pagoda(client: TestClient) -> None:
    plain = scores(rank(client, ["tam linh"]))
    disliked = scores(rank(client, ["tam linh"], behavior(disliked=[DISLIKED_PAGODA])))

    assert plain[4] > 0.0
    assert disliked[4] < plain[4]


def test_liking_and_disliking_the_same_poi_with_the_same_weight_nets_to_the_plain_score(client: TestClient) -> None:
    plain = rank(client, TOKENS)
    netted = rank(client, TOKENS, behavior(liked=[LIKED_MUSEUM], disliked=[{**LIKED_MUSEUM, "weight": 1.0}]))

    assert scores(netted) == pytest.approx(scores(plain), abs=1e-6)
    assert reasons(netted) == reasons(plain)


def test_heavier_liked_pois_pull_harder(client: TestClient) -> None:
    # Cùng hai POI đã thích; tăng trọng số của bảo tàng thì ứng viên bảo tàng được kéo lên nhiều hơn.
    even = scores(rank(client, ["bien"], behavior(liked=[LIKED_MUSEUM, DISLIKED_PAGODA])))
    museum_heavy = scores(rank(client, ["bien"], behavior(liked=[{**LIKED_MUSEUM, "weight": 3.0}, DISLIKED_PAGODA])))

    assert museum_heavy[1] > even[1]


def test_adjustment_scales_with_behavior_adjust_weight(settings: Settings, fake: FakeOllama) -> None:
    zero = dataclasses.replace(settings, behavior_adjust_weight=1e-9)
    http = httpx.AsyncClient(transport=fake.transport(), base_url=zero.ollama_base_url)
    with TestClient(create_app(zero, http_client=http)) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        ranked = rank(test_client, TOKENS, behavior(liked=[LIKED_MUSEUM], disliked=[DISLIKED_PAGODA]))

    assert scores(ranked) == pytest.approx(scores(GOLDEN), abs=1e-6)


@pytest.mark.parametrize(
    ("side", "moved", "direction"),
    [("liked", 1, 1), ("disliked", 4, -1)],
    ids=["liked-only", "disliked-only"],
)
def test_one_sided_behavior_moves_candidates_around_the_request_average(
    settings: Settings, fake: FakeOllama, side: str, moved: int, direction: int
) -> None:
    # Đo với bge-m3 thật (2026-11-11, 60 ứng viên): hai POI bất kỳ đã giống nhau ở mức nền cao hơn floor, nên nếu
    # không trừ mức trung bình của cả danh sách thì chỉ một POI đã thích cũng đẩy MỌI ứng viên lên ~0,27 (4 POI chạm
    # trần 1,0), còn một POI đã bỏ kéo mọi ứng viên xuống ~0,3 (17/60 về 0): mất phân biệt. Hồ sơ chỉ được dịch chuyển
    # ứng viên so với nhau, tổng dịch chuyển bằng 0.
    gentle = dataclasses.replace(settings, behavior_adjust_weight=0.1)  # nhỏ để không chạm trần/sàn
    http = httpx.AsyncClient(transport=fake.transport(), base_url=gentle.ollama_base_url)
    poi = LIKED_MUSEUM if side == "liked" else DISLIKED_PAGODA
    with TestClient(create_app(gentle, http_client=http)) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        ranked = scores(rank(test_client, [], behavior(**{side: [poi]})))

    shifts = {poi_id: score - NEUTRAL_SCORE for poi_id, score in ranked.items()}
    assert sum(shifts.values()) == pytest.approx(0.0, abs=1e-3)
    assert shifts[moved] * direction > 0
    assert all(shift * direction < 0 for poi_id, shift in shifts.items() if poi_id != moved)


# ---------- Lý do ----------


def test_reason_names_the_liked_poi_when_behavior_dominates(client: TestClient) -> None:
    ranked = reasons(rank(client, ["bien"], behavior(liked=[LIKED_MUSEUM])))

    assert ranked[1] == "Giống Bảo tàng Đà Nẵng"  # trước đó không có lý do
    assert ranked[2] == "Khớp sở thích: biển"  # bãi biển: sở thích vẫn là lý do chính
    assert ranked[4] == "Khớp sở thích: biển"  # chùa chỉ hơi giống bảo tàng: điểm vẫn thấp, không gắn "giống"


def test_reason_is_appended_when_the_preference_reason_exists(client: TestClient) -> None:
    ranked = reasons(rank(client, ["van hoa"], behavior(liked=[LIKED_MUSEUM])))

    assert ranked[1] == "Khớp sở thích: văn hóa · giống Bảo tàng Đà Nẵng"


def test_a_liked_poi_that_is_also_a_candidate_is_not_called_similar_to_itself(client: TestClient) -> None:
    # POI đã thích thường xuất hiện lại trong danh sách ứng viên (cùng thành phố): nó được kéo lên, nhưng lý do
    # không được là "giống" chính nó.
    liked_candidate = {**CANDIDATES[0], "weight": 1.0}
    ranked = rank(client, ["bien"], behavior(liked=[liked_candidate]))

    assert scores(ranked)[1] > 0.0
    assert "giống" not in (reasons(ranked)[1] or "").lower()


def test_reasons_never_name_disliked_pois(client: TestClient) -> None:
    ranked = rank(client, ["tam linh"], behavior(disliked=[DISLIKED_PAGODA]))

    assert not any("Quán Thế Âm" in (item["reason"] or "") for item in ranked)
    assert reasons(ranked)[4] == "Khớp sở thích: tâm linh"  # bị kéo xuống nhưng lý do giữ nguyên


# ---------- Không có sở thích, chỉ có hồ sơ ----------


def test_behavior_alone_ranks_instead_of_returning_neutral_for_everyone(client: TestClient, fake: FakeOllama) -> None:
    ranked = rank(client, [], behavior(liked=[LIKED_MUSEUM]))

    assert {item["aiScore"] for item in ranked} != {NEUTRAL_SCORE}
    assert scores(ranked)[1] > NEUTRAL_SCORE
    assert reasons(ranked)[1] == "Giống Bảo tàng Đà Nẵng"
    assert reasons(ranked)[2] is None  # bãi biển chỉ nhích nhẹ quanh điểm trung tính: chưa đủ để nêu lý do
    assert fake.embed_calls > 0


def test_no_tokens_and_no_behavior_still_returns_neutral_without_calling_ollama(client: TestClient, fake: FakeOllama) -> None:
    ranked = rank(client, [], behavior())

    assert {item["aiScore"] for item in ranked} == {NEUTRAL_SCORE}
    assert fake.embed_calls == 0


# ---------- Giới hạn đầu vào ----------


def test_behavior_lists_keep_their_first_50_entries() -> None:
    request = RankingRequest.model_validate(
        {
            "preferenceTokens": [],
            "candidates": CANDIDATES,
            "behavior": {
                "liked": [{**LIKED_MUSEUM, "poiId": n} for n in range(60)],
                "disliked": [{**DISLIKED_PAGODA, "poiId": n} for n in range(60)],
            },
        }
    )

    assert [poi.poi_id for poi in request.behavior.liked] == list(range(50))
    assert [poi.poi_id for poi in request.behavior.disliked] == list(range(50))


def test_oversized_behavior_lists_are_clipped_not_rejected(client: TestClient, fake: FakeOllama) -> None:
    liked = [{**LIKED_MUSEUM, "poiId": n, "name": f"Bảo tàng {n}"} for n in range(60)]

    ranked = rank(client, TOKENS, behavior(liked=liked))

    assert [item["poiId"] for item in ranked] == [1, 2, 3, 4]
    assert fake.embedded_texts == 1 + len(TOKENS) + len(CANDIDATES) + 50


@pytest.mark.parametrize("weight", [0, -0.5])
def test_non_positive_weight_is_rejected(client: TestClient, fake: FakeOllama, weight: float) -> None:
    body = {"preferenceTokens": TOKENS, "candidates": CANDIDATES, "behavior": behavior(liked=[{**LIKED_MUSEUM, "weight": weight}])}

    assert client.post(RANK, json=body).status_code == 422
    assert fake.embed_calls == 0


def test_behavior_poi_strings_have_the_candidate_length_limits(client: TestClient) -> None:
    body = {"preferenceTokens": TOKENS, "candidates": CANDIDATES, "behavior": behavior(liked=[{**LIKED_MUSEUM, "name": "x" * 401}])}

    assert client.post(RANK, json=body).status_code == 422


# ---------- Cache embedding ----------


def test_behavior_embeddings_are_cached_between_requests(client: TestClient, fake: FakeOllama) -> None:
    profile = behavior(liked=[LIKED_MUSEUM], disliked=[DISLIKED_PAGODA])
    rank(client, TOKENS, profile)
    first = fake.embedded_texts
    rank(client, TOKENS, profile)

    assert first == 1 + len(TOKENS) + len(CANDIDATES) + 2
    assert fake.embedded_texts == first


def test_a_behavior_poi_that_is_also_a_candidate_is_embedded_once(client: TestClient, fake: FakeOllama) -> None:
    rank(client, TOKENS, behavior(liked=[{**CANDIDATES[0], "weight": 1.0}]))

    assert fake.embedded_texts == 1 + len(TOKENS) + len(CANDIDATES)


# ---------- Chấm điểm vẫn chạy ngoài event loop ----------


def test_behavior_scoring_runs_off_the_event_loop_thread(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    threads: set[int] = set()
    original = ranking._unit

    def spy(vector):
        threads.add(threading.get_ident())
        return original(vector)

    monkeypatch.setattr(ranking, "_unit", spy)
    service = RankingService(InstantEmbedder(), settings)
    request = RankingRequest.model_validate({"preferenceTokens": [], "candidates": CANDIDATES, "behavior": behavior(liked=[LIKED_MUSEUM])})

    async def run() -> int:
        await service.rank(request)
        return threading.get_ident()

    loop_thread = asyncio.run(run())

    assert threads and loop_thread not in threads


# ---------- Cấu hình và tài liệu ----------


@pytest.mark.parametrize(("raw", "expected"), [(None, 0.5), ("0.8", 0.8)])
def test_behavior_adjust_weight_is_read_from_env(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float) -> None:
    if raw is None:
        monkeypatch.delenv("BEHAVIOR_ADJUST_WEIGHT", raising=False)
    else:
        monkeypatch.setenv("BEHAVIOR_ADJUST_WEIGHT", raw)

    assert Settings.from_env().behavior_adjust_weight == expected


@pytest.mark.parametrize("value", [0.0, -0.5])
def test_non_positive_behavior_adjust_weight_is_rejected(settings: Settings, value: float) -> None:
    with pytest.raises(RuntimeError, match="BEHAVIOR_ADJUST_WEIGHT"):
        create_app(dataclasses.replace(settings, behavior_adjust_weight=value))


def test_docs_describe_the_behavior_field_and_its_weight() -> None:
    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    env_example = (root / ".env.example").read_text(encoding="utf-8").splitlines()

    assert '"behavior"' in readme and "BEHAVIOR_ADJUST_WEIGHT" in readme
    assert "BEHAVIOR_ADJUST_WEIGHT=0.5" in env_example
