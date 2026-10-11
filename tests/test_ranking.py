import asyncio

from app.config import Settings
from app.ranking import Ranker, cosine, similarity_to_score
from app.schemas import RankPoisRequest
from tests.fake_ollama import FakeOllama


def test_similarity_to_score_clamps_and_stretches():
    assert similarity_to_score(0.1, 0.3, 0.7) == 0.0
    assert similarity_to_score(0.9, 0.3, 0.7) == 1.0
    assert similarity_to_score(0.5, 0.3, 0.7) == 0.5


def test_cosine_handles_zero_vector():
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_scores_are_in_range_and_keep_input_order(client, rank_body):
    r = client.post("/v1/rank-pois", json=rank_body).json()["ranked"]
    assert [x["poiId"] for x in r] == [c["poiId"] for c in rank_body["candidates"]]
    assert all(0.0 <= x["aiScore"] <= 1.0 for x in r)


def test_matching_poi_outranks_unrelated(client, rank_body):
    r = {x["poiId"]: x for x in client.post("/v1/rank-pois", json=rank_body).json()["ranked"]}
    assert r[5]["aiScore"] > r[6]["aiScore"]  # bảo tàng (văn hóa) > bãi biển
    assert r[5]["reason"] == "Khớp sở thích: văn hóa"
    assert r[6]["reason"] is None


def test_no_preferences_gives_zero_without_calling_ollama(settings, rank_body):
    fake = FakeOllama()
    rank_body["preferenceTokens"] = []
    res = asyncio.run(Ranker(fake, settings).rank(RankPoisRequest.model_validate(rank_body)))
    assert all(x.ai_score == 0.0 for x in res.ranked)
    assert fake.embed_calls == []


def test_unaccented_preferences_still_match(settings, rank_body):
    rank_body["preferenceTokens"] = ["van hoa"]
    res = asyncio.run(Ranker(FakeOllama(), settings).rank(RankPoisRequest.model_validate(rank_body)))
    by_id = {x.poi_id: x for x in res.ranked}
    assert by_id[5].reason == "Khớp sở thích: văn hóa"


def test_embedding_cache_avoids_repeat_calls(settings, rank_body):
    fake = FakeOllama()
    ranker = Ranker(fake, settings)
    req = RankPoisRequest.model_validate(rank_body)
    asyncio.run(ranker.rank(req))
    asyncio.run(ranker.rank(req))
    assert len(fake.embed_calls) == 1


def test_cache_respects_size_limit(rank_body):
    fake = FakeOllama()
    ranker = Ranker(fake, Settings(embed_cache_size=5))
    asyncio.run(ranker.rank(RankPoisRequest.model_validate(rank_body)))
    assert len(ranker._cache) == 5
