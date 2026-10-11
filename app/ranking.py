"""Xếp hạng POI: độ giống cosine giữa embedding sở thích và embedding POI -> aiScore 0..1.

AI chỉ cho điểm; giờ mở cửa, ngân sách, thời gian di chuyển do CSP bên BE quyết định (TM-216).
"""
from __future__ import annotations

import math
from collections import OrderedDict

from .config import Settings
from .ollama_client import LlmClient
from .schemas import PoiCandidate, RankedPoi, RankPoisRequest, RankPoisResponse
from .textutil import build_accent_map, normalize, restore_accents


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def similarity_to_score(sim: float, floor: float, ceiling: float) -> float:
    """Kéo giãn khoảng [floor, ceiling] về [0, 1] để điểm không dồn cục."""
    if ceiling <= floor:
        return max(0.0, min(1.0, sim))
    return round(max(0.0, min(1.0, (sim - floor) / (ceiling - floor))), 4)


def poi_text(c: PoiCandidate) -> str:
    parts = [c.name]
    if c.category_name:
        parts.append(c.category_name)
    parts.extend(c.tag_names)
    return ". ".join(parts)


class Ranker:
    def __init__(self, client: LlmClient, settings: Settings) -> None:
        self._client = client
        self._s = settings
        self._cache: OrderedDict[str, list[float]] = OrderedDict()  # mất khi khởi động lại

    async def _embed_all(self, texts: list[str]) -> list[list[float]]:
        found = {t: self._cache[t] for t in texts if t in self._cache}
        missing = list(dict.fromkeys(t for t in texts if t not in found))
        if missing:
            found.update(zip(missing, await self._client.embed(missing)))
        # Cập nhật cache sau khi đã lấy đủ vector, để eviction không làm mất dữ liệu của request này.
        for t in found:
            self._cache[t] = found[t]
            self._cache.move_to_end(t)
        while len(self._cache) > self._s.embed_cache_size:
            self._cache.popitem(last=False)
        return [found[t] for t in texts]

    async def rank(self, req: RankPoisRequest) -> RankPoisResponse:
        if not req.candidates:
            return RankPoisResponse(ranked=[])

        accent_map = build_accent_map(
            s for c in req.candidates for s in (c.category_name, *c.tag_names)
        )
        prefs = [restore_accents(t, accent_map) for t in req.preference_tokens if t.strip()]

        if not prefs:
            return RankPoisResponse(
                ranked=[RankedPoi(poi_id=c.poi_id, ai_score=0.0) for c in req.candidates]
            )

        pref_text = ", ".join(prefs)
        texts = [pref_text] + [poi_text(c) for c in req.candidates]
        vectors = await self._embed_all(texts)
        pref_vec, poi_vecs = vectors[0], vectors[1:]

        ranked = []
        for cand, vec in zip(req.candidates, poi_vecs):
            score = similarity_to_score(
                cosine(pref_vec, vec),
                self._s.ranking_similarity_floor,
                self._s.ranking_similarity_ceiling,
            )
            ranked.append(RankedPoi(poi_id=cand.poi_id, ai_score=score, reason=_reason(prefs, cand)))
        return RankPoisResponse(ranked=ranked)


def _reason(prefs: list[str], cand: PoiCandidate) -> str | None:
    haystack = {normalize(t) for t in cand.tag_names}
    if cand.category_name:
        haystack.add(normalize(cand.category_name))
    matched = [p for p in prefs if normalize(p) in haystack]
    return f"Khớp sở thích: {', '.join(matched)}" if matched else None
