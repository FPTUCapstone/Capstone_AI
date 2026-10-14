"""Xếp hạng POI theo ngữ nghĩa bằng embedding (thay cho Gemini ở TM-215).

Với mỗi POI ứng viên, so độ tương đồng cosine giữa embedding mô tả POI và:
- embedding của toàn bộ sở thích, và
- embedding của từng sở thích riêng lẻ (để một POI khớp mạnh một sở thích không bị các sở thích khác làm loãng).
Lấy giá trị lớn hơn, đổi sang aiScore 0..1 bằng ánh xạ tuyến tính cố định, cộng thêm một chút nếu sở thích
khớp nguyên từ với danh mục/tag/tên POI. Không cần huấn luyện; embedding của POI được cache.
"""

from __future__ import annotations

import asyncio
import math
import time
import unicodedata
from collections import OrderedDict

from .config import Settings
from .ollama_client import OllamaBadResponseError, OllamaClient, OllamaTimeoutError
from .schemas import MAX_REASON_LENGTH, RankedItem, RankingCandidate, RankingRequest, RankingResponse
from .textutil import normalize_text, restore_diacritics

__all__ = ["RankingService", "candidate_text", "cosine", "normalize_text"]

NEUTRAL_SCORE = 0.5
_EMBEDDING_BATCH_SIZE = 32


def candidate_text(candidate: RankingCandidate) -> str:
    parts = [f"Địa điểm: {candidate.name.strip()}"]
    if candidate.category_name.strip():
        parts.append(f"Loại: {candidate.category_name.strip()}")
    tags = [tag.strip() for tag in candidate.tag_names if tag.strip()]
    if tags:
        parts.append("Đặc điểm: " + ", ".join(tags))
    return ". ".join(parts)


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(math.sumprod(a, a)) * math.sqrt(math.sumprod(b, b))
    return math.sumprod(a, b) / norm if norm > 0 else 0.0


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(math.sumprod(vector, vector))
    return [x / norm for x in vector] if norm > 0 else [0.0] * len(vector)


class EmbeddingCache:
    """Cache LRU trong bộ nhớ: (model, text) -> vector."""

    def __init__(self, capacity: int) -> None:
        self._capacity = max(0, capacity)
        self._items: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

    def get(self, key: tuple[str, str]) -> list[float] | None:
        vector = self._items.get(key)
        if vector is not None:
            self._items.move_to_end(key)
        return vector

    def put(self, key: tuple[str, str], vector: list[float]) -> None:
        if self._capacity == 0:
            return
        self._items[key] = vector
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


class RankingService:
    def __init__(self, client: OllamaClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._cache = EmbeddingCache(settings.embedding_cache_size)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    async def rank(self, request: RankingRequest) -> RankingResponse:
        if not request.candidates:
            return RankingResponse(ranked=[])

        vocabulary = [t for c in request.candidates for t in c.tag_names] + [c.category_name for c in request.candidates]
        tokens = _clean_tokens(restore_diacritics(request.preference_tokens, vocabulary))
        if not tokens:
            # Không có sở thích thì không có cơ sở xếp hạng ngữ nghĩa: trả điểm trung tính cho mọi POI.
            return RankingResponse(
                ranked=[RankedItem(poi_id=c.poi_id, ai_score=NEUTRAL_SCORE, reason=None) for c in request.candidates]
            )

        preference_text = "Sở thích của du khách: " + ", ".join(tokens)
        texts = [preference_text, *tokens, *(candidate_text(c) for c in request.candidates)]
        vectors = await self._embed(texts)
        # Chấm điểm tốn CPU (số POI x số sở thích tích vô hướng): chạy ở thread riêng để không chặn event loop.
        return await asyncio.to_thread(self._score, request.candidates, tokens, vectors)

    def _score(
        self, candidates: list[RankingCandidate], tokens: list[str], vectors: list[list[float]]
    ) -> RankingResponse:
        # Chuẩn hóa mỗi vector đúng một lần; cosine của hai vector đơn vị chỉ còn là tích vô hướng.
        units = [_unit(vector) for vector in vectors]
        preference_unit = units[0]
        token_units = units[1 : 1 + len(tokens)]
        candidate_units = units[1 + len(tokens) :]

        normalized_tokens = [normalize_text(token) for token in tokens]
        ranked: list[RankedItem] = []
        for candidate, unit in zip(candidates, candidate_units):
            whole = math.sumprod(preference_unit, unit)
            per_token = [math.sumprod(token_unit, unit) for token_unit in token_units]
            best_index = max(range(len(per_token)), key=per_token.__getitem__)
            semantic = max(whole, per_token[best_index])

            matched = _lexical_matches(candidate, tokens, normalized_tokens)
            score = self._to_score(semantic) + (self._settings.ranking_lexical_boost if matched else 0.0)
            score = round(min(1.0, max(0.0, score)), 4)
            ranked.append(
                RankedItem(poi_id=candidate.poi_id, ai_score=score, reason=_reason(matched, tokens[best_index], score))
            )

        return RankingResponse(ranked=ranked)

    def _to_score(self, similarity: float) -> float:
        floor = self._settings.ranking_similarity_floor
        ceiling = self._settings.ranking_similarity_ceiling
        return (similarity - floor) / (ceiling - floor)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._settings.embedding_model
        result: list[list[float] | None] = [self._cache.get((model, text)) for text in texts]
        dimensions = {len(vector) for vector in result if vector is not None}
        if len(dimensions) > 1:
            raise OllamaBadResponseError("Embedding vectors have different dimensions.")
        expected_dimension = next(iter(dimensions), None)
        missing = sorted({text for text, vector in zip(texts, result) if vector is None})
        if missing:
            deadline = time.monotonic() + self._settings.embedding_timeout_seconds
            by_text: dict[str, list[float]] = {}
            for start in range(0, len(missing), _EMBEDDING_BATCH_SIZE):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OllamaTimeoutError("Embedding exceeded its time budget.")
                batch = missing[start : start + _EMBEDDING_BATCH_SIZE]
                fresh = await self._client.embed(model, batch, timeout=remaining)
                fresh_dimension = len(fresh[0])
                if expected_dimension is not None and fresh_dimension != expected_dimension:
                    raise OllamaBadResponseError("Embedding vectors have different dimensions.")
                expected_dimension = fresh_dimension
                for text, vector in zip(batch, fresh):
                    by_text[text] = vector
                    self._cache.put((model, text), vector)
            result = [vector if vector is not None else by_text[text] for text, vector in zip(texts, result)]
        return [vector for vector in result if vector is not None]


def _clean_tokens(tokens: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for token in tokens:
        value = " ".join(token.split())
        key = normalize_text(value)
        if value and key not in seen:
            seen.add(key)
            cleaned.append(value)
    return cleaned


def _fold(value: str) -> str:
    """NFC, chữ thường, gộp khoảng trắng; giữ nguyên dấu."""
    return " ".join(unicodedata.normalize("NFC", value).lower().split())


def _contains_words(haystack: str, needle: str) -> bool:
    """Các từ của needle là một dãy từ liền nhau trong haystack (so nguyên từ, không so chuỗi con)."""
    words, run = haystack.split(), needle.split()
    return bool(run) and any(words[i : i + len(run)] == run for i in range(len(words) - len(run) + 1))


def _lexical_matches(candidate: RankingCandidate, tokens: list[str], normalized_tokens: list[str]) -> list[str]:
    fields = [field for field in (candidate.category_name, candidate.name, *candidate.tag_names) if field.strip()]
    folded_fields = [_fold(field) for field in fields]
    normalized_fields = {normalize_text(field) for field in fields}
    matched: list[str] = []
    for original, token in zip(tokens, normalized_tokens):
        if len(token) < 3:
            continue
        folded = _fold(original)
        if folded == token:
            # Vẫn không dấu sau khi khôi phục ("hoa" có thể là hoa/hóa/họa): chỉ khớp khi trùng nguyên một trường
            # sau khi bỏ dấu, giống base scorer bên BE.
            hit = token in normalized_fields
        else:
            hit = any(
                _contains_words(field, folded) or (len(field) >= 3 and _contains_words(folded, field))
                for field in folded_fields
            )
        if hit:
            matched.append(original)
    return matched


def _reason(matched: list[str], best_token: str, score: float) -> str | None:
    if matched:
        reason = "Khớp sở thích: " + ", ".join(matched[:3])
    elif score >= 0.6:
        reason = f"Gần với sở thích “{best_token}”"
    else:
        return None
    return reason[:MAX_REASON_LENGTH]
