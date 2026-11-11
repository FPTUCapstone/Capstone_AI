"""Xếp hạng POI theo ngữ nghĩa bằng embedding (thay cho Gemini ở TM-215).

Với mỗi POI ứng viên, so độ tương đồng cosine giữa embedding mô tả POI và:
- embedding của toàn bộ sở thích, và
- embedding của từng sở thích riêng lẻ (để một POI khớp mạnh một sở thích không bị các sở thích khác làm loãng).
Lấy giá trị lớn hơn, đổi sang aiScore 0..1 bằng ánh xạ tuyến tính cố định, cộng thêm một chút nếu sở thích
khớp nguyên từ với danh mục/tag/tên POI. Không cần huấn luyện; embedding của POI được cache.

Hồ sơ hành vi (UC-10 mục 6): BE gửi thêm POI du khách đã thích/bỏ kèm trọng số. Điểm gốc ở trên được cộng
γ·(độ lệch − độ lệch trung bình của các ứng viên), với độ lệch = giống POI đã thích − giống POI đã bỏ và "giống" là
trung bình có trọng số của cùng ánh xạ cosine. Hồ sơ vì thế chỉ dịch chuyển ứng viên so với nhau (tổng bằng 0).
"""

from __future__ import annotations

import asyncio
import math
import time
import unicodedata
from collections import OrderedDict

from .config import Settings
from .ollama_client import OllamaBadResponseError, OllamaClient, OllamaTimeoutError
from .schemas import MAX_REASON_LENGTH, BehaviorPoi, RankedItem, RankingCandidate, RankingRequest, RankingResponse
from .textutil import normalize_text, restore_diacritics

__all__ = ["RankingService", "candidate_text", "cosine", "normalize_text"]

NEUTRAL_SCORE = 0.5
# Dưới mức này không nêu lý do ngữ nghĩa "Gần với sở thích": điểm thấp thì lý do vô nghĩa.
_REASON_MIN_SCORE = 0.6
# Hồ sơ hành vi phải đẩy điểm lên ít nhất chừng này mới nêu "giống <POI đã thích>": nhích nhẹ thì không phải lý do.
_REASON_MIN_ADJUSTMENT = 0.1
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
        liked = request.behavior.liked if request.behavior else []
        disliked = request.behavior.disliked if request.behavior else []
        if not tokens and not liked and not disliked:
            # Không có sở thích lẫn hồ sơ hành vi thì không có cơ sở xếp hạng ngữ nghĩa: điểm trung tính cho mọi POI.
            return RankingResponse(
                ranked=[RankedItem(poi_id=c.poi_id, ai_score=NEUTRAL_SCORE, reason=None) for c in request.candidates]
            )

        # Không có sở thích thì chỉ embed POI; POI trong hồ sơ dùng cùng văn bản với ứng viên để dùng chung cache.
        preference_texts = ["Sở thích của du khách: " + ", ".join(tokens), *tokens] if tokens else []
        texts = [*preference_texts, *(candidate_text(c) for c in (*request.candidates, *liked, *disliked))]
        vectors = await self._embed(texts)
        # Chấm điểm tốn CPU (số POI x (số sở thích + số POI trong hồ sơ) tích vô hướng): chạy ở thread riêng để không
        # chặn event loop.
        return await asyncio.to_thread(self._score, request.candidates, tokens, liked, disliked, vectors)

    def _score(
        self,
        candidates: list[RankingCandidate],
        tokens: list[str],
        liked: list[BehaviorPoi],
        disliked: list[BehaviorPoi],
        vectors: list[list[float]],
    ) -> RankingResponse:
        # Chuẩn hóa mỗi vector đúng một lần; cosine của hai vector đơn vị chỉ còn là tích vô hướng.
        # Thứ tự khớp `texts` trong rank(): [câu sở thích, từng sở thích,] ứng viên, POI đã thích, POI đã bỏ.
        units = [_unit(vector) for vector in vectors]
        offset = 1 + len(tokens) if tokens else 0
        token_units = units[1:offset]
        candidate_units = units[offset : offset + len(candidates)]
        liked_units = units[offset + len(candidates) : offset + len(candidates) + len(liked)]
        disliked_units = units[offset + len(candidates) + len(liked) :]
        # Tâm có trọng số của mỗi tập: ánh xạ cosine -> điểm là tuyến tính nên điểm so với tâm bằng trung bình có trọng
        # số của điểm so với từng POI, mà mỗi ứng viên chỉ tốn 2 tích vô hướng thay vì tới 100.
        liked_centroid = _weighted_centroid(liked_units, liked)
        disliked_centroid = _weighted_centroid(disliked_units, disliked)
        gamma = self._settings.behavior_adjust_weight
        # Độ lệch của từng ứng viên: giống POI đã thích − giống POI đã bỏ, rồi trừ mức trung bình của cả danh sách.
        # Hai POI bất kỳ vốn đã giống nhau ở mức nền cao (bge-m3, cùng khuôn "tên. loại. tag"); không trừ thì hồ sơ
        # chỉ có một chiều (chỉ thích / chỉ bỏ) đẩy mọi ứng viên cùng lên trần hoặc xuống sàn (đo 2026-11-11).
        leanings = [
            self._set_score(liked_centroid, unit) - self._set_score(disliked_centroid, unit)
            for unit in candidate_units
        ]
        average_leaning = math.fsum(leanings) / len(leanings)

        normalized_tokens = [normalize_text(token) for token in tokens]
        ranked: list[RankedItem] = []
        for candidate, unit, leaning in zip(candidates, candidate_units, leanings):
            if tokens:
                whole = math.sumprod(units[0], unit)
                per_token = [math.sumprod(token_unit, unit) for token_unit in token_units]
                best_index = max(range(len(per_token)), key=per_token.__getitem__)
                semantic = max(whole, per_token[best_index])

                matched = _lexical_matches(candidate, tokens, normalized_tokens)
                base = self._to_score(semantic) + (self._settings.ranking_lexical_boost if matched else 0.0)
                base = round(min(1.0, max(0.0, base)), 4)
                reason = _reason(matched, tokens[best_index], base)
            else:
                # Không có sở thích: điểm gốc trung tính, chỉ còn hồ sơ hành vi phân biệt các POI.
                base, reason = NEUTRAL_SCORE, None

            adjustment = gamma * (leaning - average_leaning)
            score = round(min(1.0, max(0.0, base + adjustment)), 4)
            # Nêu POI đã thích giống nhất khi hồ sơ hành vi đẩy điểm lên rõ rệt và nhiều hơn phần sở thích đẩy lên trên
            # mức trung tính. Không bao giờ nêu POI đã bỏ, và không nói một POI "giống" chính nó.
            if liked_centroid and adjustment >= _REASON_MIN_ADJUSTMENT and adjustment > max(base - NEUTRAL_SCORE, 0.0):
                others = [
                    (math.sumprod(liked_unit, unit), poi.name)
                    for liked_unit, poi in zip(liked_units, liked)
                    if poi.poi_id != candidate.poi_id
                ]
                if others:
                    similarity, name = max(others)
                    if self._to_score(similarity) > 0.0:
                        reason = _with_similar(reason, name)
            ranked.append(RankedItem(poi_id=candidate.poi_id, ai_score=score, reason=reason))

        return RankingResponse(ranked=ranked)

    def _set_score(self, centroid: list[float] | None, unit: list[float]) -> float:
        """Trung bình có trọng số của điểm giữa ứng viên và từng POI trong tập; 0 khi tập rỗng."""
        return self._to_score(math.sumprod(centroid, unit)) if centroid else 0.0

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


def _weighted_centroid(units: list[list[float]], pois: list[BehaviorPoi]) -> list[float] | None:
    """Σ w·u / Σ w của các vector đơn vị (không chuẩn hóa lại); None khi tập rỗng."""
    if not pois:
        return None
    weights = [poi.weight for poi in pois]
    total = sum(weights)
    return [math.sumprod(weights, column) / total for column in zip(*units)]


def _reason(matched: list[str], best_token: str, score: float) -> str | None:
    if matched:
        reason = "Khớp sở thích: " + ", ".join(matched[:3])
    elif score >= _REASON_MIN_SCORE:
        reason = f"Gần với sở thích “{best_token}”"
    else:
        return None
    return reason[:MAX_REASON_LENGTH]


def _with_similar(reason: str | None, liked_name: str) -> str:
    name = " ".join(liked_name.split())
    reason = f"{reason} · giống {name}" if reason else f"Giống {name}"
    return reason[:MAX_REASON_LENGTH]
