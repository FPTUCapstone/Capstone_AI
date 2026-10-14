"""Xử lý chuỗi tiếng Việt dùng chung."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

from .vocabulary import TRAVEL_TERMS


def normalize_text(value: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt (kể cả đ), gộp khoảng trắng: dùng để so khớp từ khóa."""
    lowered = value.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())


def _accented_lookup(words: Iterable[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for word in words:
        if not word or not word.strip():
            continue
        clean = " ".join(word.split())
        key = normalize_text(clean)
        # Chỉ học từ chữ có dấu thật: tag/danh mục lưu không dấu thì không giúp khôi phục được gì.
        if key != clean.lower():
            lookup.setdefault(key, clean)
    return lookup


_BUILT_IN = _accented_lookup(TRAVEL_TERMS)
_LONGEST_TERM = max(len(key.split()) for key in _BUILT_IN)
# Khi ghép từng phần chỉ dùng cụm từ hai chữ trở lên: chữ đơn nhiều nghĩa (den: đền/đèn/đen) dễ đoán sai.
_MIN_PART_WORDS = 2


def restore_diacritics(tokens: Iterable[str], vocabulary: Iterable[str]) -> list[str]:
    """Khôi phục dấu cho sở thích.

    BE chuẩn hóa sở thích trước khi gửi (TravelerPreferenceScoring.NormalizePreferenceToken bỏ dấu: "văn hóa"
    thành "van hoa"). Embedding và LLM hiểu tiếng Việt có dấu tốt hơn nhiều. Thứ tự ưu tiên cho mỗi sở thích:
    1. danh mục/tag trong chính request trùng khi bỏ dấu;
    2. cả cụm có trong từ điển du lịch (app/vocabulary.py), ví dụ nhãn sở thích của web;
    3. ghép từng cụm từ dài nhất có trong từ điển ("tam bien va ..." thành "tắm biển va ..."), từ lạ giữ nguyên.
    Không khôi phục được gì thì giữ nguyên.
    """
    request_lookup = _accented_lookup(vocabulary)
    lookup = {**_BUILT_IN, **request_lookup}
    return [_restore(token, request_lookup, lookup) for token in tokens]


def _restore(token: str, request_lookup: dict[str, str], lookup: dict[str, str]) -> str:
    key = normalize_text(token)
    if key in request_lookup:
        return request_lookup[key]
    if key in lookup:
        return lookup[key]
    words = token.split()
    restored: list[str] = []
    index = 0
    while index < len(words):
        for size in range(min(_LONGEST_TERM, len(words) - index), _MIN_PART_WORDS - 1, -1):
            phrase = normalize_text(" ".join(words[index : index + size]))
            if phrase in lookup:
                restored.append(lookup[phrase])
                index += size
                break
        else:
            restored.append(words[index])
            index += 1
    return " ".join(restored)
