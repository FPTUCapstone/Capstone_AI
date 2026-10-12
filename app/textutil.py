"""Xử lý chuỗi tiếng Việt dùng chung."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable


def normalize_text(value: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt (kể cả đ), gộp khoảng trắng: dùng để so khớp từ khóa."""
    lowered = value.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())


def restore_diacritics(tokens: Iterable[str], vocabulary: Iterable[str]) -> list[str]:
    """Khôi phục dấu cho sở thích.

    BE chuẩn hóa sở thích trước khi gửi (TravelerPreferenceScoring.NormalizePreferenceToken bỏ dấu: "văn hóa"
    thành "van hoa"). Embedding và LLM hiểu tiếng Việt có dấu tốt hơn nhiều, nên với mỗi sở thích, nếu có
    danh mục/tag trong chính request trùng khi bỏ dấu, dùng lại bản có dấu đó. Không tìm thấy thì giữ nguyên.
    """
    lookup: dict[str, str] = {}
    for word in vocabulary:
        if not word or not word.strip():
            continue
        clean = " ".join(word.split())
        key = normalize_text(clean)
        # Chỉ học từ chữ có dấu thật: tag/danh mục lưu không dấu thì không giúp khôi phục được gì.
        if key != clean.lower():
            lookup.setdefault(key, clean)
    return [lookup.get(normalize_text(token), token) for token in tokens]
