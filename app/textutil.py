"""Xử lý tiếng Việt: bỏ dấu để so khớp, và khôi phục dấu cho token bị mất dấu."""
from __future__ import annotations

import unicodedata
from typing import Iterable


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def normalize(text: str) -> str:
    """Chữ thường, bỏ dấu, gộp khoảng trắng; dùng để so khớp không phân biệt dấu."""
    return " ".join(strip_accents(text).lower().split())


def build_accent_map(known_texts: Iterable[str | None]) -> dict[str, str]:
    """Từ điển {dạng bỏ dấu -> dạng có dấu} lấy từ tag/danh mục/tên POI đã có dấu."""
    mapping: dict[str, str] = {}
    for text in known_texts:
        if not text:
            continue
        clean = " ".join(text.split())
        # Chỉ học những chuỗi thực sự có dấu; chuỗi không dấu không giúp khôi phục gì.
        if strip_accents(clean) != clean:
            mapping.setdefault(normalize(clean), clean.lower())
    return mapping


def restore_accents(token: str, accent_map: dict[str, str]) -> str:
    """Trả về dạng có dấu của token nếu biết, ngược lại giữ nguyên."""
    return accent_map.get(normalize(token), token)
