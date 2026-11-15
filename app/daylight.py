"""Bình minh và hoàng hôn trong lời giải thích.

Model hay viết "ngắm bình minh" chỉ vì địa điểm có tag "bình minh", kể cả khi lịch xếp điểm đó lúc 11:44. Service
không quyết định giờ (CSP bên BE xếp lịch theo giờ mặt trời thật, xem SunService/RealTimeFitProvider); ở đây chỉ
giữ cho câu chữ không mâu thuẫn với giờ đã xếp:

- đầu vào: tag nhắc bình minh/hoàng hôn bị bỏ khỏi prompt khi mục đó không nằm trong khung giờ tương ứng;
- đầu ra: câu nhắc bình minh/hoàng hôn cho một mục ngoài khung giờ bị coi là không hợp lệ (thử lại, rồi dự phòng).

Hợp đồng với BE không có tọa độ nên khung giờ là cố định, đủ rộng cho mọi mùa ở Việt Nam (bình minh khoảng
05:10–06:35, hoàng hôn khoảng 17:15–18:45).
"""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from .schemas import ExplanationItem
from .textutil import normalize_text

SUNRISE = "sunrise"
SUNSET = "sunset"

# Một mục được nhắc tới bình minh/hoàng hôn khi khoảng [đến, rời đi] theo giờ địa phương chạm khung này.
WINDOWS: dict[str, tuple[time, time]] = {
    SUNRISE: (time(4, 30), time(7, 0)),
    SUNSET: (time(17, 0), time(19, 0)),
}

# So khớp trên chuỗi đã bỏ dấu (normalize_text), nên bắt được cả "binh minh" model viết thiếu dấu.
_PATTERNS: dict[str, re.Pattern[str]] = {
    SUNRISE: re.compile(r"(?<!\w)(?:binh minh|mat troi moc|rang dong|sunrise|daybreak|dawn)(?!\w)"),
    SUNSET: re.compile(r"(?<!\w)(?:hoang hon|mat troi lan|sunset|sundown|dusk)(?!\w)"),
}


def mentioned(text: str, ignore: tuple[str, ...] = ()) -> set[str]:
    """Các thời điểm (SUNRISE/SUNSET) mà `text` nhắc tới. `ignore` là tên riêng cần bỏ qua trước khi dò, để
    "Quán Bình Minh" không bị tính là nhắc tới bình minh."""
    normalized = normalize_text(text)
    for name in sorted((normalize_text(value) for value in ignore if value), key=len, reverse=True):
        if name:
            normalized = normalized.replace(name, " ")
    return {moment for moment, pattern in _PATTERNS.items() if pattern.search(normalized)}


def within(item: ExplanationItem, zone: ZoneInfo) -> set[str]:
    """Các thời điểm mà giờ lưu lại của `item` chạm tới."""
    arrival = item.planned_arrival_utc.astimezone(zone)
    departure = max(item.planned_departure_utc.astimezone(zone), arrival)
    found: set[str] = set()
    day = arrival.date()
    while day <= departure.date():
        for moment, (start, end) in WINDOWS.items():
            opens = datetime.combine(day, start, tzinfo=zone)
            closes = datetime.combine(day, end, tzinfo=zone)
            if arrival <= closes and departure >= opens:
                found.add(moment)
        day += timedelta(days=1)
    return found


def visible_tags(item: ExplanationItem, zone: ZoneInfo) -> list[str]:
    """Tag của `item` được đưa vào prompt: bỏ tag nhắc bình minh/hoàng hôn khi mục không nằm trong khung giờ đó."""
    allowed = within(item, zone)
    return [tag for tag in item.tag_names if mentioned(tag) <= allowed]
