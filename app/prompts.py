"""Prompt cho phần giải thích lịch trình.

Dùng chung cho service và cho script tạo dataset fine-tune (training/llm/build_dataset.py), để prompt lúc huấn
luyện và lúc chạy thật luôn giống hệt nhau.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .daylight import visible_tags
from .schemas import ExplanationRequest
from .textutil import restore_diacritics

# Cùng quy tắc với SystemInstruction của HttpItineraryExplanationProvider (Gemini) bên BE, trừ độ dài: xin tối đa
# 300 ký tự (BE cho 500) để model nhỏ có dư. Dữ liệu fine-tune dùng đúng prompt này, nên đổi chữ là phải train lại.
SYSTEM_PROMPT = """Bạn là trợ lý giải thích lịch trình du lịch.

Chỉ viết bằng tiếng Việt và trả về đúng một câu giải thích ngắn, tối đa 300 ký tự, cho mỗi mục được cung cấp theo đúng thứ tự.
Chỉ giải thích dựa trên sở thích, thông tin điểm đến và lịch trình đã được cung cấp.
Không suy diễn hoặc bịa đặt danh tính hay dữ kiện.
Không thêm, xóa, thay thế, sắp xếp lại hoặc đổi thời gian các điểm dừng.
Không đưa ra quyết định về chi phí, di chuyển, tính bắt buộc hoặc tính khả thi của lịch trình.
Trả về JSON đúng dạng {"items": [{"sequenceNo": ..., "poiId": ..., "friendlyExplanation": "..."}]}, giữ nguyên sequenceNo và poiId của từng mục."""

SYSTEM_PROMPT_EN = """You explain travel itineraries.

Write only in English and return exactly one short explanatory sentence, at most 300 characters, for each provided item, in the given order.
Explain only from the provided preferences, place information and itinerary.
Do not infer or invent identities or facts.
Do not add, remove, replace, reorder or retime any stop.
Do not make decisions about cost, travel, mandatory status or feasibility of the itinerary.
Return JSON exactly in the form {"items": [{"sequenceNo": ..., "poiId": ..., "friendlyExplanation": "..."}]}, keeping each item's sequenceNo and poiId."""

RETRY_HINT = (
    "\n\nLưu ý: lần trước kết quả không hợp lệ. Trả về đúng số mục như đầu vào, mỗi mục một câu tiếng Việt "
    "không rỗng, giữ nguyên sequenceNo và poiId."
)

RETRY_HINT_EN = (
    "\n\nNote: the previous output was invalid. Return exactly as many items as the input, each a non-empty "
    "English sentence, keeping sequenceNo and poiId."
)

# Chỉ dùng khi thử lại, không nằm trong dữ liệu fine-tune, nên đổi chữ ở đây không cần train lại.
DAYLIGHT_HINT = " Không nhắc bình minh hay hoàng hôn cho mục có giờ đến và rời đi không trùng thời điểm đó."

DAYLIGHT_HINT_EN = " Do not mention sunrise or sunset for an item whose arrival and departure are not at that time."

# Nhãn của payload theo ngôn ngữ: dữ liệu giống hệt nhau, chỉ đổi tên trường cho model nhỏ dễ theo.
_LABELS = {
    "vi": {
        "intro": "Viết lời giải thích cho {count} mục của lịch trình sau.",
        "kind": "loai", "visit": "tham quan", "rest": "nghỉ ngơi", "name": "ten", "free_rest": "Thời gian nghỉ tự do",
        "category": "danhMuc", "tags": "dacDiem", "chosen": "batBuoc", "arrival": "den", "departure": "roiDi",
        "stay": "luuLaiPhut", "cost": "chiPhiUocTinhVnd", "travel": "diChuyenToiDiemSauPhut", "reason": "lyDoXepLich",
        "preferences": "soThich", "total": "tongThoiGianPhut", "start": "batDau", "items": "cacMuc",
    },
    "en": {
        "intro": "Write explanations for the {count} items of the following itinerary.",
        "kind": "kind", "visit": "visit", "rest": "rest", "name": "name", "free_rest": "Free time",
        "category": "category", "tags": "tags", "chosen": "chosenByTraveler", "arrival": "arrival",
        "departure": "departure", "stay": "stayMinutes", "cost": "estimatedCostVnd", "travel": "travelToNextMinutes",
        "reason": "schedulerReason", "preferences": "preferences", "total": "totalMinutes", "start": "start",
        "items": "items",
    },
}


def _zone(time_zone_id: str) -> ZoneInfo:
    # Schema đã chặn múi giờ lạ (422); dự phòng này cho nơi gọi trực tiếp. Tên thư mục như "America" ném OSError.
    try:
        return ZoneInfo(time_zone_id)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ZoneInfo("Asia/Ho_Chi_Minh")


def _local_time(value: datetime, zone: ZoneInfo) -> str:
    return value.astimezone(zone).strftime("%H:%M")


def build_user_prompt(request: ExplanationRequest) -> str:
    zone = _zone(request.context.time_zone_id)
    label = _LABELS[request.language]
    items: list[dict[str, Any]] = []
    for item in request.items:
        entry: dict[str, Any] = {
            "sequenceNo": item.sequence_no,
            "poiId": item.poi_id,
            label["kind"]: label["visit"] if item.kind == "visit" else label["rest"],
            label["name"]: item.poi_name or (label["free_rest"] if item.kind == "rest" else None),
            label["category"]: item.category_name,
            # Tag "bình minh"/"hoàng hôn" chỉ tới được model khi mục nằm đúng khung giờ (xem app/daylight.py).
            label["tags"]: visible_tags(item, zone) or None,
            label["chosen"]: item.is_mandatory,
            label["arrival"]: _local_time(item.planned_arrival_utc, zone),
            label["departure"]: _local_time(item.planned_departure_utc, zone),
            label["stay"]: item.stay_duration_minutes,
            label["cost"]: float(item.estimated_cost) if item.estimated_cost is not None else None,
            label["travel"]: item.travel_duration_to_next_minutes,
            label["reason"]: item.csp_recommendation_reason or None,
        }
        items.append({key: value for key, value in entry.items() if value is not None})

    vocabulary = [tag for item in request.items for tag in item.tag_names] + [
        item.category_name or "" for item in request.items
    ]
    payload = {
        label["preferences"]: restore_diacritics(request.context.preference_tokens, vocabulary),
        label["total"]: request.context.total_duration_minutes,
        label["start"]: _local_time(request.context.start_at_utc, zone),
        label["items"]: items,
    }
    return label["intro"].format(count=len(items)) + "\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_messages(request: ExplanationRequest) -> tuple[str, str]:
    system = SYSTEM_PROMPT_EN if request.language == "en" else SYSTEM_PROMPT
    return system, build_user_prompt(request)


def retry_hint(language: str, daylight: bool = False) -> str:
    """Câu nhắc thêm vào prompt khi thử lại. `daylight`: lần trước hỏng vì nhắc bình minh/hoàng hôn sai giờ."""
    if language == "en":
        return RETRY_HINT_EN + (DAYLIGHT_HINT_EN if daylight else "")
    return RETRY_HINT + (DAYLIGHT_HINT if daylight else "")


def response_schema(item_count: int) -> dict[str, Any]:
    item = {
        "type": "object",
        "properties": {
            "sequenceNo": {"type": "integer"},
            "poiId": {"type": ["integer", "null"]},
            "friendlyExplanation": {"type": "string"},
        },
        "required": ["sequenceNo", "poiId", "friendlyExplanation"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": item, "minItems": item_count, "maxItems": item_count},
        },
        "required": ["items"],
        "additionalProperties": False,
    }
