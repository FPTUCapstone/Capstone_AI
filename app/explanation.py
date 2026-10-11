"""Giải thích lịch trình bằng LLM nhỏ: dựng prompt, kiểm tra JSON đầu ra, sai thì thử lại."""
from __future__ import annotations

import json
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import Settings
from .ollama_client import LlmClient
from .prompts import EXPLAIN_SYSTEM, RETRY_HINT, build_explain_user
from .schemas import (
    ExplainedItem,
    ExplainItineraryRequest,
    ExplainItineraryResponse,
    ItineraryItem,
)
from .textutil import build_accent_map, restore_accents

MAX_EXPLANATION_CHARS = 400
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class ExplanationError(Exception):
    """Model không trả được JSON hợp lệ sau khi thử lại (-> 502)."""


def _tz(tz_id: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_id)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("Asia/Ho_Chi_Minh")


def _describe(item: ItineraryItem, tz: ZoneInfo) -> str:
    start = item.planned_arrival_utc.astimezone(tz).strftime("%H:%M")
    end = item.planned_departure_utc.astimezone(tz).strftime("%H:%M")
    kind = "nghỉ" if item.kind == "rest" else "tham quan"
    parts = [f"{item.sequence_no}. [{kind}] {item.poi_name}"]
    meta = [m for m in (item.category_name, ", ".join(item.tag_names)) if m]
    if meta:
        parts.append(f"({'; '.join(meta)})")
    parts.append(f"{start}-{end}, ở {item.stay_duration_minutes} phút")
    if item.travel_duration_to_next_minutes:
        parts.append(f"đi tiếp mất {item.travel_duration_to_next_minutes} phút")
    if item.estimated_cost:
        parts.append(f"chi phí ~{int(item.estimated_cost):,} VND".replace(",", "."))
    if item.is_mandatory:
        parts.append("điểm bắt buộc theo yêu cầu du khách")
    return ", ".join(parts)


def parse_explanations(raw: str, expected: set[int]) -> dict[int, str]:
    """Trả {sequenceNo: câu giải thích}; ném ValueError nếu thiếu/sai."""
    text = _THINK_RE.sub("", raw).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in output")
        data = json.loads(text[start : end + 1])

    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("missing 'items' list")

    result: dict[int, str] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        seq, msg = entry.get("sequenceNo"), entry.get("friendlyExplanation")
        if isinstance(seq, int) and seq in expected and isinstance(msg, str) and msg.strip():
            result.setdefault(seq, msg.strip()[:MAX_EXPLANATION_CHARS])
    missing = expected - result.keys()
    if missing:
        raise ValueError(f"missing explanations for sequenceNo {sorted(missing)}")
    return result


class Explainer:
    def __init__(self, client: LlmClient, settings: Settings) -> None:
        self._client = client
        self._s = settings

    async def explain(self, req: ExplainItineraryRequest) -> ExplainItineraryResponse:
        tz = _tz(req.context.time_zone_id)
        accent_map = build_accent_map(
            s for i in req.items for s in (i.category_name, *i.tag_names)
        )
        prefs = [restore_accents(t, accent_map) for t in req.context.preference_tokens if t.strip()]
        user = build_explain_user(
            prefs, req.context.total_duration_minutes, [_describe(i, tz) for i in req.items]
        )
        expected = {i.sequence_no for i in req.items}

        last_error = "unknown"
        for attempt in range(self._s.llm_max_retries + 1):
            raw = await self._client.chat_json(EXPLAIN_SYSTEM, user + (RETRY_HINT if attempt else ""))
            try:
                texts = parse_explanations(raw, expected)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                continue
            return ExplainItineraryResponse(
                items=[
                    ExplainedItem(
                        sequence_no=i.sequence_no,
                        poi_id=i.poi_id,
                        friendly_explanation=texts[i.sequence_no],
                    )
                    for i in req.items
                ]
            )
        raise ExplanationError(f"Invalid model output after retries: {last_error}")
