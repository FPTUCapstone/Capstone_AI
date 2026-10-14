"""Kiểm tra dữ liệu giải thích lịch trình (huấn luyện và đánh giá) trước khi dùng.

Mỗi dòng JSONL: {"id": "...", "request": <JSON BE gửi tới /v1/explain-itinerary>, "explanations": ["...", ...]}.

Quy tắc tự động (các quy tắc về văn phong cần người đọc, xem README):
- request hợp lệ theo app.schemas.ExplanationRequest, đủ một câu cho mỗi mục;
- câu đã sạch theo app.explanation.clean_explanation (không chữ Hán/Nhật/Hàn, có chữ cái, không thừa khoảng trắng);
- tối đa 300 ký tự (giới hạn trong prompt của service), đúng một câu, kết thúc bằng dấu chấm, là tiếng Việt;
- chỉ nhắc giờ (HH:MM) và số phút có trong lịch trình; không nhắc POI không có trong lịch trình;
- không nêu tiền hay giá; không tự quyết thay hệ thống (bắt buộc, bỏ qua, đổi giờ, khả thi...).

Giới hạn đã biết: "là tiếng Việt" chỉ nghĩa là có một chữ có dấu, mà tên POI tiếng Việt cũng tính, nên câu tiếng Anh
như "Visit Chợ Hàn for local food." vẫn qua được. Chiều "en" đã mask tên POI trước khi nhận diện, chiều "vi" thì
chưa; làm nốt là việc sau MVP (xem README của repo).

Cách dùng:
    python training/llm/validate_dataset.py training/llm/datasets/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.explanation import InvalidModelOutputError, clean_explanation  # noqa: E402
from app.schemas import ExplanationRequest  # noqa: E402

MAX_STYLE_LENGTH = 300
REST_MINUTES = 30
LANGUAGES = ("vi", "en")

_VIETNAMESE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")
_ENGLISH_WORD = re.compile(r"\b[a-z]{2,}\b")
_TIME = re.compile(r"(?<![\d:])(\d{1,2})[:h](\d{2})(?![\d:])")
_SENTENCE_BREAK = re.compile(r"[.!?…]\s+(\S)")
# Chữ viết tắt kết thúc bằng dấu chấm nhưng không kết thúc câu ("Mr. Son" là tên quán thật trong dữ liệu OSM).
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr)\.")


class _Rules:
    def __init__(
        self,
        minutes: str,
        hours: str,
        money: str,
        money_words: tuple[str, ...],
        decisions: tuple[str, ...],
    ) -> None:
        self.minutes = re.compile(minutes)
        self.hours = re.compile(hours)
        self.money = re.compile(money, re.IGNORECASE)
        # Khớp theo ranh giới từ: "coffee" không được tính là "fee", "costume" không phải "cost".
        self.money_words = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, money_words)) + r")s?(?!\w)")
        self.decisions = decisions


_RULES = {
    "vi": _Rules(
        minutes=r"(?<![\d.,])(\d+)\s*phút",
        hours=r"(?<![\d.,])(\d+)\s*tiếng(\s*rưỡi)?",
        money=r"\d[\d.,]*\s*(?:k\b|nghìn|ngàn|triệu|đồng|đ\b|vnd|vnđ)",
        money_words=("chi phí", "giá vé", "vé vào", "miễn phí", "giá rẻ", "giá cả", "phí vào"),
        decisions=(
            "bắt buộc phải",
            "không thể bỏ",
            "nên bỏ",
            "có thể bỏ qua",
            "bỏ qua điểm",
            "đổi giờ",
            "dời lịch",
            "dời giờ",
            "khả thi",
            "điều chỉnh lịch",
            "thay đổi lịch",
        ),
    ),
    "en": _Rules(
        minutes=r"(?<![\d.,])(\d+)\s*-?\s*minutes?\b",
        hours=r"(?<![\d.,])(\d+)\s*-?\s*hours?\b(\s*and a half)?",
        money=r"\d[\d.,]*\s*(?:k\b|vnd|vnđ|dong|đồng)",
        money_words=("price", "ticket", "fee", "cost", "free entry", "free admission", "free of charge", "cheap", "budget"),
        decisions=(
            "you must",
            "must visit",
            "skip",
            "reschedule",
            "feasib",
            "change the time",
            "drop this",
            "remove this",
        ),
    ),
}


def local_hhmm(value: datetime, time_zone_id: str) -> str:
    return value.astimezone(ZoneInfo(time_zone_id)).strftime("%H:%M")


def _allowed_times(request: ExplanationRequest) -> set[str]:
    zone = request.context.time_zone_id
    times = {local_hhmm(request.context.start_at_utc, zone)}
    for item in request.items:
        times.add(local_hhmm(item.planned_arrival_utc, zone))
        times.add(local_hhmm(item.planned_departure_utc, zone))
    return times


def _allowed_minutes(request: ExplanationRequest, index: int) -> set[int]:
    item = request.items[index]
    allowed = {item.stay_duration_minutes, REST_MINUTES}
    if request.context.total_duration_minutes:
        allowed.add(request.context.total_duration_minutes)
    if item.travel_duration_to_next_minutes is not None:
        allowed.add(item.travel_duration_to_next_minutes)
    if index > 0 and request.items[index - 1].travel_duration_to_next_minutes is not None:
        allowed.add(request.items[index - 1].travel_duration_to_next_minutes)
    return allowed


def _check_text(
    label: str,
    text: Any,
    request: ExplanationRequest,
    index: int,
    language: str,
    allowed_times: set[str],
    other_names: list[str],
    trip_names: list[str],
    trip_terms: list[str],
) -> list[str]:
    try:
        cleaned = clean_explanation(text)
    except InvalidModelOutputError as exc:
        return [f"{label}: {exc}"]

    rules = _RULES[language]
    problems: list[str] = []
    if cleaned != text:
        problems.append(f"{label}: text is not clean (would become {cleaned!r})")
    if len(cleaned) > MAX_STYLE_LENGTH:
        problems.append(f"{label}: {len(cleaned)} characters, longer than {MAX_STYLE_LENGTH}")
    # Dấu chấm trong tên địa điểm của chính lịch trình hay trong chữ viết tắt không phải là hết câu.
    unbroken = cleaned
    for name in trip_names:
        unbroken = unbroken.replace(name, "X" * len(name))
    unbroken = _ABBREVIATION.sub(lambda match: "X" * len(match.group(0)), unbroken)
    breaks = [match for match in _SENTENCE_BREAK.finditer(unbroken) if match.group(1)[0].isupper()]
    if breaks or not cleaned.endswith("."):
        problems.append(f"{label}: must be exactly one sentence ending with a period")

    lowered = cleaned.lower()
    names_masked = lowered
    original_masked = cleaned
    for name in sorted(trip_names, key=len, reverse=True):
        names_masked = names_masked.replace(name.lower(), " ")
        original_masked = re.sub(re.escape(name), " ", original_masked, flags=re.IGNORECASE)

    # Giới hạn đã biết (MVP): dùng `lowered` chứ không phải `names_masked`, nên tên POI tiếng Việt cũng được tính là
    # tín hiệu tiếng Việt. Xem docstring ở đầu file.
    if language == "vi" and not _VIETNAMESE.search(lowered):
        problems.append(f"{label}: does not look like Vietnamese")
    if language == "en":
        # Tên riêng, danh mục và tag tiếng Việt của lịch trình được giữ nguyên; phần còn lại phải là tiếng Anh.
        terms_masked = names_masked
        for term in sorted(trip_terms, key=len, reverse=True):
            terms_masked = terms_masked.replace(term.lower(), " ")
        if _VIETNAMESE.search(terms_masked) or len(_ENGLISH_WORD.findall(terms_masked)) < 4:
            problems.append(f"{label}: does not look like English")

    for hours, minutes in _TIME.findall(cleaned):
        value = f"{int(hours):02d}:{minutes}"
        if value not in allowed_times:
            problems.append(f"{label}: mentions time {value}, which is not in the itinerary")

    allowed_minutes = _allowed_minutes(request, index)
    for match in rules.minutes.finditer(lowered):
        if int(match.group(1)) not in allowed_minutes:
            problems.append(f"{label}: mentions {match.group(0).strip()}, which is not in the itinerary")
    for match in rules.hours.finditer(lowered):
        minutes = int(match.group(1)) * 60 + (30 if match.group(2) else 0)
        if minutes not in allowed_minutes:
            problems.append(f"{label}: mentions {match.group(0).strip()}, which is not in the itinerary")

    if rules.money.search(names_masked) or rules.money_words.search(names_masked):
        problems.append(f"{label}: mentions money or prices")
    for phrase in rules.decisions:
        if phrase in names_masked:
            problems.append(f"{label}: makes a scheduling decision ({phrase!r})")

    for name in other_names:
        # Phân biệt hoa thường: tên riêng được viết hoa, còn "night market", "phố xưa" là cụm từ thông thường.
        if name in original_masked and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", original_masked):
            problems.append(f"{label}: mentions {name!r}, which is not in this itinerary")
    return problems


_CITY_NAMES = {"đà nẵng", "da nang", "danang", "hội an", "hoi an", "huế", "hue"}


def _is_distinctive(name: str) -> bool:
    """Tên riêng đủ đặc trưng để kiểm tra: từ hai chữ viết hoa trở lên ("Chợ Hàn", "Dragon Bridge").

    Danh mục lớn (OpenStreetMap) có cả những tên chung như "Chợ", "Bãi biển", "Cafe"; các tên đó trùng với từ ngữ
    bình thường trong câu nên không dùng để kết luận câu nhắc tới một POI khác.
    """
    if name.strip().lower() in _CITY_NAMES:
        return False
    words = name.split()
    return len(name) >= 6 and len(words) >= 2 and sum(1 for word in words if word[:1].isupper()) >= 2


def check_record(record: dict[str, Any], catalog: list[dict[str, Any]]) -> list[str]:
    record_id = record.get("id", "?") if isinstance(record, dict) else "?"
    try:
        request = ExplanationRequest.model_validate(record["request"])
    except Exception as exc:  # noqa: BLE001 - mọi lỗi đọc request đều là lỗi dữ liệu
        return [f"{record_id}: invalid request ({exc})"]
    language = record["request"].get("language", "vi")
    if language not in LANGUAGES:
        return [f"{record_id}: unsupported language {language!r} (expected one of {', '.join(LANGUAGES)})"]

    explanations = record.get("explanations")
    if not isinstance(explanations, list) or len(explanations) != len(request.items):
        count = len(explanations) if isinstance(explanations, list) else 0
        return [f"{record_id}: {count} explanations for {len(request.items)} items"]

    trip_names = [item.poi_name for item in request.items if item.poi_name]
    trip_lower = {name.lower() for name in trip_names}
    other_names = [
        poi["name"] for poi in catalog if poi["name"].lower() not in trip_lower and _is_distinctive(poi["name"])
    ]
    trip_terms = [term for item in request.items for term in [item.category_name or "", *item.tag_names] if term]
    trip_terms += request.context.preference_tokens
    allowed_times = _allowed_times(request)

    problems: list[str] = []
    for index, (item, text) in enumerate(zip(request.items, explanations)):
        label = f"{record_id} #{item.sequence_no}"
        problems.extend(
            _check_text(label, text, request, index, language, allowed_times, other_names, trip_names, trip_terms)
        )
    return problems


def check_file(path: Path, catalog: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: invalid JSON ({exc})")
            continue
        record_id = record.get("id")
        if not record_id:
            problems.append(f"line {number}: missing id")
        elif record_id in seen:
            problems.append(f"line {number}: duplicate id {record_id}")
        else:
            seen.add(record_id)
        problems.extend(check_record(record, catalog))
    return problems


def main() -> None:
    from training.llm.generate_inputs import load_all_catalogs, load_catalog

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--catalog", type=Path, help="Default: every poi_catalog*.json")
    args = parser.parse_args()

    catalog = load_catalog(args.catalog) if args.catalog else load_all_catalogs()
    total = 0
    for path in args.files:
        problems = check_file(path, catalog)
        total += len(problems)
        for problem in problems:
            print(f"{path.name}: {problem}")
    print(f"{total} problem(s) in {len(args.files)} file(s)")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
