"""Sinh lời giải thích lịch trình bằng LLM chạy trên Ollama (thay cho Gemini ở TM-217).

Đầu ra luôn được kiểm tra trước khi trả về, theo cùng quy tắc với ItineraryExplanationValidator bên BE:
đủ số mục, đúng sequenceNo/poiId, câu không rỗng, tối đa 500 ký tự. Thêm vài kiểm tra cho model nhỏ:
loại câu có chữ Hán/Nhật hoặc dấu câu toàn khổ (Qwen đôi khi lạc sang tiếng Trung), câu không có chữ cái nào,
câu không có chữ tiếng Việt nào khi request yêu cầu tiếng Việt (model lạc sang tiếng Anh), và câu nhắc bình minh
hoặc hoàng hôn cho một mục không nằm trong khung giờ đó (app/daylight.py).
Kết quả không hợp lệ thì thử lại nếu còn thời gian; vẫn hỏng thì báo lỗi để BE dùng lời giải thích dự phòng.

Giới hạn đã biết của kiểm tra tiếng Việt: chỉ cần một chữ có dấu, nên câu tiếng Anh mang tên POI tiếng Việt
("Visit Chợ Hàn for local food.") vẫn đi qua. Siết lại là việc sau MVP, xem mục "Giới hạn hiện tại" trong README.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import unicodedata

from . import daylight
from .config import Settings
from .ollama_client import OllamaClient, OllamaUnavailableError
from .prompts import _zone, build_messages, response_schema, retry_hint
from .schemas import MAX_EXPLANATION_LENGTH, ExplainedItem, ExplanationRequest, ExplanationResponse

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_WIDE_PUNCT = re.compile(r"[　-〿＀-￯]")  # dấu câu CJK (。、「」) và ký tự toàn khổ (！，)
# Chữ chỉ tiếng Việt mới có (cùng tập với training/llm/validate_dataset.py). Không chặn chữ ngoài bảng Latin nói
# chung: tên POI thật có thể là "Кафе".
_VIETNAMESE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_MIN_ATTEMPT_SECONDS = 1.5


class InvalidModelOutputError(Exception):
    """LLM trả về nội dung không dùng được."""


class DaylightMismatchError(InvalidModelOutputError):
    """Câu nhắc bình minh/hoàng hôn cho một mục không nằm trong khung giờ đó (xem app/daylight.py)."""


class ExplanationFailedError(Exception):
    """Hết số lần thử hoặc hết thời gian mà vẫn không có kết quả hợp lệ."""


class ExplanationService:
    def __init__(self, client: OllamaClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._slots = asyncio.Semaphore(settings.llm_max_concurrency)

    async def explain(self, request: ExplanationRequest) -> ExplanationResponse:
        system, user = build_messages(request)
        schema = response_schema(len(request.items))
        num_predict = max_output_tokens(len(request.items))
        # Hạn chót đặt trước khi chờ lượt: thời gian chờ cũng tính vào ngân sách của request.
        deadline = time.monotonic() + self._settings.llm_timeout_seconds
        last_error: Exception | None = None

        await self._take_slot(deadline)
        try:
            for attempt in range(self._settings.explanation_max_attempts):
                remaining = deadline - time.monotonic()
                if attempt > 0 and remaining < _MIN_ATTEMPT_SECONDS:
                    break
                raw = await self._client.chat_json(
                    model=self._settings.llm_model,
                    system=system,
                    user=user
                    if attempt == 0
                    else user + retry_hint(request.language, isinstance(last_error, DaylightMismatchError)),
                    schema=schema,
                    timeout=max(remaining, 0.1),
                    temperature=self._settings.llm_temperature,
                    num_ctx=context_size(system, user, num_predict, self._settings.llm_num_ctx),
                    num_predict=num_predict,
                )
                try:
                    return parse_model_output(raw, request)
                except InvalidModelOutputError as exc:
                    last_error = exc
        finally:
            self._slots.release()

        raise ExplanationFailedError(str(last_error) if last_error else "No attempt could be made in time.")

    async def _take_slot(self, deadline: float) -> None:
        """Giữ một lượt gọi LLM cho cả vòng thử lại. Ollama chỉ chạy OLLAMA_NUM_PARALLEL request mỗi lần; request
        xếp hàng trong Ollama tiêu hết ngân sách rồi thành 504. Ở đây chỉ chờ lượt khi sau đó còn đủ thời gian cho
        một lần gọi; nếu không thì báo bận (503) ngay để BE thử lại hoặc dùng lời giải thích dự phòng."""
        if not self._slots.locked():
            await self._slots.acquire()  # còn lượt trống: lấy ngay, không chờ
            return
        wait = deadline - time.monotonic() - _MIN_ATTEMPT_SECONDS
        if wait > 0:
            try:
                await asyncio.wait_for(self._slots.acquire(), timeout=wait)
                return
            except TimeoutError:
                pass
        raise OllamaUnavailableError("The language model is busy with another request.")


def parse_model_output(raw: str, request: ExplanationRequest) -> ExplanationResponse:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidModelOutputError("Output is not valid JSON.") from exc

    produced = data.get("items") if isinstance(data, dict) else None
    if not isinstance(produced, list) or len(produced) != len(request.items):
        raise InvalidModelOutputError("Output does not contain one explanation per itinerary item.")

    entries = [entry if isinstance(entry, dict) else {} for entry in produced]
    sequences = [entry.get("sequenceNo") for entry in entries]
    expected = [item.sequence_no for item in request.items]
    if len(set(sequences)) == len(sequences) and set(sequences) == set(expected):
        by_sequence = {entry["sequenceNo"]: entry for entry in entries}
        mapped = [by_sequence[sequence] for sequence in expected]
    else:
        # Model nhỏ đôi khi đánh số sai nhưng vẫn giữ đúng thứ tự: căn theo vị trí.
        mapped = entries

    # Chỉ nhận câu khi poiId model trả về khớp đúng mục được gán (mục nghỉ không có POI: null hoặc 0), để một
    # câu viết cho Chợ Hàn không bao giờ bị gắn vào mục nghỉ hay một điểm khác.
    for item, entry in zip(request.items, mapped):
        echoed = entry.get("poiId")
        if item.poi_id is None:
            if echoed not in (None, 0):
                raise InvalidModelOutputError("Output poiId does not match a rest item.")
        elif echoed != item.poi_id:
            raise InvalidModelOutputError("Output poiId does not match the itinerary item.")
    texts = [entry.get("friendlyExplanation") for entry in mapped]

    zone = _zone(request.context.time_zone_id)
    moments = [daylight.within(item, zone) for item in request.items]
    names = tuple(item.poi_name for item in request.items if item.poi_name)

    items: list[ExplainedItem] = []
    for index, (item, text) in enumerate(zip(request.items, texts)):
        cleaned = clean_explanation(text, request.language)
        # Mục liền trước/sau cũng tính: "nghỉ một chút trước khi ngắm hoàng hôn" ở mục nghỉ lúc 16:00 là đúng.
        nearby = set().union(*moments[max(index - 1, 0) : index + 2])
        if daylight.mentioned(cleaned, ignore=names) - nearby:
            raise DaylightMismatchError("Explanation mentions sunrise or sunset outside that time of day.")
        # sequenceNo và poiId luôn lấy từ đầu vào: model chỉ được viết câu chữ.
        items.append(ExplainedItem(sequence_no=item.sequence_no, poi_id=item.poi_id, friendly_explanation=cleaned))
    return ExplanationResponse(items=items)


def clean_explanation(text: object, language: str | None = None) -> str:
    if not isinstance(text, str):
        raise InvalidModelOutputError("Explanation is not a string.")
    # NFC: chữ có dấu ở dạng tách (NFD) cũng khớp _VIETNAMESE và lưu xuống BE ở một dạng duy nhất.
    value = unicodedata.normalize("NFC", " ".join(text.split()).strip().strip("\"'“”").strip())
    if not value:
        raise InvalidModelOutputError("Explanation is empty.")
    if _CJK.search(value):
        raise InvalidModelOutputError("Explanation contains CJK characters.")
    if _WIDE_PUNCT.search(value):
        raise InvalidModelOutputError("Explanation contains CJK or fullwidth punctuation.")
    if not _LETTER.search(value):
        raise InvalidModelOutputError("Explanation has no letters.")
    # Không kiểm tra ngược cho "en": câu tiếng Anh vẫn giữ nguyên tên riêng tiếng Việt.
    if language == "vi" and not _VIETNAMESE.search(value):
        raise InvalidModelOutputError("Explanation is not in Vietnamese.")
    if utf16_length(value) > MAX_EXPLANATION_LENGTH:
        cut = _cut_utf16(value, MAX_EXPLANATION_LENGTH)
        sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        last_space = cut.rfind(" ")
        if sentence_end >= MAX_EXPLANATION_LENGTH // 2:
            value = cut[: sentence_end + 1]
        elif last_space > 0:
            value = cut[:last_space].rstrip(",;: ")
        else:
            value = cut
    return value


def utf16_length(text: str) -> int:
    """Độ dài theo đơn vị UTF-16, giống string.Length của .NET và cột nvarchar bên BE (emoji tính là 2)."""
    return len(text.encode("utf-16-le")) // 2


def _cut_utf16(text: str, limit: int) -> str:
    """Cắt còn tối đa `limit` đơn vị UTF-16 mà không tách đôi một ký tự ngoài BMP."""
    used = 0
    for index, character in enumerate(text):
        used += 2 if ord(character) > 0xFFFF else 1
        if used > limit:
            return text[:index]
    return text


_CHARS_PER_TOKEN = 2.5  # ước lượng thận trọng cho tiếng Việt và JSON với tokenizer của Qwen3
_MAX_CONTEXT = 32_768  # cửa sổ ngữ cảnh của Qwen3


def max_output_tokens(item_count: int) -> int:
    """Giới hạn số token model được sinh cho một lịch trình (num_predict của Ollama)."""
    return min(2048, 160 * item_count + 64)


def context_size(system: str, user: str, num_predict: int, configured: int) -> int:
    """num_ctx đủ chứa prompt và câu trả lời; không thấp hơn cấu hình, để lịch trình dài không bị cắt âm thầm."""
    needed = int((len(system) + len(user)) / _CHARS_PER_TOKEN) + num_predict + 256
    return max(configured, min(_MAX_CONTEXT, needed))
