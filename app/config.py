"""Cấu hình service, đọc từ biến môi trường (xem .env.example)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# Cú pháp time.ParseDuration của Go mà Ollama dùng cho keep_alive dạng chuỗi: 30m, 1h30m, 1.5h, -1s...
_GO_DURATION = re.compile(r"[-+]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:ns|us|µs|μs|ms|s|m|h))+")
_WHOLE_SECONDS = re.compile(r"-?[0-9]+")


def _get_keep_alive(name: str, default: str) -> str | int:
    """Ollama hiểu keep_alive dạng số JSON là số giây (âm = giữ model mãi), còn dạng chuỗi phải có đơn vị: chuỗi
    "-1" hay "3600" bị trả 400 ở mọi request. Vì vậy số nguyên đổi sang int, giá trị không hợp lệ chặn khởi động."""
    raw = (os.getenv(name) or "").strip() or default
    if raw == "0" or _GO_DURATION.fullmatch(raw):
        return raw
    if _WHOLE_SECONDS.fullmatch(raw):
        return int(raw)
    raise RuntimeError(
        f"{name} must be a whole number of seconds (e.g. -1, 3600) or a duration with a unit (e.g. 30m, 1h)."
    )


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw is None or raw.strip() == "" else float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None or raw.strip() == "" else int(raw)


# Giá trị mẫu cũ trong .env.example; service từ chối khởi động nếu ai đó quên đổi.
PLACEHOLDER_API_KEY = "replace-with-a-long-random-secret"


@dataclass(frozen=True)
class Settings:
    # Khóa dùng chung giữa BE và service, gửi qua header X-TripMate-Ai-Key.
    api_key: str
    allow_anonymous: bool
    # /docs, /redoc, /openapi.json: tắt mặc định, chỉ bật khi phát triển cục bộ.
    enable_docs: bool

    ollama_base_url: str
    embedding_model: str
    llm_model: str

    # Thời gian tối đa cho một lần gọi Ollama. Phải nhỏ hơn AiExplanation__TimeoutSeconds bên BE (10 giây).
    llm_timeout_seconds: float
    embedding_timeout_seconds: float
    llm_temperature: float
    llm_num_ctx: int
    # Số nguyên = số giây (gửi dạng số JSON); chuỗi = Go duration có đơn vị.
    llm_keep_alive: str | int
    # Nạp sẵn model LLM và embedding khi service khởi động, để request đầu không phải chờ nạp model.
    model_warmup: bool
    # Nạp cả LLM khi khởi động (sau embedding). Tắt khi chỉ dùng xếp hạng: đỡ ~1,5 GB RAM và thời gian khởi động.
    llm_warmup: bool
    explanation_max_attempts: int
    # Số lời gọi LLM chạy cùng lúc, nên bằng OLLAMA_NUM_PARALLEL (mặc định 1). Request vượt quá chỉ chờ lượt khi
    # ngân sách thời gian còn đủ, nếu không thì trả 503 ngay thay vì xếp hàng trong Ollama đến khi hết giờ (504).
    llm_max_concurrency: int

    # Đổi độ tương đồng cosine sang aiScore 0..1 bằng một ánh xạ tuyến tính cố định (không chuẩn hóa theo từng
    # request), để cùng một POI luôn nhận cùng một điểm cho cùng một sở thích.
    ranking_similarity_floor: float
    ranking_similarity_ceiling: float
    ranking_lexical_boost: float
    # Hệ số γ của hồ sơ hành vi (UC-10): aiScore = base + γ·(giống POI đã thích − giống POI đã bỏ).
    behavior_adjust_weight: float
    embedding_cache_size: int

    @staticmethod
    def from_env() -> "Settings":
        return Settings(
            api_key=os.getenv("AI_API_KEY", ""),
            allow_anonymous=_get_bool("AI_ALLOW_ANONYMOUS", False),
            enable_docs=_get_bool("AI_ENABLE_DOCS", False),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3"),
            llm_model=os.getenv("LLM_MODEL", "qwen3:1.7b"),
            llm_timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", 90.0),
            embedding_timeout_seconds=_get_float("EMBEDDING_TIMEOUT_SECONDS", 4.0),
            llm_temperature=_get_float("LLM_TEMPERATURE", 0.3),
            llm_num_ctx=_get_int("LLM_NUM_CTX", 4096),
            # -1: giữ model trong RAM mãi; trên CPU, nạp lại model mất 12–32 giây và làm request đầu quá giờ.
            llm_keep_alive=_get_keep_alive("LLM_KEEP_ALIVE", "-1"),
            model_warmup=_get_bool("MODEL_WARMUP", True),
            llm_warmup=_get_bool("LLM_WARMUP", True),
            explanation_max_attempts=max(1, _get_int("EXPLANATION_MAX_ATTEMPTS", 2)),
            llm_max_concurrency=_get_int("LLM_MAX_CONCURRENCY", 1),
            ranking_similarity_floor=_get_float("RANKING_SIMILARITY_FLOOR", 0.30),
            ranking_similarity_ceiling=_get_float("RANKING_SIMILARITY_CEILING", 0.75),
            ranking_lexical_boost=_get_float("RANKING_LEXICAL_BOOST", 0.10),
            behavior_adjust_weight=_get_float("BEHAVIOR_ADJUST_WEIGHT", 0.5),
            embedding_cache_size=_get_int("EMBEDDING_CACHE_SIZE", 5000),
        )

    def validate(self) -> None:
        if not self.allow_anonymous and (not self.api_key or self.api_key == PLACEHOLDER_API_KEY):
            raise RuntimeError(
                "AI_API_KEY must be set to a long random secret, not empty or the .env.example placeholder "
                "(or AI_ALLOW_ANONYMOUS=true for local development only)."
            )
        if self.allow_anonymous and self.api_key:
            raise RuntimeError(
                "AI_ALLOW_ANONYMOUS=true and AI_API_KEY are both set; unset one (anonymous mode would ignore the key)."
            )
        if self.llm_max_concurrency < 1:
            raise RuntimeError("LLM_MAX_CONCURRENCY must be at least 1.")
        if self.ranking_similarity_ceiling <= self.ranking_similarity_floor:
            raise RuntimeError("RANKING_SIMILARITY_CEILING must be greater than RANKING_SIMILARITY_FLOOR.")
        if self.behavior_adjust_weight <= 0:
            raise RuntimeError("BEHAVIOR_ADJUST_WEIGHT must be greater than 0.")
