"""Cấu hình đọc từ biến môi trường (xem .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    llm_model: str = "qwen3:1.7b"
    llm_num_ctx: int = 4096
    llm_temperature: float = 0.3
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 1
    embed_timeout_seconds: float = 15.0
    embed_cache_size: int = 2000
    ranking_similarity_floor: float = 0.30
    ranking_similarity_ceiling: float = 0.75
    max_candidates: int = 200

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.environ.get("AI_API_KEY", ""),
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", cls.ollama_base_url).rstrip("/"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", cls.embedding_model),
            llm_model=os.environ.get("LLM_MODEL", cls.llm_model),
            llm_num_ctx=_int("LLM_NUM_CTX", cls.llm_num_ctx),
            llm_temperature=_float("LLM_TEMPERATURE", cls.llm_temperature),
            llm_timeout_seconds=_float("LLM_TIMEOUT_SECONDS", cls.llm_timeout_seconds),
            llm_max_retries=_int("LLM_MAX_RETRIES", cls.llm_max_retries),
            embed_timeout_seconds=_float("EMBED_TIMEOUT_SECONDS", cls.embed_timeout_seconds),
            embed_cache_size=_int("EMBED_CACHE_SIZE", cls.embed_cache_size),
            ranking_similarity_floor=_float("RANKING_SIMILARITY_FLOOR", cls.ranking_similarity_floor),
            ranking_similarity_ceiling=_float("RANKING_SIMILARITY_CEILING", cls.ranking_similarity_ceiling),
            max_candidates=_int("MAX_CANDIDATES", cls.max_candidates),
        )
