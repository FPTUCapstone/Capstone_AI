"""Ollama giả cho test: embedding theo túi-từ băm, chat trả JSON do test cài đặt."""
from __future__ import annotations

import hashlib
import json
import re

from app.ollama_client import OllamaError
from app.textutil import normalize

DIM = 4096  # đủ lớn để ít va chạm băm giữa các từ


def _vec(text: str) -> list[float]:
    v = [0.0] * DIM
    for word in re.findall(r"\w+", normalize(text)):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


class FakeOllama:
    def __init__(self, chat_replies: list[str] | None = None, models: set[str] | None = None):
        self.chat_replies = list(chat_replies or [])
        self.models = models if models is not None else {"bge-m3:latest", "qwen3:1.7b"}
        self.embed_calls: list[list[str]] = []
        self.chat_calls: list[tuple[str, str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [_vec(t) for t in texts]

    async def chat_json(self, system: str, user: str) -> str:
        self.chat_calls.append((system, user))
        if not self.chat_replies:
            raise OllamaError("no scripted reply")
        return self.chat_replies.pop(0)

    async def list_models(self) -> set[str]:
        return self.models

    async def aclose(self) -> None:
        pass


def explain_reply(*pairs: tuple[int, str]) -> str:
    return json.dumps(
        {"items": [{"sequenceNo": s, "friendlyExplanation": t} for s, t in pairs]},
        ensure_ascii=False,
    )
