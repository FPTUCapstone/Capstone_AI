"""Client bất đồng bộ cho Ollama HTTP API (/api/embed, /api/chat, /api/tags)."""

from __future__ import annotations

import math
import re
from typing import Any

import httpx

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaError(Exception):
    """Lỗi chung khi gọi Ollama."""


class OllamaUnavailableError(OllamaError):
    """Không kết nối được Ollama, hoặc Ollama trả lỗi 5xx (ví dụ chưa tải model)."""


class OllamaTimeoutError(OllamaError):
    """Ollama không trả lời kịp trong thời gian cho phép."""


class OllamaBadResponseError(OllamaError):
    """Ollama trả về dữ liệu không đúng định dạng mong đợi."""


class OllamaClient:
    def __init__(self, http: httpx.AsyncClient, keep_alive: str | int = "30m") -> None:
        self._http = http
        self._keep_alive = keep_alive

    async def embed(self, model: str, texts: list[str], timeout: float) -> list[list[float]]:
        if not texts:
            return []
        body = {"model": model, "input": texts, "keep_alive": self._keep_alive}
        data = await self._post("/api/embed", body, timeout)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaBadResponseError("Embedding response has an unexpected shape.")
        return _to_vectors(embeddings)

    async def chat_json(
        self,
        model: str,
        system: str,
        user: str,
        schema: dict[str, Any],
        timeout: float,
        temperature: float,
        num_ctx: int,
        num_predict: int,
    ) -> str:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            # Ollama ép đầu ra theo JSON schema (structured outputs).
            "format": schema,
            # Tắt chế độ suy luận của Qwen3: nếu bật, model sinh thêm đoạn <think> dài và vượt timeout.
            "think": False,
            "keep_alive": self._keep_alive,
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
        }
        data = await self._post("/api/chat", body, timeout)
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OllamaBadResponseError("Chat response has no content.")
        return _THINK_BLOCK.sub("", content).strip()

    async def load_model(self, model: str, timeout: float) -> None:
        """Nạp model sinh chữ vào bộ nhớ mà không sinh chữ (prompt rỗng), giữ theo keep_alive."""
        await self._post("/api/generate", {"model": model, "prompt": "", "keep_alive": self._keep_alive}, timeout)

    async def list_models(self, timeout: float = 3.0) -> set[str]:
        try:
            response = await self._http.get("/api/tags", timeout=timeout)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(str(exc)) from exc
        if response.status_code != 200:
            raise OllamaUnavailableError(f"Ollama /api/tags returned {response.status_code}.")
        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaBadResponseError("Ollama /api/tags returned invalid JSON.") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise OllamaBadResponseError("Ollama /api/tags returned an unexpected payload.")
        names: set[str] = set()
        for item in models:
            name = (item.get("name") or item.get("model")) if isinstance(item, dict) else None
            if not isinstance(name, str) or not name:
                raise OllamaBadResponseError("Ollama /api/tags listed a model without a name.")
            names.add(name)
            if name.endswith(":latest"):
                names.add(name[: -len(":latest")])
        return names

    async def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        try:
            response = await self._http.post(path, json=body, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(str(exc)) from exc

        if response.status_code >= 500 or response.status_code == 404:
            # 404 ở Ollama thường nghĩa là model chưa được pull.
            raise OllamaUnavailableError(f"Ollama {path} returned {response.status_code}: {response.text[:200]}")
        if response.status_code != 200:
            raise OllamaBadResponseError(f"Ollama {path} returned {response.status_code}: {response.text[:200]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaBadResponseError("Ollama returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise OllamaBadResponseError("Ollama returned an unexpected payload.")
        return data


def _to_vectors(embeddings: list[Any]) -> list[list[float]]:
    """Mỗi vector phải là danh sách số hữu hạn, không rỗng và cùng số chiều. Nếu không, cosine âm thầm ra 0 hoặc NaN
    (zip cắt bớt vector lệch chiều) và POI nhận điểm 0 thay vì service báo lỗi 502."""
    vectors: list[list[float]] = []
    for vector in embeddings:
        if not isinstance(vector, list) or not vector or not all(_is_finite_number(x) for x in vector):
            raise OllamaBadResponseError("Embedding vector is not a non-empty list of finite numbers.")
        if vectors and len(vector) != len(vectors[0]):
            raise OllamaBadResponseError("Embedding vectors have different dimensions.")
        vectors.append([float(x) for x in vector])
    return vectors


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # số nguyên JSON quá lớn để đổi sang float
        return False
