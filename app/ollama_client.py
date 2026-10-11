"""Client mỏng gọi Ollama (embedding, chat JSON, danh sách model)."""
from __future__ import annotations

from typing import Protocol

import httpx

from .config import Settings


class OllamaError(Exception):
    """Ollama trả lỗi hoặc dữ liệu không hợp lệ (-> 502)."""


class OllamaUnavailable(OllamaError):
    """Không kết nối được tới Ollama (-> 503)."""


class OllamaTimeout(OllamaError):
    """Ollama quá thời gian chờ (-> 504)."""


class LlmClient(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
    async def chat_json(self, system: str, user: str) -> str: ...
    async def list_models(self) -> set[str]: ...
    async def aclose(self) -> None: ...


class OllamaClient:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._http = http or httpx.AsyncClient(base_url=settings.ollama_base_url)

    async def _post(self, path: str, payload: dict, timeout: float) -> dict:
        try:
            resp = await self._http.post(path, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except httpx.TimeoutException as exc:
            raise OllamaTimeout(f"Ollama timeout on {path}") from exc
        except httpx.ConnectError as exc:
            raise OllamaUnavailable("Cannot connect to Ollama") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama error on {path}: {exc}") from exc

    async def embed(self, texts: list[str]) -> list[list[float]]:
        data = await self._post(
            "/api/embed",
            {"model": self._settings.embedding_model, "input": texts},
            self._settings.embed_timeout_seconds,
        )
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            raise OllamaError("Ollama returned an unexpected number of embeddings")
        return embeddings

    async def chat_json(self, system: str, user: str) -> str:
        data = await self._post(
            "/api/chat",
            {
                "model": self._settings.llm_model,
                "stream": False,
                "think": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {
                    "num_ctx": self._settings.llm_num_ctx,
                    "temperature": self._settings.llm_temperature,
                },
            },
            self._settings.llm_timeout_seconds,
        )
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaError("Ollama returned an empty chat response")
        return content

    async def list_models(self) -> set[str]:
        try:
            resp = await self._http.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            return {m["name"] for m in resp.json().get("models", [])}
        except httpx.TimeoutException as exc:
            raise OllamaTimeout("Ollama timeout on /api/tags") from exc
        except httpx.ConnectError as exc:
            raise OllamaUnavailable("Cannot connect to Ollama") from exc
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise OllamaError(f"Ollama error on /api/tags: {exc}") from exc

    async def aclose(self) -> None:
        await self._http.aclose()
