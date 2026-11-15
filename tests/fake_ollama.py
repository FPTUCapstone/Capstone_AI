"""Ollama giả lập cho test: trả lời /api/embed, /api/chat, /api/tags đúng định dạng của Ollama thật.

- Embedding: vector "bag of words" (băm từ đã bỏ dấu vào 256 chiều), nên văn bản chung nhiều từ thì cosine cao.
- Chat: đọc payload JSON trong prompt và trả về mỗi mục một câu tiếng Việt, theo đúng JSON schema được yêu cầu.
Có thể chỉnh `chat_mode` để giả lập model trả lời sai (lệch số mục, chữ Hán, câu tiếng Anh, JSON hỏng…).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.ranking import normalize_text

DIMENSIONS = 256


def fake_embedding(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for word in normalize_text(text).replace(",", " ").replace(".", " ").replace(":", " ").split():
        if len(word) < 2:
            continue
        index = int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSIONS
        vector[index] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class FakeOllama:
    def __init__(self, models: tuple[str, ...] = ("bge-m3:latest", "qwen3:1.7b")) -> None:
        self.models = list(models)
        self.chat_mode = "ok"
        self.chat_modes_queue: list[str] = []
        self.embed_calls = 0
        self.embedded_texts = 0
        self.chat_calls = 0
        self.last_chat_body: dict[str, Any] | None = None
        self.last_embed_body: dict[str, Any] | None = None
        self.generate_bodies: list[dict[str, Any]] = []
        self.fail_with: Exception | None = None
        self.status_override: int | None = None

    # ----- MockTransport -----
    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail_with is not None:
            raise self.fail_with
        if self.status_override is not None:
            return httpx.Response(self.status_override, text="error")
        body = json.loads(request.content) if request.content else {}
        status, payload = self.respond(request.method, request.url.path, body)
        return httpx.Response(status, json=payload)

    def respond(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/api/tags":
            return 200, {"models": [{"name": name} for name in self.models]}
        if method == "POST" and path == "/api/embed":
            self.embed_calls += 1
            self.last_embed_body = body
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            self.embedded_texts += len(texts)
            return 200, {"model": body["model"], "embeddings": [fake_embedding(t) for t in texts]}
        if method == "POST" and path == "/api/generate":
            # Prompt rỗng: Ollama chỉ nạp model vào bộ nhớ, không sinh chữ.
            self.generate_bodies.append(body)
            return 200, {"model": body["model"], "done": True, "done_reason": "load", "response": ""}
        if method == "POST" and path == "/api/chat":
            self.chat_calls += 1
            self.last_chat_body = body
            mode = self.chat_modes_queue.pop(0) if self.chat_modes_queue else self.chat_mode
            return 200, {"model": body["model"], "done": True, "message": {"role": "assistant", "content": self._chat(body, mode)}}
        return 404, {"error": "not found"}

    def _chat(self, body: dict[str, Any], mode: str) -> str:
        user = body["messages"][-1]["content"]
        payload = json.loads(user[user.index("{") : user.rindex("}") + 1])
        english = "items" in payload
        items = payload["items"] if english else payload["cacMuc"]
        preferences = ", ".join(payload.get("soThich", [])) or "chuyến đi"
        explained = []
        for index, item in enumerate(items):
            if english:
                text = (
                    f"{item.get('name', 'This stop')} fits your day at {item['arrival']}."
                    if item["kind"] == "visit"
                    else f"Take a short break at {item['arrival']} before the rest of the trip."
                )
            else:
                name = item.get("ten", "điểm dừng")
                text = (
                    f"{name} được xếp lúc {item['den']} vì phù hợp với sở thích {preferences}."
                    if item["loai"] == "tham quan"
                    else f"Nghỉ ngơi lúc {item['den']} để giữ sức cho phần còn lại của lịch trình."
                )
            sequence = item["sequenceNo"]
            if mode == "cjk" and index == 0:
                text = "这是一个很好的地方"
            if mode == "english" and index == 0:
                text = "This stop fits your interest in culture."
            if mode == "sunrise" and index == 0:
                text = "Bạn ghé đây để ngắm bình minh trên biển."
            if mode == "sunset" and index == 0:
                text = "You stop here to watch the sunset over the sea." if english else "Bạn ghé đây để ngắm hoàng hôn."
            if mode == "misnumbered":
                sequence = 100 + index
            if mode == "too_long":
                text = ("Đây là một câu rất dài. " * 40).strip()
            explained.append({"sequenceNo": sequence, "poiId": item.get("poiId"), "friendlyExplanation": text})
        if mode == "missing_item":
            explained = explained[:-1]
        if mode == "not_json":
            return "Xin lỗi, tôi không thể trả lời."
        if mode == "with_think":
            return "<think>suy nghĩ</think>" + json.dumps({"items": explained}, ensure_ascii=False)
        return json.dumps({"items": explained}, ensure_ascii=False)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def create_fake_ollama_app(fake: FakeOllama | None = None) -> FastAPI:  # pragma: no cover - dùng cho kiểm thử end-to-end
    """ASGI app chạy FakeOllama như một server Ollama thật:
    uvicorn --factory tests.fake_ollama:create_fake_ollama_app --port 11434
    """
    fake = fake or FakeOllama()
    server = FastAPI()

    @server.api_route("/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request) -> JSONResponse:
        raw = await request.body()
        body = json.loads(raw) if raw else {}
        status, payload = fake.respond(request.method, "/" + path, body)
        return JSONResponse(status_code=status, content=payload)

    return server
