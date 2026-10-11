# Capstone_AI

Service FastAPI thay Gemini cho 2 tính năng của TripMate BE, model chạy qua Ollama trên CPU (4–6 GB RAM).

| Endpoint | Thay | Model |
|---|---|---|
| `POST /v1/rank-pois` (TM-215) | `HttpPoiRankingProvider` | `bge-m3` |
| `POST /v1/explain-itinerary` (TM-217) | `HttpItineraryExplanationProvider` | `qwen3:1.7b` |
| `GET /health`, `GET /ready` | — | — |

Hai endpoint `/v1/*` cần header `X-TripMate-Ai-Key`. AI chỉ cho điểm và giải thích; CSP bên BE vẫn quyết định giờ mở cửa, ngân sách, thời gian di chuyển (TM-216).

## Chạy
```bash
cp .env.example .env          # đặt AI_API_KEY
docker compose up -d --build  # ollama + ai
docker compose run --rm ollama-pull   # tải model lần đầu (~2,5 GB)
curl localhost:8000/ready
```

## Test
```bash
pip install -r requirements-dev.txt
pytest
```
Test dùng Ollama giả (`tests/fake_ollama.py`), không cần model thật.

## Benchmark (cần model thật)
```bash
python scripts/benchmark.py --key <AI_API_KEY>
```
Mục tiêu: giải thích < 10 giây, xếp hạng < 5 giây.

## Lỗi và dự phòng
401 sai khóa · 502 Ollama/model trả lỗi hoặc JSON hỏng sau khi thử lại · 503 Ollama không tới được · 504 quá thời gian.
BE gặp các mã này thì dùng điểm gốc và lời giải thích dự phòng.
