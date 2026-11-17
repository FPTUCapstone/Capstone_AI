# TripMate AI

Service AI riêng của TripMate, thay cho Gemini ở hai tính năng của `Capstone_BE`:

| Tính năng BE | Endpoint | Model (chạy trên Ollama) | Giấy phép |
| --- | --- | --- | --- |
| TM-215: xếp hạng POI theo ngữ nghĩa (`IPoiRankingProvider`) | `POST /v1/rank-pois` | `bge-m3` (embedding đa ngôn ngữ) | MIT |
| TM-217: giải thích lịch trình (`IItineraryExplanationProvider`) | `POST /v1/explain-itinerary` | `qwen3:1.7b` (LLM) | Apache 2.0 |

Không cần GPU: cả hai model chạy được trên CPU (khoảng 3–4 GB RAM). Xếp hạng không cần huấn luyện; phần giải
thích dùng được ngay và có thể fine-tune sau (xem [Huấn luyện](#huấn-luyện)).

## Kiến trúc

```
Capstone_BE (api) ──HTTP nội bộ + X-TripMate-Ai-Key──> tripmate-ai (FastAPI) ──> ollama (bge-m3, qwen3:1.7b)
```

- **Xếp hạng:** so cosine giữa embedding mô tả POI (tên, danh mục, tag) với embedding của sở thích, lấy giá trị
  lớn hơn giữa "toàn bộ sở thích" và "từng sở thích", đổi sang `aiScore` 0..1 bằng ánh xạ tuyến tính cố định,
  cộng thêm một chút khi tên sở thích xuất hiện trong danh mục/tag. Embedding POI được cache trong bộ nhớ.
- **Giải thích:** dựng prompt tiếng Việt (cùng quy tắc với prompt Gemini hiện có), gọi Qwen3 với
  `format` = JSON schema và `think: false`, rồi kiểm tra đầu ra: đủ số mục, câu không rỗng, tối đa 500 ký tự,
  không lẫn chữ Hán hay dấu câu toàn khổ (`，。`), và ở chế độ `"vi"` phải có ít nhất một chữ cái tiếng Việt. Câu
  nhắc bình minh hoặc hoàng hôn cho một mục không nằm trong khung giờ đó cũng bị loại, và tag "bình minh"/"hoàng
  hôn" của mục như vậy không được đưa vào prompt ([`app/daylight.py`](app/daylight.py)). Hỏng
  thì thử lại trong thời gian còn lại; vẫn hỏng thì trả 422 để BE dùng lời giải thích dự phòng mà không gọi lại service.
- **Sở thích bị bỏ dấu:** BE chuẩn hóa sở thích thành chữ không dấu ("van hoa"). Service khôi phục dấu, vì
  embedding và LLM hiểu tiếng Việt có dấu tốt hơn nhiều: trước hết từ tag/danh mục có dấu của chính các POI trong
  request, rồi từ từ điển du lịch [`app/vocabulary.py`](app/vocabulary.py) (nhãn sở thích của web, danh mục và tag
  tiếng Việt). Đo trên GPU ngày 2026-10-12 với 60 POI: không khôi phục thì xếp hạng gần như ngẫu nhiên (khách sạn
  đứng đầu, nhà hàng đứng cuối cho "biển, ẩm thực, văn hóa"); có khôi phục thì cho đúng thứ hạng như khi gửi có dấu.

## Hợp đồng API

Tất cả trường dùng camelCase, giống `System.Text.Json` (`JsonSerializerDefaults.Web`) bên BE. Hai endpoint `/v1/*`
yêu cầu header `X-TripMate-Ai-Key`; khóa được kiểm tra trước khi đọc body.

`POST /v1/rank-pois`

```json
{ "preferenceTokens": ["van hoa", "am thuc"],
  "candidates": [{ "poiId": 1, "name": "Chợ Hàn", "categoryName": "Chợ", "tagNames": ["ẩm thực"] }] }
→ { "ranked": [{ "poiId": 1, "aiScore": 0.82, "reason": "Khớp sở thích: ẩm thực" }] }
```

Trường tùy chọn `behavior` (UC-10, hồ sơ hành vi): POI du khách đã thích/bỏ kèm trọng số BE đã tính, có thể nằm
ngoài `candidates`. Thiếu trường này (hoặc cả hai danh sách rỗng) thì kết quả y hệt như trước.

```json
"behavior": {
  "liked":    [{ "poiId": 12, "name": "...", "categoryName": "...", "tagNames": ["..."], "weight": 1.0 }],
  "disliked": [{ "poiId": 7,  "name": "...", "categoryName": "...", "tagNames": ["..."], "weight": 0.7 }]
}
```

- Điểm: `aiScore = clamp01(base + γ·(L − L̄))`, với `base` là điểm theo sở thích như trước (0.5 khi không có sở
  thích), độ lệch `L = S(liked) − S(disliked)`, `L̄` là trung bình của `L` trên mọi ứng viên trong request,
  `S(tập)` là trung bình có trọng số của cùng ánh xạ cosine → điểm giữa POI ứng viên và từng POI trong tập (0 khi tập
  rỗng), `γ` = `BEHAVIOR_ADJUST_WEIGHT`. Có hồ sơ mà không có sở thích thì vẫn xếp hạng.
- Vì sao trừ `L̄`: với bge-m3, hai POI bất kỳ đã giống nhau ở mức nền cao hơn `RANKING_SIMILARITY_FLOOR`. Đo
  2026-11-11 trên 60 ứng viên, không trừ thì một POI đã thích đẩy mọi ứng viên lên khoảng 0,27 (4 POI chạm 1,0) và
  một POI đã bỏ kéo 17/60 ứng viên về 0. Trừ rồi thì hồ sơ chỉ dịch chuyển các ứng viên so với nhau (tổng bằng 0):
  bảo tàng khác +0,31, chùa khác −0,17 đến −0,26, POI không liên quan gần như đứng yên.
- `reason` nối thêm `· giống <tên POI đã thích giống nhất>` khi phần hành vi đẩy điểm lên ít nhất 0,1 và nhiều hơn
  phần sở thích; không bao giờ nêu POI đã bỏ, và không nói một POI giống chính nó.
- Mỗi bên tối đa 50 POI (dư thì cắt bớt, không 422); `weight` phải > 0 (không thì 422).

`POST /v1/explain-itinerary`: thân request chính là `ItineraryExplanationInput` của BE (`items`, `context`, enum
`kind` dạng `"visit"`/`"rest"`); trả về `{ "items": [{ "sequenceNo", "poiId", "friendlyExplanation" }] }`.
Mẫu đầy đủ: [`samples/`](samples).

- Trường tùy chọn `"language"`: `"vi"` (mặc định) hoặc `"en"`. BE hiện không gửi trường này, nên lời giải thích
  là tiếng Việt như TM-217. Gửi `"en"` thì service dùng prompt tiếng Anh với cùng dữ liệu.
- Service chỉ nhận câu khi `poiId` model trả về khớp đúng mục (mục nghỉ không có POI: `null`), nên một câu không
  bao giờ bị gắn sang điểm khác. Độ dài tối đa 500 tính theo đơn vị UTF-16, giống BE.

Giới hạn đầu vào (rộng hơn giới hạn dữ liệu của BE, chỉ để chặn request bất thường):

- Body lớn hơn 1 MiB: 413.
- Hơn 200 `candidates` hoặc hơn 50 `items`: 422. `preferenceTokens`, danh sách tag và `behavior.liked` /
  `behavior.disliked` hơn 50 phần tử thì bị cắt bớt, không bị từ chối.
- Chuỗi quá dài: 422. Tối đa: tên POI 400 ký tự, danh mục 200, mỗi tag 120, `cspRecommendationReason` 1000, mỗi
  sở thích 1000, `timeZoneId` 64.
- Thời điểm không có độ lệch UTC (ví dụ `2026-10-20T01:30:00`, thiếu `Z` hay `+00:00`): 422.
- `timeZoneId` phải là mã IANA (ví dụ `Asia/Ho_Chi_Minh`), không thì 422.

| Mã lỗi | Ý nghĩa | BE xử lý `rank-pois` | BE xử lý `explain-itinerary` |
| --- | --- | --- | --- |
| 401 | Sai hoặc thiếu khóa | `InvalidResponse` | `InvalidResponse` |
| 413 | Body lớn hơn 1 MiB | `InvalidResponse` | `InvalidResponse` |
| 422 | Request sai định dạng/vượt giới hạn; riêng giải thích: output model vẫn sai sau khi service đã tự thử lại | `InvalidResponse` | `InvalidResponse`, dùng lời giải thích dự phòng ngay |
| 502 | Ollama trả dữ liệu hỏng hoặc lỗi 4xx (trừ 404) | `ServerError` | `ServerError` (thử lại một lần) |
| 503 | Ollama không chạy hoặc chưa tải model; riêng giải thích: model bận (xem `LLM_MAX_CONCURRENCY`) | `ServerError` | `ServerError` (thử lại một lần) |
| 504 | Model không trả lời kịp | `ServerError` (log `outcome=server-error`) | `Timeout` |

BE chỉ thử lại phía giải thích với 429, 502 hoặc 503. Mã 422 cho output model không hợp lệ và mã 504 timeout
đều dùng dự phòng ngay; mọi lỗi xếp hạng cũng dùng dự phòng ngay.
Log xếp hạng bên BE chỉ ghi `outcome`, không ghi mã HTTP:
sai khóa (401) trông giống hệt `invalid-response` do response hỏng, nên khi gặp `invalid-response` hãy xem log của
service này. Log giải thích bên BE có ghi `httpStatus`.

`GET /health` (sống hay chết) và `GET /ready` (Ollama có đủ model chưa) không cần khóa.

## Chạy

### Cùng với BE (khuyên dùng)

Clone repo này cạnh `Capstone_BE` (cùng thư mục cha), rồi trong `Capstone_BE`:

```bash
# .env của BE
TRIPMATE_AI_API_KEY=<khóa ngẫu nhiên, ví dụ: python -c "import secrets; print(secrets.token_urlsafe(32))">
AiRanking__Provider=TripMateAi
AiRanking__Endpoint=http://ai:8000/v1/rank-pois
AiRanking__ApiKey=<cùng giá trị TRIPMATE_AI_API_KEY>
AiExplanation__Enabled=true
AiExplanation__Provider=TripMateAi
AiExplanation__Endpoint=http://ai:8000/v1/explain-itinerary
AiExplanation__ApiKey=<cùng giá trị TRIPMATE_AI_API_KEY>
# Mỗi lần một lời giải thích, khớp LLM_MAX_CONCURRENCY=1 của service
AiExplanation__MaxConcurrency=1

docker compose --profile ai up -d --build
```

Lần đầu `ollama-init` tải khoảng 2,5 GB model vào volume `tripmate-ollama-data`; các lần sau model đã có nên bỏ
qua bước tải và khởi động ngay. Stack chạy riêng ở dưới đặt tên volume cố định `tripmate-ollama-data`; khi profile
`ai` của BE cũng đặt `name: tripmate-ollama-data` cho volume (đề xuất cho patch BE) thì hai stack dùng chung model
và chỉ tải một lần. Nếu đang chạy stack riêng của repo này, chạy `docker compose down` trong `Capstone_AI` trước
khi bật profile `ai`, để không chạy hai Ollama cùng lúc.
Không có `--profile ai` thì BE chạy như cũ với Gemini. Muốn quay lại Gemini: đặt hai dòng `Provider` về `Gemini`
**và** trả lại `Endpoint` HTTPS, `ApiKey` và `ModelName` của Gemini (validator của BE từ chối `http://ai:8000` và
thiếu `ModelName` khi dùng Gemini). Tắt hẳn AI không cần khóa: `AiRanking__Enabled=false`, `AiExplanation__Enabled=false`.

- Biến tinh chỉnh của service (`LLM_NUM_CTX`, `RANKING_SIMILARITY_FLOOR` / `RANKING_SIMILARITY_CEILING`,
  `EMBEDDING_TIMEOUT_SECONDS`, `LLM_KEEP_ALIVE`, `LLM_MAX_CONCURRENCY`…) đặt trong `.env` của BE, cùng tên như
  [`.env.example`](.env.example). `.env` của repo này không được dùng ở đây. Lưu ý: patch BE hiện chỉ chuyển
  `AI_API_KEY`, `EMBEDDING_MODEL`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS` vào container; các biến còn lại chỉ có tác
  dụng khi profile `ai` khai báo thêm chúng trong `environment:` (đề xuất cho patch BE).
- Service chạy trên máy khác thì phải đặt sau HTTPS (reverse proxy) hoặc trong mạng riêng: khóa
  `X-TripMate-Ai-Key` được gửi kèm mọi request, HTTP thường qua mạng ngoài sẽ lộ khóa và dữ liệu lịch trình.

### Chạy riêng để phát triển

```bash
cp .env.example .env            # đặt AI_API_KEY
docker compose up -d --build    # ollama + tải model + service ở cổng 8000
curl http://localhost:8000/ready
docker compose down             # xong việc, trước khi chạy BE với --profile ai
```

Compose tự đặt tên container (`capstone_ai-ai-1`…, xem `docker compose ps`) để không trùng tên `tripmate-*` của
profile `ai` bên BE. Muốn xem Swagger ở `/docs`: đặt `AI_ENABLE_DOCS=true` (chỉ khi phát triển).

Không dùng Docker: cài [Ollama](https://ollama.com), chạy `ollama pull bge-m3 && ollama pull qwen3:1.7b`, rồi

```bash
python -m venv .venv            # Windows: py -m venv .venv
. .venv/bin/activate            # Linux/macOS
. .venv/Scripts/activate        # Windows, Git Bash
# .venv\Scripts\Activate.ps1    # Windows, PowerShell
pip install -r requirements-dev.txt
AI_API_KEY=dev-key OLLAMA_BASE_URL=http://localhost:11434 uvicorn app.main:app --port 8000
```

PowerShell không nhận cú pháp `BIEN=giá-trị lệnh`: đặt `$env:AI_API_KEY="dev-key"` và
`$env:OLLAMA_BASE_URL="http://localhost:11434"` trước, rồi chạy `uvicorn app.main:app --port 8000`.

## Đo độ trễ trên máy demo (bắt buộc trước khi bật cho người dùng)

Script cần `httpx`. Có Python trên máy và đang chạy stack riêng (cổng `127.0.0.1:8000`):

```bash
pip install -r requirements-dev.txt   # hoặc chỉ: pip install httpx
python scripts/benchmark.py --url http://localhost:8000 --key <AI_API_KEY> --runs 10
```

Không có Python trên máy, hoặc chạy cùng BE (profile `ai` không mở cổng ra máy): chạy script bằng image của
service, trong mạng của container `ai` (image không chứa `scripts/` và `samples/`, nên mount repo vào):

```bash
MSYS_NO_PATHCONV=1 docker run --rm --network container:tripmate-ai -v "$PWD:/w:ro" -w /w \
  tripmate-ai:latest python scripts/benchmark.py --url http://127.0.0.1:8000 --key <AI_API_KEY> --runs 10
```

`tripmate-ai` là container của profile BE; với stack riêng thay bằng `capstone_ai-ai-1` (hoặc tên trong
`docker compose ps`). `MSYS_NO_PATHCONV=1` chỉ cần trong Git Bash; trong PowerShell bỏ nó và dùng `-v "${PWD}:/w:ro"`.

Script đo cả mẫu nhỏ (`rank_request.json` 15 ứng viên, `explain_request.json` 3 mục) lẫn mẫu cỡ BE:
`rank_request_60.json` (60 ứng viên, đúng số BE gửi tối đa) và `explain_request_8.json`, `explain_request_12.json`
(lịch trình cả ngày 720 phút ở Đà Nẵng, có mục nghỉ). Mỗi dòng kết quả ghi tên mẫu, lần đầu, median, p95, max và số lần
lỗi. Mẫu cỡ BE được tạo từ danh mục POI của `training/llm` bằng `python scripts/make_backend_samples.py`; test kiểm tra
file trong `samples/` khớp với script. Số liệu tham khảo trên GPU laptop (RTX 3050 4 GB): lịch trình 8 mục mất
6–7 giây và đôi khi chạm hạn 9 giây của service lúc đó (504, BE dùng lời giải thích dự phòng; từ 2026-11-17 mặc định là 90 giây, xem dưới). Máy không có GPU thì chậm
hơn nhiều: mốc đo trên 4 vCPU ở [CPU benchmark](training/llm/README.md#cpu-benchmark-mốc-4-vcpu) cho thấy chỉ lịch
trình 2 mục tiếng Anh (8,6 giây) lọt hạn, còn lịch trình 8 mục mất 48–57 giây.

Model đang nằm trên máy demo (2026-10-14): `tripmate-explainer` được tạo lại từ GGUF của kernel v5, nên khớp với
[mốc số liệu](training/llm/README.md#kết-quả). Kiểm bằng `ollama show tripmate-explainer --modelfile`: dòng `FROM`
phải trỏ tới blob `sha256:c8e0328489fec78760e26692394ff473149717b2003c5a0b70f0ac93fa2ded63`, đúng `ggufSha256` trong
`status.json` của lần chạy đó. Tag `tripmate-explainer-v4` là model cũ, giữ để quay lui; xóa bằng
`ollama rm tripmate-explainer-v4` khi không cần nữa (giải phóng ~1,1 GB trên ổ C:).

Đo nhanh v5 trên GPU laptop qua đúng đường chạy của service (`training/llm/evaluate_model.py --timeout 9 --limit 20`
trên `eval.jsonl`): 20/20 lịch trình được service nhận, 100% câu đạt quy tắc, p50 2,0 giây, p95 3,1 giây. Nhưng lần
gọi **đầu tiên** sau `ollama create` hoặc sau khi Ollama khởi động lại mất 9,4 giây — vượt hạn 9 giây — ngay cả với
lịch trình 2 mục, vì phải nạp 1,1 GB trọng số vào VRAM. `MODEL_WARMUP=true` của service lo việc này khi service khởi
động; nhưng nếu nạp lại model hay restart Ollama **sau** khi service đã chạy thì phải gọi thử một lần trước khi demo.

Ngưỡng theo cấu hình hiện tại của BE: giải thích dưới 10 giây (`AiExplanation__TimeoutSeconds`), xếp hạng dưới
5 giây (`Personalization:ProviderTimeout`, biến môi trường `Personalization__ProviderTimeout`). Nếu vượt:

- Giải thích chậm: giữ `qwen3:1.7b`, giảm `LLM_NUM_CTX`, hoặc tăng `AiExplanation__TimeoutSeconds` bên BE (tối đa
  30 giây tổng) và `LLM_TIMEOUT_SECONDS` bên service (luôn nhỏ hơn timeout của BE).
- Lời giải thích chạy nền (`AiExplanation__BackgroundEnabled=true`): BE trả lịch ngay với câu mẫu rồi mới gọi service ở
  nền, giới hạn `AiExplanation__BackgroundTimeoutSeconds` (mặc định 100 giây). Vì vậy `LLM_TIMEOUT_SECONDS` mặc định là
  **90 giây**, nhỏ hơn giới hạn nền của BE. Số đo trên GPU laptop Quadro P1000 với model đã tinh chỉnh: 3 / 8 / 12
  điểm dừng mất khoảng 15 / 39 / 47 giây, nên không thể chờ đồng bộ. Nếu BE vẫn chờ đồng bộ (không bật chạy nền)
  thì phải đặt `LLM_TIMEOUT_SECONDS` nhỏ hơn `AiExplanation__TimeoutSeconds` như đã nói ở trên.
- Xếp hạng chậm ở lần đầu: do chưa có cache embedding; các lần sau nhanh hơn nhiều. Máy yếu có thể đổi
  `EMBEDDING_MODEL=paraphrase-multilingual`. Tăng `EMBEDDING_TIMEOUT_SECONDS` thì phải tăng
  `Personalization__ProviderTimeout` bên BE theo: `EMBEDDING_TIMEOUT_SECONDS` luôn nhỏ hơn
  `Personalization__ProviderTimeout` trừ khoảng 0,5 giây tính điểm (mặc định 4 và 5 giây).
- Xem phân bố `aiScore` trên dữ liệu POI thật rồi chỉnh `RANKING_SIMILARITY_FLOOR` / `RANKING_SIMILARITY_CEILING`
  để điểm trải đều trong 0..1.

Khi chạy cùng BE, các biến trên đặt trong `.env` của BE (xem [Cùng với BE](#cùng-với-be-khuyên-dùng)).

## Cấu hình

Xem [`.env.example`](.env.example). Quan trọng nhất: `AI_API_KEY` (bắt buộc; service từ chối khởi động nếu thiếu,
trừ khi đặt `AI_ALLOW_ANONYMOUS=true` khi phát triển), `EMBEDDING_MODEL`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`.

- `AI_ALLOW_ANONYMOUS=true` chỉ được dùng khi `AI_API_KEY` để trống; đặt cả hai thì service từ chối khởi động.
- `AI_ENABLE_DOCS` (mặc định `false`): `/docs`, `/redoc`, `/openapi.json` tắt, trừ khi đặt `true`. Chỉ bật khi
  phát triển trên máy mình.
- `LLM_KEEP_ALIVE` (mặc định `-1` = giữ model trong RAM mãi, khoảng 1,5 GB cho `qwen3:1.7b`): thời lượng có đơn vị
  kiểu Go (`30m`, `1h`) hoặc số giây nguyên. Giá trị khác làm service dừng khi khởi động. Trên CPU, nạp lại model
  mất 12–32 giây, đủ làm một request quá giờ.
- `MODEL_WARMUP` (mặc định `true`): khi khởi động, service nạp sẵn model ở chế độ chạy nền, nên request đầu tiên
  không phải chờ nạp model. Nạp embedding trước, rồi LLM. Ollama chưa nhận kết nối thì thử lại mỗi 2 giây, tổng
  cộng tối đa 60 giây. Trong lúc nạp, `/v1/rank-pois` trả ngay 503 "The model is still loading." cho tới khi
  embedding nạp xong, và `/v1/explain-itinerary` trả 503 cho tới khi cả hai nạp xong; BE coi 503 là lỗi và dùng
  điểm/lời giải thích dự phòng. Lý do: nạp bge-m3 trên CPU lâu hơn hạn 4 giây của request; request bị hủy giữa chừng
  làm Ollama hủy luôn lần nạp, nên mọi request sau khi restart đều lỗi 504. Hết 60 giây mà chưa nạp xong thì
  endpoint mở lại và ghi log `model_warmup failed`.
- `LLM_WARMUP` (mặc định `true`): có nạp LLM khi khởi động hay không. Đặt `false` khi chỉ bật xếp hạng
  (`AiExplanation__Enabled=false` bên BE): đỡ khoảng 1,5 GB RAM và thời gian khởi động. Đo trên CPU (2026-11-11):
  để `true` thì vài giây sau khi xếp hạng mở, LLM vẫn đang nạp cùng lúc nên 1–2 request xếp hạng đầu có thể quá hạn
  4 giây (504); đặt `false` thì không gặp.
- `LLM_MAX_CONCURRENCY` (mặc định 1, khớp `OLLAMA_NUM_PARALLEL=1` mặc định của Ollama): số lời giải thích chạy
  cùng lúc. Request đến sau chỉ chờ chỗ trống khi ngân sách thời gian còn đủ, không thì trả ngay 503 "model bận"
  (BE thử lại một lần). Vì vậy khi dùng TripMateAi, đặt `AiExplanation__MaxConcurrency=1` bên BE.
- `LLM_MODEL`: muốn model lớn hơn thì dùng `qwen3:4b-instruct`. Không dùng `qwen3:4b` hay `qwen3:4b-thinking*`:
  các thẻ này chỉ có chế độ suy nghĩ và bỏ qua `think: false`.
- `BEHAVIOR_ADJUST_WEIGHT` (mặc định `0.5`, phải > 0): hệ số γ của hồ sơ hành vi trong `/v1/rank-pois` (xem
  [Hợp đồng API](#hợp-đồng-api)). Hiệu chỉnh theo benchmark học hành vi của UC-10.
- `AI_MEM_LIMIT` (mặc định `512m`): giới hạn RAM của container `ai` trong `docker-compose.yml` của repo này.

## Kiểm thử

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Test dùng một Ollama giả lập ([`tests/fake_ollama.py`](tests/fake_ollama.py)) trả lời đúng định dạng API của Ollama,
nên chạy được trong CI mà không cần tải model. Chạy Ollama giả lập như server thật:
`uvicorn --factory tests.fake_ollama:create_fake_ollama_app --port 11434`.

## Huấn luyện

Service chạy được với model gốc `qwen3:1.7b`. Model giải thích đã fine-tune (`tripmate-explainer`) cho kết quả tốt
hơn hẳn; cách huấn luyện, dữ liệu và lệnh chạy lại nằm trong [`training/llm`](training/llm).

Bộ công cụ huấn luyện được ghim hết (commit llama.cpp, phiên bản Ollama, revision model gốc trên Hugging Face, thư
viện Python, image Kaggle), và `status.json` của mỗi lần chạy ghi lại bản thật cùng checksum GGUF: xem
[cố định phiên bản](training/llm/README.md#cố-định-phiên-bản-bộ-công-cụ).

| Việc | Trạng thái | Thư mục |
| --- | --- | --- |
| Fine-tune Qwen3-1.7B bằng QLoRA cho lời giải thích, xuất GGUF Q4_K_M, nạp vào Ollama | **Xong** (Kaggle T4, kernel v5, 2026-10-14) | [`training/llm`](training/llm) |
| Học xếp hạng (LightGBM learning-to-rank) | Chưa làm: cần đủ dữ liệu phản hồi thật từ BE | [`training/ranking`](training/ranking) |

Kết quả trên tập đánh giá (tỉ lệ lịch trình mà mọi câu giải thích đều qua bộ kiểm tra; số liệu đầy đủ ở
[`training/llm/README.md`](training/llm/README.md#kết-quả)):

| Tập | `qwen3:1.7b` gốc | `tripmate-explainer` |
| --- | ---: | ---: |
| eval (45 lịch trình × vi/en) | 39% | **99%** |
| unseen (20 lịch trình × vi/en, POI chưa từng gặp) | 32% | **98%** |

Dùng model đã fine-tune với Compose:

1. Tải `tripmate-explainer-q4_k_m.gguf` và `Modelfile` từ output của kernel Kaggle vào cùng một thư mục trên host
   (mặc định `./models`; thư mục này bị Git bỏ qua).
2. Đặt `LLM_MODEL=tripmate-explainer`, `TRIPMATE_MODEL_DIR=./models` và
   `LLM_MODELFILE=/models/Modelfile` trong `.env`.
3. Chạy `docker compose up -d --build`. `ollama-init` sẽ tạo model local nếu volume chưa có; các lần sau bỏ qua.
4. Kiểm tra `curl http://127.0.0.1:8000/ready` trả về model `"tripmate-explainer":true`.

Nếu `LLM_MODELFILE` để trống, `ollama-init` coi `LLM_MODEL` là model public và dùng `ollama pull` như trước. Khi dùng
Ollama cài trực tiếp trên host thay vì Compose, vẫn chạy `ollama create tripmate-explainer -f Modelfile` trong thư mục
chứa file GGUF.

Khi chạy qua profile `ai` của repo BE, đặt `TRIPMATE_MODEL_DIR=../Capstone_AI/models` cùng hai biến model ở trên,
chạy `docker compose --profile ai up -d --build` từ repo BE, rồi kiểm tra `/ready` bên trong container `ai` theo
runbook `docs/operations/uc10-tripmate-ai-measurement-runbook.md` của BE (container này không publish cổng 8000 ra host).
Vẫn phải đo độ trễ trên máy demo (CPU) theo [mục đo](#đo-độ-trễ-trên-máy-demo-bắt-buộc-trước-khi-bật-cho-người-dùng)
trước khi bật cho người dùng: số liệu trên là của GPU T4.

## Giới hạn hiện tại

- **Kiểm tra tiếng Việt còn lỏng (giới hạn đã biết của MVP).** `clean_explanation` chỉ đòi câu có **một chữ có dấu**
  khi request yêu cầu `vi`, mà tên POI tiếng Việt cũng tính, nên `Visit Chợ Hàn for local food.` được coi là tiếng
  Việt và trả về cho người dùng. Bộ kiểm tra dữ liệu huấn luyện
  ([`validate_dataset.py`](training/llm/validate_dataset.py)) cũng vậy: chiều `en` đã mask tên POI trước khi nhận
  diện, chiều `vi` thì chưa.
  - MVP giữ nguyên cách thử lại và lời giải thích dự phòng; hai test
    (`test_a_vietnamese_place_name_alone_passes_the_vietnamese_check` trong `tests/test_explanation_hardening.py` và
    `tests/test_training_data.py`) ghim đúng hành vi hiện tại, nên khi siết lại sẽ thấy ngay phải sửa những đâu.
  - Thực tế model đã fine-tune không gặp lỗi này trên tập đánh giá (100% câu đúng ngôn ngữ), nên rủi ro còn lại là
    model gốc `qwen3:1.7b` hoặc model mới gặp lịch trình lạ.
  - Dữ liệu huấn luyện và đánh giá hiện tại không có câu nào lọt lưới: quét ngày 2026-10-14, cả 1.540 câu `vi` vẫn
    còn chữ có dấu sau khi mask hết tên POI.
  - Sau MVP, siết theo thứ tự: mask tên POI (và tag, danh mục) khỏi câu → đòi tín hiệu tiếng Việt thật ở phần còn
    lại, ví dụ vài từ chức năng (`bạn`, `để`, `ghé`, `tại`, `lúc`, `tham quan`, `nghỉ`, `phù hợp`, `giúp`) hoặc tỷ lệ
    từ tiếng Việt, có thể cộng thêm số từ tiếng Anh nhận ra được (`_ENGLISH_WORD` đã có bên validator), và chỉ thêm
    thư viện nhận diện ngôn ngữ nếu chấp nhận một dependency nữa. Không siết bằng một danh sách từ cứng ngay trong
    MVP: câu ngắn và tên riêng đa ngôn ngữ dễ gây báo sai cả hai chiều.
- **Khung giờ bình minh/hoàng hôn là cố định** (04:30–07:00 và 17:00–19:00 giờ địa phương, tính trên khoảng từ lúc
  đến tới lúc rời đi), vì hợp đồng với BE không có tọa độ. Giờ mặt trời thật do BE tính khi xếp lịch (`SunService`);
  service chỉ giữ cho câu chữ không mâu thuẫn với giờ đã xếp. Mục liền trước/sau một điểm nằm trong khung giờ vẫn
  được nhắc tới thời điểm đó, và tên riêng của POI trong lịch trình ("Quán Bình Minh") không bị tính.
- Model giải thích mới được đo chất lượng trên GPU T4 (Kaggle). Độ trễ đã có mốc CPU trên Kaggle CPU kernel 4 vCPU
  ([CPU benchmark](training/llm/README.md#cpu-benchmark-mốc-4-vcpu)): ở cấu hình đó phần giải thích vượt hạn 9 giây
  với mọi lịch trình đã đo. Tài nguyên Kaggle không đại diện cho máy demo; phải chạy `scripts/benchmark.py` trên
  chính máy đó trước khi kết luận có cần GPU hay không.
- Ánh xạ điểm xếp hạng dùng ngưỡng mặc định, cần hiệu chỉnh theo dữ liệu POI thật.
- Cache embedding nằm trong bộ nhớ, mất khi khởi động lại container (lần gọi đầu sẽ chậm hơn).
- Không dùng output của Gemini làm dữ liệu huấn luyện: điều khoản của Google cấm dùng output để phát triển model cạnh tranh.
