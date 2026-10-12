# Dữ liệu và fine-tune cho model giải thích lịch trình

Service đang chạy được với model gốc (`qwen3:1.7b`). Thư mục này chuẩn bị dữ liệu để **đo** model gốc và, nếu
chất lượng chưa đạt, **fine-tune** bằng QLoRA.

## Nguồn gốc dữ liệu

- Đầu vào (lịch trình) do [`generate_inputs.py`](generate_inputs.py) tạo từ [`poi_catalog.json`](poi_catalog.json):
  12 POI thật từ seed của Capstone_BE (`database/seeds/20260914_seed_danang_planning_pois.sql`, tên tiếng Anh) cùng
  POI mô phỏng ở **Đà Nẵng, Huế và Hội An** (tên, danh mục, tag tiếng Việt hoặc tiếng Anh). Giá và thời lượng trong
  danh mục chỉ là giá trị mẫu.
- Phần lớn đầu vào lấy từ [`poi_catalog_osm.json`](poi_catalog_osm.json): POI có tên trên **OpenStreetMap** ở cả ba
  thành phố, gồm quán ăn, cà phê, chùa, chợ, làng nghề, tiệm may… (© OpenStreetMap contributors, ODbL 1.0), do
  [`osm_to_catalog.py`](osm_to_catalog.py) chuyển đổi. Khoảng 10% POI được để riêng (`holdout`) và chỉ xuất hiện trong
  `datasets/eval_unseen.jsonl`, để đo model với địa điểm chưa từng gặp.
- Phạm vi hiện tại (quyết định của nhóm, 2026-10-12): **chỉ Đà Nẵng và Hội An**. Lịch trình ở Huế đã viết được lọc
  khỏi `datasets/`; tạo thêm dữ liệu với `generate_inputs.py --cities "Đà Nẵng" "Hội An"`.
- Lời giải thích mẫu do **Claude (Anthropic)** viết, theo quyết định của nhóm ngày 2026-10-12, và được thành viên
  nhóm đọc kiểm. Ghi rõ điều này trong báo cáo khi dùng model đã fine-tune.
- **Không dùng output của Gemini** (điều khoản của Google cấm dùng output để phát triển model cạnh tranh).

## Định dạng

Mỗi dòng JSONL là một lịch trình với lời giải thích cho từng mục:

```json
{"id": "eval-001-vi", "request": { ...JSON giống hệt BE gửi tới /v1/explain-itinerary... }, "explanations": ["câu cho mục 1", "câu cho mục 2"]}
```

Ngôn ngữ đầu ra lấy từ `request.language` (`vi` mặc định, hoặc `en`). Cùng một lịch trình có thể có hai bản ghi,
`-vi` và `-en`.

| Tệp | Dùng để | Ghi chú |
| --- | --- | --- |
| `datasets/eval.jsonl` | Đo model gốc và model đã fine-tune | 90 bản ghi (45 lịch trình × vi/en). **Không bao giờ** đưa vào huấn luyện |
| `datasets/eval_unseen.jsonl` | Đo với POI chưa từng có trong dữ liệu huấn luyện | 40 bản ghi (20 lịch trình × vi/en), chỉ POI `holdout` |
| `datasets/train.jsonl` | Fine-tune | 1.026 bản ghi (513 lịch trình × vi/en: 213 viết tay theo danh mục, 300 từ OSM) |

## Quy tắc viết lời giải thích

Áp dụng cho cả tiếng Việt và tiếng Anh; `validate_dataset.py` tự kiểm các quy tắc có đánh dấu (tự động).

1. Mỗi mục **đúng một câu**, kết thúc bằng dấu chấm, **tối đa 300 ký tự** (nên 80–220). (tự động)
2. Chỉ dùng thông tin có trong đầu vào: tên, danh mục, đặc điểm (tag), sở thích, giờ đến và rời, số phút lưu lại,
   số phút di chuyển tới điểm sau, loại mục, và điểm do người dùng chọn hay được gợi ý.
3. Không bịa: lịch sử, năm, giờ mở cửa, món ăn hay hoạt động không có trong tag, đánh giá, khoảng cách, thời tiết.
4. Không nêu tiền, giá vé, chi phí, "miễn phí". (tự động)
5. Không tự quyết thay hệ thống: không nói nên bỏ, đổi giờ, khả thi, "bắt buộc phải". (tự động một phần)
6. Giữ nguyên tên riêng như đầu vào, không dịch tên POI. Danh mục và tag thì diễn đạt bằng ngôn ngữ của câu
   (Museum thành "bảo tàng", "ẩm thực" thành "food").
7. Giờ viết dạng `HH:MM` 24 giờ đúng như đầu vào; thời lượng nêu bằng số phút đúng như đầu vào, hoặc không nêu. (tự động)
8. Chỉ nói "phù hợp sở thích" khi sở thích thật sự khớp danh mục hoặc tag của chính mục đó.
9. Điểm người dùng chọn (`batBuoc`): có thể nói "điểm bạn đã chọn"; không nói "bắt buộc phải".
10. Nghỉ tự do (không có tên điểm): nói về khoảng nghỉ, không gắn địa điểm. Nghỉ tại một điểm: nêu tên điểm nghỉ
    và mục đích nghỉ.
11. Xưng "bạn" (tiếng Việt) hoặc "you" (tiếng Anh); giọng thân thiện, tự nhiên; không lặp một mẫu câu cho mọi mục.
12. Không emoji, không xuống dòng, không ngoặc kép bao quanh câu. (tự động)
13. Chỉ nhắc POI có trong lịch trình. (tự động)

## Lệnh

Chạy từ thư mục gốc của repo (cần Python 3.12, hoặc chạy trong container `python:3.12-slim`):

```bash
# 1. Tạo đầu vào (cố định theo seed)
python training/llm/generate_inputs.py --count 60 --seed 2026 --prefix eval --output training/llm/work/eval_inputs.jsonl

# 2. Kiểm tra dữ liệu đã viết
python training/llm/validate_dataset.py training/llm/datasets/eval.jsonl

# 3. Chuyển sang định dạng chat để fine-tune (tự kiểm lại từng bản ghi)
python training/llm/build_dataset.py --input training/llm/datasets/train.jsonl --output training/llm/data/train.jsonl
```

`work/` và `data/` là thư mục trung gian, không đưa lên Git.

## Fine-tune

Đo model gốc cho thấy chưa đạt (chỉ khoảng 1/3 lịch trình qua mọi quy tắc, lỗi nhiều nhất là nhắc tiền và viết
nhiều câu), nên model được fine-tune trên Kaggle (GPU T4) bằng Kaggle API.

| Tệp | Vai trò |
| --- | --- |
| [`finetune_qlora.py`](finetune_qlora.py) | QLoRA 4-bit (r=16, 3 epoch, lr 2e-4, batch 2×8), chỉ học phần trả lời; `--merge-only` gộp adapter vào model gốc |
| [`evaluate_model.py`](evaluate_model.py) | Chấm một model Ollama qua đúng `ExplanationService` của service, rồi kiểm từng câu bằng `validate_dataset.py` |
| [`kaggle/package.py`](kaggle/package.py) | Đóng code và dữ liệu thành dataset riêng tư, kernel GPU riêng tư; `--adapter` để dùng lại adapter đã huấn luyện |
| [`kaggle/run_kernel.py`](kaggle/run_kernel.py) | Kernel: preflight → huấn luyện (hoặc dùng lại adapter) → gộp → GGUF f16 → `llama-quantize` Q4_K_M → `ollama create` → chấm model gốc và model mới |

### Kết quả

Kernel Kaggle phiên bản 4, ngày 2026-10-12, GPU T4. Huấn luyện 1.026 bản ghi, 3 epoch, 54 phút; eval loss 0,515 →
0,458 → 0,460 sau từng epoch. Chấm bằng bộ kiểm tra hiện tại ("Mr. Son" không còn bị tính là hai câu):

| Model | Tập | Service nhận | Mọi câu đạt quy tắc | Lỗi |
| --- | --- | ---: | ---: | --- |
| `qwen3:1.7b` | eval vi / en | 80% / 87% | 40% / 36% | nhắc tiền 43, nhiều câu 23, sai ngôn ngữ 7, sai giờ hoặc thời lượng 9, POI lạ 3 |
| `qwen3:1.7b` | unseen vi / en | 90% / 95% | 50% / 20% | nhắc tiền 31, nhiều câu 10, sai ngôn ngữ 4, sai giờ hoặc thời lượng 3 |
| `tripmate-explainer` | eval vi / en | 100% / 100% | **100% / 100%** | không |
| `tripmate-explainer` | unseen vi / en | 100% / 100% | **100% / 100%** | không |

- Độ trễ trên T4: model gốc p50 1,3 giây, p95 3,9–4,9 giây; model mới p50 1,4–1,6 giây, p95 3,3–4,1 giây. Câu của
  model mới dài hơn (trung bình 135–142 ký tự so với 97–116). Độ trễ trên máy demo (CPU) phải đo riêng.
- Bộ kiểm tra chỉ bắt lỗi hình thức và lỗi bịa có thể dò tự động. Lỗi ý nghĩa vẫn có thể xảy ra, ví dụ "ngắm bình
  minh" lúc 11:44 vì địa điểm có tag "bình minh": cần người đọc kiểm một mẫu trước khi dùng thật.

### Chạy lại

```bash
# 1. Đóng gói (thêm --adapter <out>/adapter --metrics <out>/metrics.json để dùng lại adapter, bỏ qua huấn luyện)
python training/llm/kaggle/package.py --owner <kaggle-username> --out training/llm/work/kaggle
# 2. Đẩy dataset, đợi tới khi `kaggle datasets files` liệt kê bundle/BUNDLE_ID của lần đóng gói này, rồi đẩy kernel
kaggle datasets version -p training/llm/work/kaggle/dataset -m "..."
kaggle kernels push -p training/llm/work/kaggle/kernel --accelerator NvidiaTeslaT4
# 3. Tải kết quả: adapter/, tripmate-explainer-q4_k_m.gguf, Modelfile, eval/report.md, status.json
kaggle kernels output <kaggle-username>/tripmate-explainer-qlora -p <thư mục>
```

- Kernel dừng ngay ở bước `preflight` hoặc `extract_bundle` nếu Kaggle gắn phiên bản dataset cũ (`BUNDLE_ID` không
  khớp) hoặc thiếu adapter được yêu cầu, thay vì huấn luyện lại cả tiếng.
- Chạy thử trên máy không có GPU: đặt `TRIPMATE_KERNEL_INPUT`, `TRIPMATE_KERNEL_WORK`, `TRIPMATE_KERNEL_DEVICE=cpu`,
  `TRIPMATE_KERNEL_EVAL_LIMIT` (xem docstring của `run_kernel.py`); cần khoảng 15 GB đĩa cho model và Ollama.

Dùng model: `ollama create tripmate-explainer -f Modelfile` trong thư mục chứa `tripmate-explainer-q4_k_m.gguf`, rồi
đặt `LLM_MODEL=tripmate-explainer` cho service.
