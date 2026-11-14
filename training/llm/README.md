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

**Mốc (baseline) hiện tại: kernel Kaggle phiên bản 5, ngày 2026-10-14, GPU T4, chạy bằng đúng bộ công cụ đã ghim**
(xem [Cố định phiên bản](#cố-định-phiên-bản-bộ-công-cụ)). Huấn luyện lại từ đầu, không dùng lại adapter cũ: 1.026 bản
ghi, 3 epoch, 60 phút; eval loss 0,517 → 0,459 → 0,462 sau từng epoch. GGUF Q4_K_M
`sha256:c8e0328489fec78760e26692394ff473149717b2003c5a0b70f0ac93fa2ded63`.

| Model | Tập | Service nhận | Mọi câu đạt quy tắc | Lỗi |
| --- | --- | ---: | ---: | --- |
| `qwen3:1.7b` | eval vi / en | 78% / 84% | 36% / 42% | nhắc tiền 32, nhiều câu 16, sai ngôn ngữ 9, sai giờ hoặc thời lượng 11, POI lạ 1 |
| `qwen3:1.7b` | unseen vi / en | 90% / 95% | 45% / 20% | nhắc tiền 33, nhiều câu 7, sai ngôn ngữ 3, sai giờ hoặc thời lượng 11 |
| `tripmate-explainer` | eval vi / en | 100% / 100% | **98% / 100%** | 1 câu nhắc thời lượng của điểm trước đó |
| `tripmate-explainer` | unseen vi / en | 100% / 100% | **95% / 100%** | 1 câu bịa thời gian di chuyển (21 phút) |

- Độ trễ trên T4: model gốc p50 1,4 giây, p95 4,1–6,4 giây; model mới p50 1,3–1,7 giây, p95 3,1–4,4 giây. Câu của
  model mới dài hơn (trung bình 134–143 ký tự so với 88–118). Độ trễ trên máy demo (CPU) phải đo riêng.
- Hai câu bị đánh dấu, đã đọc tay:
  - `eval-052-vi` câu 2: "Sau 240 phút tham quan, bạn có 30 phút nghỉ..." — 240 phút là thời lượng **thật** của điểm
    liền trước, nhưng bộ kiểm tra chỉ cho phép số phút của chính mục đó, nên đây là bộ kiểm tra chặt chứ không phải
    model bịa.
  - `unseen-009-vi` câu 3: "Sau 21 phút di chuyển, bạn đến Tan Ky" — khoảng trống thật là 34 phút, nên đây là model
    bịa số. Đây là lỗi bịa số duy nhất mà bộ kiểm tra tự động phát hiện trong 130 lịch trình.
- So với kernel phiên bản 4 (2026-10-12, llama.cpp chưa ghim, dùng lại adapter của v2) đạt 100% ở cả hai tập: v5
  thấp hơn đúng một câu mỗi tập. Khác biệt nhiều khả năng đến từ biến thiên của lần huấn luyện lại/adapter mới;
  chưa có thí nghiệm đối chứng để tách riêng ảnh hưởng của việc ghim phiên bản. Số của v4 không còn dùng làm mốc vì
  không tái tạo được.
- Bộ kiểm tra chỉ bắt lỗi hình thức và lỗi bịa có thể dò tự động. Lỗi ý nghĩa vẫn có thể xảy ra, ví dụ "ngắm bình
  minh" lúc 11:44 vì địa điểm có tag "bình minh": cần người đọc kiểm một mẫu trước khi dùng thật.
- Nhận diện tiếng Việt chỉ cần một chữ có dấu, mà tên POI cũng tính, nên câu tiếng Anh như "Visit Chợ Hàn for local
  food." vẫn qua (giới hạn đã biết, cách siết lại ở mục [Giới hạn hiện tại](../../README.md#giới-hạn-hiện-tại) của
  README gốc).

### Cố định phiên bản bộ công cụ

Trước đây cùng một commit code chạy hai ngày khác nhau có thể lấy llama.cpp HEAD khác, bộ cài Ollama khác, thư viện
Python khác và revision model gốc khác: GGUF và bảng điểm đổi theo mà Git không thấy gì. Nay mọi phiên bản đều cố
định ngay trong [`kaggle/run_kernel.py`](kaggle/run_kernel.py):

| Hằng số | Giá trị hiện tại | Cố định cái gì |
| --- | --- | --- |
| `LLAMA_CPP_RELEASE` / `LLAMA_CPP_COMMIT` | `b11425` / `e117148a41d8e9bedb72e4c6c3f003ab0fe7f857` | Clone llama.cpp theo tag rồi `checkout --detach` đúng commit (`convert_hf_to_gguf.py`, `llama-quantize`) |
| `BASE_HF_REVISION` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Trọng số `Qwen/Qwen3-1.7B` trên Hugging Face, truyền xuống `finetune_qlora.py --base-revision` (cả khi huấn luyện và khi gộp) |
| `OLLAMA_VERSION` | `0.40.3` | Bản nhị phân Ollama mà `install.sh` tải về (`OLLAMA_VERSION=... sh`); cũng dùng trong [`kaggle/bench_cpu.py`](kaggle/bench_cpu.py) |
| `OLLAMA_INSTALLER_URL` / `OLLAMA_INSTALLER_SHA256` | `releases/download/v0.40.3/install.sh` / `25f64b…c882c9f` | Installer từ đúng release Ollama, được kiểm SHA-256 trước khi chạy; training và CPU benchmark dùng cùng giá trị |
| `CMAKE_VERSION` | `4.4.4` | cmake cài dự phòng khi image không có, để build `llama-quantize` |
| `TRAINING_DEPENDENCIES` | transformers, peft, bitsandbytes, accelerate | Thư viện huấn luyện và gộp adapter, bản chính xác (`==`) |
| `GGUF_CONVERSION_DEPENDENCIES` | numpy, sentencepiece, protobuf, mistral-common, transformers | Thư viện chuyển sang GGUF, bản chính xác (`==`) |
| [`requirements.txt`](../../requirements.txt) | — | Thư viện của service, vốn đã ghim `==`; kernel cài đúng file này |
| `docker_image_pinning_type: "original"` ([`kaggle/package.py`](kaggle/package.py)) | — | Image Kaggle của lần tạo kernel, nên torch, CUDA và driver không trôi |

Installer Ollama được tải từ
`https://github.com/ollama/ollama/releases/download/v0.40.3/install.sh` và phải khớp checksum công bố trong
`sha256sum.txt` của release trước khi được thực thi. Thứ còn lại không ghim được là thẻ model `qwen3:1.7b`, vì thẻ
có thể được đẩy lại; kernel ghi digest manifest thực tế đã kéo về để đối chiếu.

`status.json` của mỗi lần chạy có mục `toolchain` ghi thứ **thật sự** được dùng, để sau này đối chiếu một GGUF hay
một bảng điểm với đúng bộ công cụ đã tạo ra nó:

```json
{
  "toolchain": {
    "environment": { "python": "3.11.13", "platform": "...", "torch": "2.6.0+cu124", "cuda": "12.4", "gpu": "Tesla T4, 550.54.15" },
    "baseModel": "Qwen/Qwen3-1.7B",
    "baseModelRevision": "70d244cc...",
    "llamaCppCommit": "e117148a...",
    "cmakeFallbackVersion": "4.4.4",
    "cmakeVersion": "4.4.4",
    "pythonPackages": { "transformers": "4.57.6", "peft": "0.21.2", "...": "..." },
    "ggufSha256": "<checksum GGUF Q4_K_M>",
    "ggufF16Sha256": "<checksum GGUF f16>",
    "ollamaInstallerSha256": "25f64b810b947145095956533e1bdf56eacea2673c55a7e586be4515fc882c9f",
    "ollamaVersion": "0.40.3",
    "baseOllamaDigest": "sha256:..."
  }
}
```

`cmakeFallbackVersion` là bản sẽ được cài nếu image chưa có CMake; `cmakeVersion` chỉ được ghi sau khi chạy
`cmake --version`, nên phản ánh đúng binary đã build `llama-quantize`. `pythonPackages` là phiên bản pip cài được thật,
nên lệch so với hằng số là thấy ngay.

Mốc số liệu: kernel phiên bản 5 (2026-10-14) là lần chạy đầu tiên dùng đúng bộ công cụ đã ghim, nên
[Kết quả](#kết-quả) là mốc để các lần sau so sánh. `status.json` của lần chạy đó khớp từng hằng số ở trên và ghi
thêm môi trường thật: Python 3.13.15, torch 2.11.0+cu128, CUDA 12.8, Tesla T4 driver 580.178.04, cmake 3.31.10 có
sẵn trong image (nên `CMAKE_VERSION` chỉ là bản dự phòng), digest `qwen3:1.7b`
`sha256:8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`. Số của kernel v4 (2026-10-12) dùng
llama.cpp HEAD chưa ghim và không tái tạo được, nên không còn là mốc.

Nâng Ollama phải đổi cùng lúc `OLLAMA_VERSION`, URL release và checksum `install.sh` lấy từ `sha256sum.txt` của release.
Nâng một phiên bản: sửa hằng số (hoặc `requirements.txt`), chạy lại `pytest`, chạy lại kernel, rồi cập nhật
[Kết quả](#kết-quả) — số liệu của bộ công cụ cũ không so trực tiếp được với bộ mới. Lấy giá trị mới:

```bash
# commit của một release llama.cpp
git ls-remote https://github.com/ggml-org/llama.cpp refs/tags/<release>
# revision hiện tại của model gốc trên Hugging Face
curl -s https://huggingface.co/api/models/Qwen/Qwen3-1.7B | grep -o '"sha":"[^"]*"'
```

### Chạy lại

```bash
# 1. Đóng gói (thêm --adapter <out>/adapter --metrics <out>/metrics.json để dùng lại adapter, bỏ qua huấn luyện)
python training/llm/kaggle/package.py --owner <kaggle-username> --out training/llm/work/kaggle
# 2. Đẩy dataset, đợi tới khi `kaggle datasets files` liệt kê bundle/BUNDLE_ID của lần đóng gói này, rồi đẩy kernel
kaggle datasets version -p training/llm/work/kaggle/dataset -m "..."
kaggle kernels push -p training/llm/work/kaggle/kernel --accelerator NvidiaTeslaT4
# 3. Tải kết quả: adapter/, tripmate-explainer-q4_k_m.gguf, Modelfile, eval/report.md, status.json
kaggle kernels output <kaggle-username>/tripmate-explainer-qlora -p <thư mục>

# 4. Đối chiếu toolchain, đúng đủ 11 bước và checksum GGUF đã tải
python training/llm/kaggle/verify_output.py <thư mục>/status.json <thư mục>/tripmate-explainer-q4_k_m.gguf
```

- Kernel dừng ngay ở bước `preflight` hoặc `extract_bundle` nếu Kaggle gắn phiên bản dataset cũ (`BUNDLE_ID` không
  khớp) hoặc thiếu adapter được yêu cầu, thay vì huấn luyện lại cả tiếng.
- Sau khi tải về, chạy [`kaggle/verify_output.py`](kaggle/verify_output.py). Công cụ yêu cầu `toolchain` khớp từng
  hằng số đã ghim (`baseModelRevision`, `llamaCppCommit`, `ollamaVersion`, `ollamaInstallerSha256`,
  `pythonPackages`), đúng đủ 11 bước pipeline và mọi bước đều `"ok": true`; nếu truyền file GGUF, công cụ còn đối
  chiếu `ggufSha256` với chính file đã tải. Lệch chỗ nào thì số liệu của lần chạy đó không so được với mốc ở
  [Kết quả](#kết-quả).
- Trên Windows, Kaggle CLI 2.2.4 ghi cache upload vào `%TEMP%\.kaggle\uploads\<đường-dẫn--p>_<tên-file>.json` nhưng
  không tự tạo thư mục con, nên `datasets version` báo `[Errno 2]` rồi dừng giữa lúc tải lên. Tạo trước thư mục đó
  (`mkdir -p "$TEMP/.kaggle/uploads/training/llm/work/kaggle"`) rồi chạy lại.
- Chạy thử trên máy không có GPU: đặt `TRIPMATE_KERNEL_INPUT`, `TRIPMATE_KERNEL_WORK`, `TRIPMATE_KERNEL_DEVICE=cpu`,
  `TRIPMATE_KERNEL_EVAL_LIMIT` (xem docstring của `run_kernel.py`); cần khoảng 15 GB đĩa cho model và Ollama.

### CPU benchmark (mốc 4 vCPU)

Số liệu ở [Kết quả](#kết-quả) đo trên GPU T4, không nói được gì về máy chỉ có CPU. Kernel
[`kaggle/bench_cpu.py`](kaggle/bench_cpu.py) đo đúng đường chạy của service: cùng prompt, JSON schema, `num_ctx` và
`num_predict` mà `ExplanationService` gửi, cho cả model gốc lẫn model đã fine-tune, với lịch trình 2/4/6/8 mục ×
vi/en, 3 lần mỗi ca, trên Kaggle CPU kernel (4 vCPU, không GPU) và đúng bản Ollama đã ghim.

```bash
# Chỉ dựng kernel benchmark; nó không đổi dataset nên không cần đẩy dataset lại.
python training/llm/kaggle/package.py --owner <kaggle-username> --out training/llm/work/kaggle --bench
kaggle kernels push -p training/llm/work/kaggle/bench-kernel
kaggle kernels output <kaggle-username>/tripmate-explainer-cpu-bench -p <thư mục>
```

Mốc hiện tại: Kaggle CPU benchmark `tripmate-explainer-cpu-bench` phiên bản 4, chạy ngày 2026-10-14 trên GGUF của
training kernel `tripmate-explainer-qlora` phiên bản 5. `status.json` ghi `ok: true`, đúng Ollama 0.40.3 và checksum GGUF
`c8e0328489fec78760e26692394ff473149717b2003c5a0b70f0ac93fa2ded63`. Trung vị `total_s` của các lần gọi **sau**
lần gọi đầu (lần đầu còn nạp model); ngân sách của service là 9 giây:

| Số mục | `qwen3:1.7b` vi / en | `tripmate-explainer` vi / en |
| ---: | ---: | ---: |
| 2 | 12,55 / 11,54 | 17,30 / 14,62 |
| 4 | 21,94 / 26,30 | 37,58 / 33,77 |
| 6 | 36,28 / 32,73 | 59,85 / 54,26 |
| 8 | 50,39 / 64,63 | 90,68 / 77,95 |

- Không ca nào lọt ngân sách 9 giây; ngay 2 mục đã mất 14,62–17,30 giây với model fine-tune, còn lịch trình cả ngày
  (8 mục) mất 77,95–90,68 giây. Đây chỉ là kết quả trên Kaggle; phải benchmark chính máy demo trước khi kết luận
  phần giải thích có luôn fallback hay máy đó có cần GPU không.
- Thời gian gần như chỉ là thời gian sinh chữ: đọc prompt ≤ 0,14 giây ở mọi cỡ, tốc độ sinh 6,8–9,7 token/giây.
  Model đã fine-tune chậm hơn model gốc ở cùng số mục đúng theo tỉ lệ câu nó viết dài hơn (8 mục vi: 609 so với 355
  token), chứ không phải vì model nặng hơn.
- Số của model gốc không tăng đều theo số mục vì nhiều câu của nó bị bộ kiểm tra loại (4 mục: 0/3 lần hợp lệ ở cả
  hai ngôn ngữ), tức nó sinh ít chữ hơn chứ không phải nhanh hơn thật.
- Lần gọi đầu sau khi Ollama khởi động mất 34,730 giây với model gốc (nạp model 5,366 giây) và 38,518 giây với
  model fine-tune (nạp model 6,198 giây), nên
  `MODEL_WARMUP=true` là bắt buộc; nạp lại model hay restart Ollama sau đó thì phải gọi thử một lần trước khi demo.
- Model fine-tune trả output hợp lệ ở cả 24/24 lần gọi; model gốc chỉ đạt 10/24. Kết quả này là mốc của Kaggle 4
  vCPU, không phải số liệu chính xác của CPU máy demo; tài nguyên giữa các phiên Kaggle có thể khác nhau.

Dùng model: `ollama create tripmate-explainer -f Modelfile` trong thư mục chứa `tripmate-explainer-q4_k_m.gguf`, rồi
đặt `LLM_MODEL=tripmate-explainer` cho service.
