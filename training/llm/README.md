# Fine-tune LLM giải thích (giai đoạn sau)

Hiện chỉ có **2 mẫu** trong `examples.jsonl`. Cần ít nhất vài trăm mẫu **viết tay** trước khi chạy QLoRA thật.

## Quy tắc dữ liệu
- **Không** dùng output của Gemini làm dữ liệu huấn luyện (điều khoản Google cấm).
- Giờ trong `input` đã là giờ Việt Nam (`startLocal`), model không phải tự đổi múi giờ khi huấn luyện.
- Không bịa giờ mở cửa/giá vé trong câu mẫu; chỉ dùng thông tin có trong `input`.

## Kế hoạch
1. Viết thêm mẫu vào `examples.jsonl` (mỗi dòng một JSON `{input, output}`).
2. Fine-tune QLoRA trên `qwen3:1.7b` (cần GPU, chạy ngoài Docker của service).
3. Xuất GGUF, `ollama create tripmate-explain -f Modelfile`, rồi đặt `LLM_MODEL=tripmate-explain`.
