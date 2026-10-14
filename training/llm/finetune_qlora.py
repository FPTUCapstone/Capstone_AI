"""Fine-tune Qwen3 bằng QLoRA cho lời giải thích lịch trình (chạy trên GPU, ví dụ Kaggle T4).

Đầu vào: JSONL dạng chat do build_dataset.py tạo, mỗi dòng {"messages": [system, user, assistant]}. Hội thoại được
dựng bằng chat template của chính model với enable_thinking=False (chế độ không suy nghĩ, giống lúc service gọi
Ollama với think=false). Phần prompt được che (nhãn -100): model chỉ học phần trả lời JSON.

Dùng transformers + peft + bitsandbytes trực tiếp (không qua TRL hay Unsloth) để ít phụ thuộc vào API hay đổi.

Cách dùng:
    python training/llm/finetune_qlora.py --train data/train.jsonl --eval data/eval.jsonl \
        --base-revision <commit-sha> \
        --base-model Qwen/Qwen3-1.7B --output-dir out --merged-dir merged
    # Chỉ gộp adapter đã có vào model gốc (không huấn luyện lại):
    python training/llm/finetune_qlora.py --merge-only --adapter-dir out/adapter --merged-dir merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(messages: list[dict[str, str]], tokenizer: Any, max_length: int) -> dict[str, list[int]] | None:
    """Mã hóa một hội thoại; trả về None nếu dài hơn max_length (bỏ hẳn thay vì cắt mất phần trả lời)."""
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("The chat template does not render the prompt as a prefix of the full conversation.")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


def _load(path: Path, tokenizer: Any, max_length: int) -> tuple[list[dict[str, list[int]]], int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded = [encode(row["messages"], tokenizer, max_length) for row in rows]
    kept = [row for row in encoded if row is not None]
    return kept, len(rows) - len(kept)


def merge_adapter(
    base_model: str, adapter_dir: Path, merged_dir: Path, device: str = "cuda", revision: str | None = None
) -> None:
    """Gộp adapter LoRA vào model gốc fp16 và lưu dạng safetensors (đầu vào cho convert_hf_to_gguf.py)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda":
        base = AutoModelForCausalLM.from_pretrained(
            base_model, revision=revision, torch_dtype=torch.float16, device_map={"": 0}
        )
    else:
        # CPU (chạy thử trên máy): không dùng device_map, vì accelerate ước lượng thiếu RAM rồi đòi offload ra đĩa.
        base = AutoModelForCausalLM.from_pretrained(
            base_model, revision=revision, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(merged_dir)
    print(f"merged model saved to {merged_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--base-revision",
        help="Commit trên Hugging Face của model gốc. Cố định để lần chạy sau tải đúng trọng số đã dùng.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--merged-dir", type=Path, help="Also save the base model with the adapter merged (fp16).")
    parser.add_argument("--merge-only", action="store_true", help="Skip training; merge --adapter-dir into the base.")
    parser.add_argument("--adapter-dir", type=Path, help="Adapter to merge with --merge-only.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: local dry run.")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.merge_only:
        if not (args.adapter_dir and args.merged_dir):
            parser.error("--merge-only needs --adapter-dir and --merged-dir")
        merge_adapter(args.base_model, args.adapter_dir, args.merged_dir, args.device, args.base_revision)
        return
    if not (args.train and args.output_dir):
        parser.error("--train and --output-dir are required for training")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows, dropped = _load(args.train, tokenizer, args.max_length)
    eval_rows, eval_dropped = _load(args.eval, tokenizer, args.max_length) if args.eval else ([], 0)
    print(f"train examples: {len(train_rows)} (dropped {dropped} longer than {args.max_length} tokens)", flush=True)
    print(f"eval examples: {len(eval_rows)} (dropped {eval_dropped})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.base_revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        eval_strategy="epoch" if eval_rows else "no",
        save_strategy="no",
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_rows,
        eval_dataset=eval_rows or None,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX),
    )
    result = trainer.train()
    metrics = {"train": result.metrics, "log_history": trainer.state.log_history}
    if eval_rows:
        metrics["eval"] = trainer.evaluate()

    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(f"adapter saved to {adapter_dir}", flush=True)

    if args.merged_dir:
        del trainer, model
        torch.cuda.empty_cache()
        merge_adapter(args.base_model, adapter_dir, args.merged_dir, revision=args.base_revision)


if __name__ == "__main__":
    main()
