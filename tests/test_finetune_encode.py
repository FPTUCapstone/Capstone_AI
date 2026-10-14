"""Phần chuẩn bị dữ liệu của finetune_qlora.py (không cần GPU hay transformers)."""

from __future__ import annotations

from training.llm.finetune_qlora import IGNORE_INDEX, encode


class StubTokenizer:
    """Template giả: đủ để kiểm tra prompt là tiền tố của hội thoại đầy đủ và phần trả lời được giữ lại."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        assert enable_thinking is False
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(character) for character in text]}


MESSAGES = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "assistant", "content": '{"items": []}'},
]


def test_encode_masks_the_prompt_and_learns_the_answer():
    encoded = encode(MESSAGES, StubTokenizer(), max_length=500)

    prompt = "<system>S</system><user>U</user><assistant>"
    answer = '{"items": []}</assistant>'
    assert encoded["input_ids"] == [ord(c) for c in prompt + answer]
    assert encoded["labels"] == [IGNORE_INDEX] * len(prompt) + [ord(c) for c in answer]
    assert encoded["attention_mask"] == [1] * len(prompt + answer)


def test_encode_skips_examples_longer_than_the_limit():
    assert encode(MESSAGES, StubTokenizer(), max_length=10) is None
