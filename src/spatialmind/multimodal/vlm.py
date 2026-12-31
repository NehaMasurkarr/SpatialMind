from __future__ import annotations

from typing import Any, Protocol

from PIL import Image

from spatialmind.device import move_to_device, select_device

VLM_MODEL = "Qwen/Qwen3-VL-2B-Instruct"


class VisionLanguageModel(Protocol):
    def generate(self, prompt: str, image: Image.Image | None = None) -> str: ...


class QwenVL:
    """Qwen-VL, used to understand questions and describe what the photo looks like."""

    def __init__(self, model: Any, processor: Any, device: str, max_new_tokens: int = 128) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_pretrained(cls, model_id: str = VLM_MODEL, device: str | None = None) -> QwenVL:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        chosen = select_device(device)
        dtype = torch.float32 if chosen == "cpu" else torch.float16
        return cls(
            AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype),
            AutoProcessor.from_pretrained(model_id),
            chosen,
        )

    def generate(self, prompt: str, image: Image.Image | None = None) -> str:
        import torch

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image is not None:
            small = image.copy()
            small.thumbnail((768, 768))
            content.insert(0, {"type": "image", "image": small})
        encoded = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = move_to_device(encoded, self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        reply = output[:, inputs["input_ids"].shape[1] :]
        return str(self.processor.batch_decode(reply, skip_special_tokens=True)[0]).strip()
