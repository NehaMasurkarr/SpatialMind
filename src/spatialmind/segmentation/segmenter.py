from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from PIL import Image

from spatialmind.device import move_to_device, select_device

SAM2_MODEL = "facebook/sam2.1-hiera-tiny"


class Segmenter(Protocol):
    def segment(
        self, image: Image.Image, boxes: Sequence[tuple[float, float, float, float]]
    ) -> list[np.ndarray]:
        """Return one H x W boolean mask per box, in the same order."""
        ...


class Sam2Segmenter:
    """Box-prompted instance masks from Segment Anything Model 2 (SAM 2)."""

    def __init__(self, model: Any, processor: Any, device: str) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device

    @classmethod
    def from_pretrained(
        cls, model_id: str = SAM2_MODEL, device: str | None = None
    ) -> Sam2Segmenter:
        from transformers import Sam2Model, Sam2Processor

        return cls(
            Sam2Model.from_pretrained(model_id),
            Sam2Processor.from_pretrained(model_id),
            select_device(device),
        )

    def segment(
        self, image: Image.Image, boxes: Sequence[tuple[float, float, float, float]]
    ) -> list[np.ndarray]:
        import torch

        if not boxes:
            return []
        encoded = self.processor(
            images=image, input_boxes=[[list(box) for box in boxes]], return_tensors="pt"
        )
        original_sizes = encoded["original_sizes"]
        inputs = move_to_device(encoded, self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), original_sizes)[0]
        return [np.asarray(mask[0].numpy(), dtype=bool) for mask in masks]
