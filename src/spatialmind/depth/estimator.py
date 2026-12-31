from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from PIL import Image

from spatialmind.device import move_to_device, select_device

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# The model reads real rooms as too deep. This factor was fitted by scripts/evaluate.py on
# 300 SUN RGB-D training images; the README lists its effect on 300 separate test images.
INDOOR_DEPTH_SCALE = 0.835


class DepthEstimator(Protocol):
    def predict(self, image: Image.Image) -> np.ndarray:
        """Return an H x W float32 depth map in meters."""
        ...


class DepthAnythingEstimator:
    """Metric indoor depth from Depth Anything V2, multiplied by ``scale``."""

    def __init__(self, model: Any, processor: Any, device: str, scale: float = 1.0) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.scale = scale

    @classmethod
    def from_pretrained(
        cls, model_id: str = DEPTH_MODEL, device: str | None = None, scale: float = 1.0
    ) -> DepthAnythingEstimator:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        return cls(
            AutoModelForDepthEstimation.from_pretrained(model_id),
            AutoImageProcessor.from_pretrained(model_id),
            select_device(device),
            scale,
        )

    def predict(self, image: Image.Image) -> np.ndarray:
        import torch

        inputs = move_to_device(self.processor(images=image, return_tensors="pt"), self.device)
        with torch.inference_mode():
            predicted = self.model(**inputs).predicted_depth
        resized = torch.nn.functional.interpolate(
            predicted[:, None].float().cpu(),
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return np.asarray(resized.clamp(min=0).numpy() * self.scale, dtype=np.float32)
