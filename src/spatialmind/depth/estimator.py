from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from PIL import Image

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.device import move_to_device, select_device

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Focal length divided by image width for Hypersim's 60 degree horizontal field of view,
# the dataset this model learned metric depth from.
TRAINING_FOCAL_RATIO = 0.866


def focal_correction(camera: CameraIntrinsics) -> float:
    """Factor that adapts predicted depth to a camera with a different focal length.

    A wider lens makes objects look smaller, so a model trained on one lens reads them as
    farther away. Depth scales in proportion to the focal length.
    """
    return camera.fx / camera.width / TRAINING_FOCAL_RATIO


class DepthEstimator(Protocol):
    def predict(self, image: Image.Image) -> np.ndarray:
        """Return an H x W float32 depth map in meters."""
        ...


class DepthAnythingEstimator:
    """Metric indoor depth from Depth Anything V2."""

    def __init__(self, model: Any, processor: Any, device: str) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device

    @classmethod
    def from_pretrained(
        cls, model_id: str = DEPTH_MODEL, device: str | None = None
    ) -> DepthAnythingEstimator:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        return cls(
            AutoModelForDepthEstimation.from_pretrained(model_id),
            AutoImageProcessor.from_pretrained(model_id),
            select_device(device),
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
        return np.asarray(resized.clamp(min=0).numpy(), dtype=np.float32)
