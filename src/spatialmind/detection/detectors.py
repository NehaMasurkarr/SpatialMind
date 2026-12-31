from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from PIL import Image

from spatialmind.detection.boxes import clip_box, suppress_duplicates
from spatialmind.device import move_to_device, select_device
from spatialmind.types import Detection

GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-tiny"

DEFAULT_LABELS = (
    "chair",
    "sofa",
    "table",
    "desk",
    "bed",
    "lamp",
    "cabinet",
    "bookshelf",
    "monitor",
    "television",
    "plant",
    "door",
    "window",
    "sink",
    "toilet",
    "refrigerator",
)


class ObjectDetector(Protocol):
    def detect(self, image: Image.Image, labels: Sequence[str]) -> list[Detection]:
        """Find objects. ``labels`` is the vocabulary to search for."""
        ...


def match_label(phrase: str, labels: Sequence[str]) -> str | None:
    """Map a phrase returned by Grounding DINO back to one requested label."""
    cleaned = " ".join(phrase.lower().replace(".", " ").split())
    if not cleaned:
        return None
    if cleaned in labels:
        return cleaned
    padded = f" {cleaned} "
    contained = [label for label in labels if f" {label} " in padded]
    if contained:
        return min(contained, key=lambda label: padded.index(f" {label} "))
    partial = [label for label in labels if f" {cleaned} " in f" {label} "]
    return partial[0] if partial else None


def parse_labels(text: str) -> list[str]:
    """Split a comma-separated vocabulary into unique lowercase labels."""
    cleaned = (" ".join(part.lower().split()).strip(". ") for part in text.split(","))
    return list(dict.fromkeys(part for part in cleaned if part))


class GroundingDinoDetector:
    """Open-vocabulary detection: finds whatever labels are given as text."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    @classmethod
    def from_pretrained(
        cls, model_id: str = GROUNDING_DINO_MODEL, device: str | None = None
    ) -> GroundingDinoDetector:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        return cls(
            AutoModelForZeroShotObjectDetection.from_pretrained(model_id),
            AutoProcessor.from_pretrained(model_id),
            select_device(device),
        )

    def detect(self, image: Image.Image, labels: Sequence[str]) -> list[Detection]:
        import torch

        if not labels:
            return []
        prompt = " ".join(f"{label.lower()}." for label in labels)
        inputs = move_to_device(
            self.processor(images=image, text=prompt, return_tensors="pt"), self.device
        )
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(image.height, image.width)],
        )[0]

        detections: list[Detection] = []
        for phrase, score, box in zip(
            result["text_labels"], result["scores"].tolist(), result["boxes"].tolist(), strict=True
        ):
            label = match_label(phrase, labels)
            clipped = clip_box(box, image.width, image.height)
            if label and clipped:
                detections.append(Detection(label=label, score=float(score), box=clipped))
        return suppress_duplicates(detections)


class RTDetrDetector:
    """Closed-vocabulary detection with a fine-tuned RT-DETR checkpoint.

    Only finds the classes it was trained on; other requested labels are ignored.
    """

    def __init__(self, model: Any, processor: Any, device: str, threshold: float = 0.5) -> None:
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.threshold = threshold

    @classmethod
    def from_pretrained(cls, model_id: str, device: str | None = None) -> RTDetrDetector:
        from transformers import AutoImageProcessor, RTDetrForObjectDetection

        return cls(
            RTDetrForObjectDetection.from_pretrained(model_id),
            AutoImageProcessor.from_pretrained(model_id),
            select_device(device),
        )

    def detect(self, image: Image.Image, labels: Sequence[str]) -> list[Detection]:
        import torch

        inputs = move_to_device(self.processor(images=image, return_tensors="pt"), self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(image.height, image.width)]
        )[0]
        detections: list[Detection] = []
        for class_id, score, box in zip(
            result["labels"].tolist(),
            result["scores"].tolist(),
            result["boxes"].tolist(),
            strict=True,
        ):
            label = str(self.model.config.id2label[class_id]).lower()
            clipped = clip_box(box, image.width, image.height)
            if clipped and (not labels or label in labels):
                detections.append(Detection(label=label, score=float(score), box=clipped))
        return suppress_duplicates(detections)
