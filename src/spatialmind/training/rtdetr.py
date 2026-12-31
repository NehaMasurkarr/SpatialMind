"""Fine-tune RT-DETR (Real-Time Detection Transformer) on SUN RGB-D furniture.

The eight classes also exist in COCO, so the pretrained model can be scored on exactly the
same test images and labels before and after fine-tuning.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from spatialmind.data.loaders import is_nyu_overlap
from spatialmind.data.schema import SceneSample
from spatialmind.device import move_to_device

RTDETR_MODEL = "PekingU/rtdetr_r18vd_coco_o365"

CLASSES = ("bed", "chair", "sofa", "table", "television", "toilet", "sink", "refrigerator")

_SYNONYMS = {
    "sofachair": "chair",
    "armchair": "chair",
    "couch": "sofa",
    "diningtable": "table",
    "coffeetable": "table",
    "endtable": "table",
    "sidetable": "table",
    "tv": "television",
    "tvmonitor": "television",
    "monitor": "television",
    "computermonitor": "television",
    "fridge": "refrigerator",
}


def class_index(label: str) -> int | None:
    """Map a SUN RGB-D or COCO label to one of the training classes."""
    # SUN RGB-D often drops spaces ("coffeetable"), so compare names without them.
    cleaned = "".join(label.lower().replace("_", " ").split())
    cleaned = _SYNONYMS.get(cleaned, cleaned)
    return CLASSES.index(cleaned) if cleaned in CLASSES else None


@dataclass(frozen=True)
class Example:
    image_path: Path
    boxes: tuple[tuple[float, float, float, float], ...]
    classes: tuple[int, ...]


@dataclass
class TrainConfig:
    output: Path
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 1e-4
    backbone_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 300
    max_gradient_norm: float = 0.1
    workers: int = 2
    seed: int = 0
    history: list[dict[str, float]] = field(default_factory=list)


def build_examples(samples: Iterable[SceneSample], include_nyu: bool = False) -> list[Example]:
    """Keep images with at least one training class. NYU images are excluded by default."""
    examples: list[Example] = []
    for sample in samples:
        if is_nyu_overlap(sample) and not include_nyu:
            continue
        kept = [
            ((box.xmin, box.ymin, box.xmax, box.ymax), index)
            for box in sample.boxes_2d
            if (index := class_index(box.label)) is not None
        ]
        if kept:
            boxes, classes = zip(*kept, strict=True)
            examples.append(Example(sample.rgb_path, boxes, classes))
    return examples


def split_validation(
    samples: Sequence[SceneSample], share: float = 0.1
) -> tuple[list[SceneSample], list[SceneSample]]:
    """Hold out part of the official training split, keeping capture sequences together."""
    train: list[SceneSample] = []
    held_out: list[SceneSample] = []
    for sample in samples:
        key = sample.scene_name or sample.sample_id
        value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") / 2**32
        (held_out if value < share else train).append(sample)
    return train, held_out


class Collator:
    """Load images, optionally mirror them, and encode boxes for RT-DETR."""

    def __init__(self, processor: Any, augment: bool) -> None:
        self.processor = processor
        self.augment = augment

    def __call__(self, batch: Sequence[Example]) -> dict[str, Any]:
        import torch

        images, annotations = [], []
        for index, example in enumerate(batch):
            with Image.open(example.image_path) as source:
                image = source.convert("RGB")
            boxes = np.array(example.boxes, dtype=np.float32)
            if self.augment and float(torch.rand(())) < 0.5:
                image = ImageOps.mirror(image)
                boxes[:, [0, 2]] = image.width - boxes[:, [2, 0]]
            images.append(image)
            annotations.append(
                {
                    "image_id": index,
                    "annotations": [
                        {
                            "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                            "area": float((x1 - x0) * (y1 - y0)),
                            "category_id": category,
                            "iscrowd": 0,
                        }
                        for (x0, y0, x1, y1), category in zip(
                            boxes.tolist(), example.classes, strict=True
                        )
                    ],
                }
            )
        encoded = self.processor(images=images, annotations=annotations, return_tensors="pt")
        return {"pixel_values": encoded["pixel_values"], "labels": encoded["labels"]}


def evaluate(
    model: Any, processor: Any, examples: Sequence[Example], device: str, batch_size: int = 8
) -> dict[str, float]:
    """Mean Average Precision (mAP) over the training classes.

    Works for the pretrained COCO model too: its labels are mapped by name.
    """
    import torch
    from torchmetrics.detection import MeanAveragePrecision

    lookup = {int(key): class_index(str(name)) for key, name in model.config.id2label.items()}
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        images = []
        for example in batch:
            with Image.open(example.image_path) as source:
                images.append(source.convert("RGB"))
        inputs = move_to_device(processor(images=images, return_tensors="pt"), device)
        with torch.inference_mode():
            outputs = model(**inputs)
        results = processor.post_process_object_detection(
            outputs, threshold=0.0, target_sizes=[(image.height, image.width) for image in images]
        )
        predictions, targets = [], []
        for result, example in zip(results, batch, strict=True):
            mapped = [lookup[int(value)] for value in result["labels"].tolist()]
            keep = torch.tensor([value is not None for value in mapped], dtype=torch.bool)
            predictions.append(
                {
                    "boxes": result["boxes"].cpu()[keep],
                    "scores": result["scores"].cpu()[keep],
                    "labels": torch.tensor([v for v in mapped if v is not None], dtype=torch.long),
                }
            )
            targets.append(
                {
                    "boxes": torch.tensor(example.boxes, dtype=torch.float32),
                    "labels": torch.tensor(example.classes, dtype=torch.long),
                }
            )
        metric.update(predictions, targets)
    computed = metric.compute()
    report = {
        "map": float(computed["map"]),
        "map_50": float(computed["map_50"]),
        "map_75": float(computed["map_75"]),
    }
    for index, value in zip(
        computed["classes"].reshape(-1).tolist(),
        computed["map_per_class"].reshape(-1).tolist(),
        strict=True,
    ):
        report[f"map_{CLASSES[int(index)]}"] = float(value)
    return report


def _learning_rate_scale(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def train(
    model: Any,
    processor: Any,
    training: Sequence[Example],
    validation: Sequence[Example],
    device: str,
    config: TrainConfig,
) -> Path:
    """Train and return the folder holding the checkpoint with the best validation mAP."""
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(config.seed)
    model.to(device)
    backbone = [
        parameter
        for name, parameter in model.named_parameters()
        if "backbone" in name and parameter.requires_grad
    ]
    other = [
        parameter
        for name, parameter in model.named_parameters()
        if "backbone" not in name and parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": config.backbone_learning_rate},
            {"params": other, "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    loader = DataLoader(
        list(training),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        collate_fn=Collator(processor, augment=True),
    )
    total = max(1, len(loader) * config.epochs)
    warmup = max(1, min(config.warmup_steps, total // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _learning_rate_scale(step, warmup, total)
    )

    best, checkpoint = -1.0, config.output / "best"
    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            labels = [move_to_device(target, device) for target in batch["labels"]]
            loss = model(pixel_values=batch["pixel_values"].to(device), labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"training diverged at epoch {epoch}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_gradient_norm)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {running / step:.3f}")
        score = evaluate(model, processor, validation, device, config.batch_size)["map"]
        config.history.append({"epoch": epoch, "loss": running / len(loader), "val_map": score})
        print(f"epoch {epoch}: loss {running / len(loader):.3f}, validation mAP {score:.3f}")
        if score > best:
            best = score
            model.save_pretrained(checkpoint)
            processor.save_pretrained(checkpoint)
    return checkpoint
