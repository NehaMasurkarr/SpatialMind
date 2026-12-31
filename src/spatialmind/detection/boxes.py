from __future__ import annotations

from collections.abc import Sequence

from spatialmind.types import Detection

Box = tuple[float, float, float, float]


def box_iou(first: Box, second: Box) -> float:
    """Intersection over Union (IoU) of two boxes."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area_first + area_second - intersection)


def suppress_duplicates(
    detections: Sequence[Detection], same_label: float = 0.5, any_label: float = 0.85
) -> list[Detection]:
    """Keep the best-scoring box when boxes overlap.

    Different labels need a much higher overlap, so a pillow on a bed is kept.
    """
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        if all(
            box_iou(candidate.box, other.box)
            <= (same_label if candidate.label == other.label else any_label)
            for other in kept
        ):
            kept.append(candidate)
    return kept


def clip_box(box: Sequence[float], width: int, height: int) -> Box | None:
    """Clip a box to the image, returning None when less than two pixels remain."""
    xmin, xmax = (min(max(float(value), 0.0), float(width)) for value in (box[0], box[2]))
    ymin, ymax = (min(max(float(value), 0.0), float(height)) for value in (box[1], box[3]))
    if xmax - xmin < 2 or ymax - ymin < 2:
        return None
    return xmin, ymin, xmax, ymax
