"""End-to-end conversion of one indoor photo into a metric 3D scene."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.depth.estimator import (
    INDOOR_DEPTH_SCALE,
    DepthAnythingEstimator,
    DepthEstimator,
)
from spatialmind.detection.detectors import (
    DEFAULT_LABELS,
    GroundingDinoDetector,
    ObjectDetector,
    RTDetrDetector,
)
from spatialmind.reconstruction.camera import (
    DEFAULT_FOCAL_35MM,
    intrinsics_from_focal_35mm,
    read_focal_35mm,
    scale_intrinsics,
    undistort,
)
from spatialmind.reconstruction.pointcloud import bounding_box, object_points
from spatialmind.segmentation.segmenter import Sam2Segmenter, Segmenter
from spatialmind.types import Detection, Scene, SceneObject


def build_objects(
    detections: Sequence[Detection],
    masks: Sequence[np.ndarray],
    depth: np.ndarray,
    camera: CameraIntrinsics,
) -> list[SceneObject]:
    """Place detected objects in 3D, skipping any without enough valid depth."""
    counts: Counter[str] = Counter()
    objects: list[SceneObject] = []
    for detection, mask in zip(detections, masks, strict=True):
        points = object_points(depth, camera, mask)
        if points is None:
            continue
        counts[detection.label] += 1
        box_min, box_max = bounding_box(points)
        objects.append(
            SceneObject(
                object_id=f"{detection.label} {counts[detection.label]}",
                label=detection.label,
                score=detection.score,
                box_2d=detection.box,
                mask=mask,
                points=points,
                box_min=box_min,
                box_max=box_max,
            )
        )
    return objects


class SpatialPipeline:
    def __init__(
        self,
        depth: DepthEstimator,
        detector: ObjectDetector,
        segmenter: Segmenter,
        max_side: int = 1024,
    ) -> None:
        self.depth = depth
        self.detector = detector
        self.segmenter = segmenter
        self.max_side = max_side

    @classmethod
    def from_pretrained(
        cls, device: str | None = None, rtdetr_checkpoint: Path | None = None
    ) -> SpatialPipeline:
        """Load the pretrained models, downloading them on first use."""
        detector: ObjectDetector = (
            RTDetrDetector.from_pretrained(str(rtdetr_checkpoint), device)
            if rtdetr_checkpoint
            else GroundingDinoDetector.from_pretrained(device=device)
        )
        return cls(
            DepthAnythingEstimator.from_pretrained(device=device, scale=INDOOR_DEPTH_SCALE),
            detector,
            Sam2Segmenter.from_pretrained(device=device),
        )

    def run(
        self,
        photo: Image.Image,
        labels: Sequence[str] = DEFAULT_LABELS,
        intrinsics: CameraIntrinsics | None = None,
        distortion: Sequence[float] = (),
        on_step: Callable[[str], None] = lambda name: None,
    ) -> Scene:
        """Analyze a photo.

        Camera intrinsics come from, in order: the argument, the photo's metadata, or a
        typical phone lens. The last option is a guess and makes distances less reliable.
        ``on_step`` is called with the name of each stage as it starts.
        """
        focal = read_focal_35mm(photo)
        image = (ImageOps.exif_transpose(photo) or photo).convert("RGB")
        if intrinsics is not None:
            same_shape = abs(
                image.width / image.height - intrinsics.width / intrinsics.height
            ) < 0.01 * (image.width / image.height)
            if not same_shape:
                raise ValueError(
                    "calibration and photo have different shapes; use the same orientation"
                )
            camera, source = scale_intrinsics(intrinsics, image.width, image.height), "calibration"
            if any(distortion):
                image = undistort(image, camera, distortion)
        elif focal is not None:
            camera = intrinsics_from_focal_35mm(focal, image.width, image.height)
            source = "photo metadata"
        else:
            camera = intrinsics_from_focal_35mm(DEFAULT_FOCAL_35MM, image.width, image.height)
            source = "assumed phone lens"

        longest = max(image.size)
        if longest > self.max_side:
            ratio = self.max_side / longest
            image = image.resize(
                (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                Image.Resampling.LANCZOS,
            )
            camera = scale_intrinsics(camera, image.width, image.height)

        timings: dict[str, float] = {}
        on_step("depth")
        start = time.perf_counter()
        depth = self.depth.predict(image)
        timings["depth"] = time.perf_counter() - start

        on_step("detection")
        start = time.perf_counter()
        detections = self.detector.detect(image, labels)
        timings["detection"] = time.perf_counter() - start

        on_step("segmentation")
        start = time.perf_counter()
        masks = self.segmenter.segment(image, [item.box for item in detections])
        timings["segmentation"] = time.perf_counter() - start

        on_step("reconstruction")
        start = time.perf_counter()
        objects = build_objects(detections, masks, depth, camera)
        timings["reconstruction"] = time.perf_counter() - start
        return Scene(np.asarray(image), depth, camera, source, objects, timings)
