from __future__ import annotations

import numpy as np
import pytest

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.pipeline import build_objects
from spatialmind.types import Detection, Scene

CAMERA = CameraIntrinsics(fx=200, fy=200, cx=160, cy=120, width=320, height=240)

# label, pixel box (x0, y0, x1, y1), distance from the camera in meters
PLACEMENTS = (
    ("chair", (40, 100, 100, 180), 2.0),
    ("table", (180, 120, 280, 200), 2.0),
    ("chair", (130, 60, 160, 100), 4.0),
)


@pytest.fixture
def room() -> tuple[np.ndarray, list[Detection], list[np.ndarray]]:
    """A synthetic room: flat objects at known depths in front of a wall at 5 m."""
    depth = np.full((CAMERA.height, CAMERA.width), 5.0, dtype=np.float32)
    detections, masks = [], []
    for label, (x0, y0, x1, y1), distance in PLACEMENTS:
        depth[y0:y1, x0:x1] = distance
        mask = np.zeros(depth.shape, dtype=bool)
        mask[y0:y1, x0:x1] = True
        masks.append(mask)
        detections.append(Detection(label, 0.9, (x0, y0, x1, y1)))
    return depth, detections, masks


@pytest.fixture
def scene(room: tuple[np.ndarray, list[Detection], list[np.ndarray]]) -> Scene:
    pytest.importorskip("open3d")
    depth, detections, masks = room
    image = np.full((CAMERA.height, CAMERA.width, 3), 128, dtype=np.uint8)
    return Scene(
        image, depth, CAMERA, "calibration", build_objects(detections, masks, depth, CAMERA)
    )
