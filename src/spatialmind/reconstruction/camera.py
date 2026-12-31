from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from spatialmind.data.schema import CameraIntrinsics

FULL_FRAME_DIAGONAL_MM = 43.267
DEFAULT_FOCAL_35MM = 26.0
_EXIF_IFD = 0x8769
_FOCAL_35MM_TAG = 0xA405


def intrinsics_from_focal_35mm(focal_35mm: float, width: int, height: int) -> CameraIntrinsics:
    """Convert a 35 mm equivalent focal length to pixels, assuming a centered lens."""
    if focal_35mm <= 0:
        raise ValueError("focal length must be positive")
    focal = focal_35mm * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM
    return CameraIntrinsics(
        fx=focal, fy=focal, cx=width / 2, cy=height / 2, width=width, height=height
    )


def read_focal_35mm(image: Image.Image) -> float | None:
    """Read the 35 mm equivalent focal length from photo metadata, if present."""
    value = image.getexif().get_ifd(_EXIF_IFD).get(_FOCAL_35MM_TAG)
    try:
        focal = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return None
    return focal if focal > 0 else None


def scale_intrinsics(camera: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    """Adjust intrinsics after the image is resized."""
    scale_x, scale_y = width / camera.width, height / camera.height
    return CameraIntrinsics(
        fx=camera.fx * scale_x,
        fy=camera.fy * scale_y,
        cx=camera.cx * scale_x,
        cy=camera.cy * scale_y,
        width=width,
        height=height,
    )


def calibrate_from_checkerboard(
    image_paths: Sequence[Path], corners: tuple[int, int], square_m: float
) -> tuple[CameraIntrinsics, list[float], float]:
    """Calibrate a camera with OpenCV from checkerboard photos.

    ``corners`` counts inner corners as (columns, rows). Returns the intrinsics, the
    lens distortion coefficients and the reprojection error in pixels.
    """
    import cv2

    template = np.zeros((corners[0] * corners[1], 3), np.float32)
    template[:, :2] = np.mgrid[0 : corners[0], 0 : corners[1]].T.reshape(-1, 2) * square_m
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    for path in image_paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"cannot read calibration image: {path}")
        current = (int(gray.shape[1]), int(gray.shape[0]))
        if size is not None and current != size:
            raise ValueError("all calibration photos must have the same size and orientation")
        size = current
        found, detected = cv2.findChessboardCornersSB(gray, corners)
        if found:
            object_points.append(template)
            image_points.append(np.asarray(detected, dtype=np.float32))
    if size is None or len(object_points) < 3:
        raise ValueError(f"checkerboard found in {len(object_points)} photos; at least 3 needed")

    error, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points, image_points, size, None, None
    )
    camera = CameraIntrinsics(
        fx=float(matrix[0, 0]),
        fy=float(matrix[1, 1]),
        cx=float(matrix[0, 2]),
        cy=float(matrix[1, 2]),
        width=size[0],
        height=size[1],
    )
    return camera, [float(value) for value in np.ravel(distortion)], float(error)


def save_calibration(path: Path, camera: CameraIntrinsics, distortion: Sequence[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"intrinsics": camera.model_dump(), "distortion": list(distortion)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_calibration(path: Path) -> tuple[CameraIntrinsics, list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return CameraIntrinsics.model_validate(payload["intrinsics"]), [
        float(value) for value in payload.get("distortion", [])
    ]


def undistort(
    image: Image.Image, camera: CameraIntrinsics, distortion: Sequence[float]
) -> Image.Image:
    """Remove lens distortion so straight lines and distances stay straight."""
    import cv2

    matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    corrected = cv2.undistort(np.asarray(image), matrix, np.asarray(distortion, dtype=np.float64))
    return Image.fromarray(np.asarray(corrected))
