"""Data structures passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spatialmind.data.schema import CameraIntrinsics


@dataclass(frozen=True)
class Detection:
    """A labeled 2D box in pixels, ordered xmin, ymin, xmax, ymax."""

    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class SceneObject:
    """An object placed in camera coordinates (meters; x right, y down, z forward).

    Only the surface facing the camera is reconstructed, so ``size`` is the visible extent.
    """

    object_id: str
    label: str
    score: float
    box_2d: tuple[float, float, float, float]
    mask: np.ndarray = field(repr=False)
    points: np.ndarray = field(repr=False)
    box_min: np.ndarray
    box_max: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return np.asarray((self.box_min + self.box_max) / 2)

    @property
    def size(self) -> np.ndarray:
        return np.asarray(self.box_max - self.box_min)


@dataclass(frozen=True)
class Scene:
    image: np.ndarray = field(repr=False)
    depth: np.ndarray = field(repr=False)
    intrinsics: CameraIntrinsics
    intrinsics_source: str
    objects: list[SceneObject]
    timings: dict[str, float] = field(default_factory=dict)

    def labels(self) -> list[str]:
        return sorted({item.label for item in self.objects})
