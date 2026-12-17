from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class BoundingBox2D(BaseModel):
    label: str
    xmin: float = Field(ge=0)
    ymin: float = Field(ge=0)
    xmax: float = Field(ge=0)
    ymax: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_order(self) -> "BoundingBox2D":
        if self.xmax < self.xmin or self.ymax < self.ymin:
            raise ValueError("bounding box coordinates are not ordered")
        return self


class BoundingBox3D(BaseModel):
    label: str
    centroid: tuple[float, float, float]
    size: tuple[float, float, float]
    orientation: tuple[float, float, float, float] | None = None


class CameraIntrinsics(BaseModel):
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float = Field(gt=0)
    cy: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class SceneSample(BaseModel):
    dataset: Literal["sun_rgbd", "nyu_depth_v2"]
    sample_id: str
    split: Literal["train", "val", "test"]
    rgb_path: Path
    depth_path: Path | None = None
    intrinsics: CameraIntrinsics | None = None
    boxes_2d: list[BoundingBox2D] = Field(default_factory=list)
    boxes_3d: list[BoundingBox3D] = Field(default_factory=list)
    scene_name: str | None = None

    @model_validator(mode="after")
    def validate_paths(self) -> "SceneSample":
        if not self.rgb_path.is_absolute() and not str(self.rgb_path).strip():
            raise ValueError("rgb_path must be a usable path")
        return self
