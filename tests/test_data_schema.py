from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from spatialmind.data.loaders import validate_scene_isolation
from spatialmind.data.preprocessing import DepthConfig, validate_depth
from spatialmind.data.schema import BoundingBox2D, CameraIntrinsics, SceneSample


def test_scene_sample_schema() -> None:
    sample = SceneSample(
        dataset="nyu_depth_v2",
        sample_id="sample-001",
        split="train",
        rgb_path=Path("data/rgb.png"),
        intrinsics=CameraIntrinsics(fx=525, fy=525, cx=320, cy=240, width=640, height=480),
        boxes_2d=[BoundingBox2D(label="chair", xmin=10, ymin=20, xmax=100, ymax=200)],
    )
    assert sample.split == "train"


def test_invalid_bounding_box_is_rejected() -> None:
    with pytest.raises(ValidationError):
        BoundingBox2D(label="chair", xmin=100, ymin=20, xmax=10, ymax=200)


def test_depth_validation_clamps_invalid_values() -> None:
    depth = np.array([[1.0, np.nan], [np.inf, 2.0]], dtype=np.float32)
    validated = validate_depth(depth, DepthConfig())
    assert validated.shape == (2, 2)
    assert np.array_equal(validated, np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32))


def test_depth_rejects_integer_values() -> None:
    with pytest.raises(TypeError):
        validate_depth(np.ones((2, 2), dtype=np.uint16))


def test_scene_isolation_rejects_overlap() -> None:
    train = SceneSample(
        dataset="nyu_depth_v2",
        sample_id="train",
        split="train",
        rgb_path=Path("train.png"),
        scene_name="office_0001",
    )
    test = SceneSample(
        dataset="nyu_depth_v2",
        sample_id="test",
        split="test",
        rgb_path=Path("test.png"),
        scene_name="office_0001",
    )

    with pytest.raises(ValueError, match="scene leakage"):
        validate_scene_isolation([train, test])
