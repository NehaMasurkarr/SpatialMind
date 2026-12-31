import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py")

from scripts.prepare_nyu_depth_v2 import normalize_2d, normalize_rgb
from scripts.prepare_sun_rgbd import read_2d_boxes, read_intrinsics, scene_group


def test_nyu_images_are_upright() -> None:
    height, width, count = 48, 64, 5
    # h5py reverses MATLAB's (height, width, 3, count) order.
    assert normalize_rgb(np.zeros((count, 3, width, height)), count).shape == (5, 48, 64, 3)
    assert normalize_2d(np.zeros((count, width, height)), count).shape == (5, 48, 64)


def test_sun_labels_come_from_the_2d_annotation(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    document = {
        "objects": [{"name": "wall"}, None, {"name": "Chair:occluded"}],
        "frames": [{"polygon": [{"x": [], "y": []}, {"x": [1, 9], "y": [2, 8], "object": 2}]}],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    boxes = read_2d_boxes(path, 10, 10)
    assert [(box.label, box.xmin, box.ymax) for box in boxes] == [("chair", 1, 8)]


def test_single_line_intrinsics_are_read(tmp_path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (64, 48)).save(tmp_path / "a.jpg")
    (tmp_path / "intrinsics.txt").write_text("50 0 32 0 51 24 0 0 1", encoding="utf-8")
    camera = read_intrinsics(tmp_path / "intrinsics.txt", tmp_path / "a.jpg")
    assert camera is not None
    assert (camera.fx, camera.fy, camera.cx, camera.cy) == (50, 51, 32, 24)


def test_scene_group_only_uses_real_sequences() -> None:
    assert scene_group(Path("kv2/kinect2data/0001")) is None
    assert scene_group(Path("xtion/sun3ddata/lab/scan1/0001")) == "xtion/sun3ddata/lab/scan1"
