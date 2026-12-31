from pathlib import Path

import numpy as np
import pytest
from conftest import CAMERA
from PIL import Image

from spatialmind.reconstruction.camera import (
    calibrate_from_checkerboard,
    intrinsics_from_focal_35mm,
    load_calibration,
    read_focal_35mm,
    save_calibration,
    scale_intrinsics,
)
from spatialmind.reconstruction.pointcloud import back_project, object_points, save_scene_cloud
from spatialmind.spatial_reasoning.geometry import (
    camera_distance,
    center_distance,
    relations,
    surface_gap,
)
from spatialmind.types import Scene


def test_back_projection_round_trip() -> None:
    depth = np.random.default_rng(0).uniform(1, 5, (CAMERA.height, CAMERA.width))
    points, pixels = back_project(depth, CAMERA)
    columns = points[:, 0] * CAMERA.fx / points[:, 2] + CAMERA.cx - 0.5
    rows = points[:, 1] * CAMERA.fy / points[:, 2] + CAMERA.cy - 0.5
    assert np.allclose(np.stack([rows, columns], axis=1), pixels)


def test_back_projection_skips_invalid_depth_and_checks_shape() -> None:
    depth = np.zeros((CAMERA.height, CAMERA.width))
    depth[0, 0] = 1
    assert len(back_project(depth, CAMERA)[0]) == 1
    with pytest.raises(ValueError, match="does not match camera"):
        back_project(depth[:10], CAMERA)


def test_objects_are_measured_in_meters(scene: Scene) -> None:
    chair, table, far_chair = scene.objects
    assert [item.object_id for item in scene.objects] == ["chair 1", "table 1", "chair 2"]
    # Chair center pixel (70, 140) at 2 m; table center pixel (230, 160) at 2 m.
    assert np.allclose(chair.center, [-0.9, 0.2, 2.0], atol=0.02)
    assert center_distance(chair, table) == pytest.approx(np.hypot(1.6, 0.2), abs=0.03)
    assert surface_gap(chair, table) == pytest.approx(0.8, abs=0.1)
    assert camera_distance(far_chair) == pytest.approx(4.08, abs=0.05)
    assert chair.size[0] == pytest.approx(0.6, abs=0.03)


def test_relations_follow_the_camera_view(scene: Scene) -> None:
    chair, table, far_chair = scene.objects
    assert relations(chair, table) == ["to the left of", "above"]
    assert "behind" in relations(far_chair, table)
    assert "in front of" in relations(table, far_chair)
    assert relations(chair, chair) == ["level with"]


def test_background_pixels_in_mask_are_removed() -> None:
    pytest.importorskip("open3d")
    depth = np.full((CAMERA.height, CAMERA.width), 5.0)
    depth[100:180, 40:100] = 2.0
    mask = np.zeros(depth.shape, dtype=bool)
    mask[100:180, 40:115] = True  # 20% of the mask is wall
    points = object_points(depth, CAMERA, mask)
    assert points is not None
    assert points[:, 2].max() == pytest.approx(2.0)
    assert object_points(np.zeros_like(depth), CAMERA, mask) is None


def test_focal_length_from_photo_metadata(tmp_path: Path) -> None:
    image = Image.new("RGB", (4032, 3024))
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 26
    image.save(tmp_path / "photo.jpg", exif=exif)
    with Image.open(tmp_path / "photo.jpg") as photo:
        assert read_focal_35mm(photo) == 26
    assert read_focal_35mm(image) is None
    camera = intrinsics_from_focal_35mm(26, 4032, 3024)
    assert camera.fx == pytest.approx(3028.6, abs=1)
    assert scale_intrinsics(camera, 1008, 756).fx == pytest.approx(camera.fx / 4)


def test_checkerboard_calibration_recovers_camera(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    square, scale = 40, 0.03 / 40
    board = np.full((8 * square, 11 * square), 255, dtype=np.uint8)
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                y, x = row * square + square // 2, column * square + square // 2
                board[y : y + square, x : x + square] = 0
    matrix = np.array([[800.0, 0, 480], [0, 800, 360], [0, 0, 1]])
    to_metric = np.array(
        [
            [scale, 0, -scale * board.shape[1] / 2],
            [0, scale, -scale * board.shape[0] / 2],
            [0, 0, 1],
        ]
    )
    paths = []
    for index, angles in enumerate([(0.4, 0, 0), (-0.4, 0.2, 0), (0, 0.5, 0.1), (0.3, -0.4, 0)]):
        rotation, _ = cv2.Rodrigues(np.array(angles, dtype=np.float64))
        pose = np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, 0.6]])
        view = cv2.warpPerspective(
            board, matrix @ pose @ to_metric, (960, 720), flags=cv2.INTER_AREA, borderValue=255
        )
        paths.append(tmp_path / f"{index}.png")
        cv2.imwrite(str(paths[-1]), view)

    camera, distortion, error = calibrate_from_checkerboard(paths, (9, 6), 0.03)
    assert error < 0.5
    assert camera.fx == pytest.approx(800, rel=0.02)
    assert camera.cx == pytest.approx(480, abs=12)
    save_calibration(tmp_path / "camera.json", camera, distortion)
    assert load_calibration(tmp_path / "camera.json") == (camera, distortion)
    with pytest.raises(ValueError, match="at least 3"):
        calibrate_from_checkerboard(paths[:2], (9, 6), 0.03)


def test_scene_cloud_export(scene: Scene, tmp_path: Path) -> None:
    o3d = pytest.importorskip("open3d")
    path = tmp_path / "room.ply"
    save_scene_cloud(path, scene.image, scene.depth, scene.intrinsics)
    assert len(o3d.io.read_point_cloud(str(path)).points) == scene.depth.size
