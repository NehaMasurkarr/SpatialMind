from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spatialmind.data.loaders import is_nyu_overlap
from spatialmind.data.preprocessing import DepthConfig, load_depth, validate_depth
from spatialmind.data.schema import BoundingBox2D, CameraIntrinsics, SceneSample
from spatialmind.depth.estimator import focal_correction
from spatialmind.detection.boxes import box_iou, clip_box, suppress_duplicates
from spatialmind.detection.detectors import match_label, parse_labels
from spatialmind.evaluation.metrics import depth_metrics, distance_errors, summarize_distances
from spatialmind.training.rtdetr import build_examples, class_index, split_validation
from spatialmind.types import Detection, Scene


def encode_sun(millimeters: np.ndarray) -> np.ndarray:
    value = millimeters.astype(np.uint16)
    return np.asarray((value << 3) | (value >> 13), dtype=np.uint16)


def test_sun_depth_is_decoded_to_meters(tmp_path: Path) -> None:
    path = tmp_path / "depth.png"
    Image.fromarray(encode_sun(np.array([[2000, 0], [7999, 12000]]))).save(path)
    depth = load_depth(path, DepthConfig())
    assert np.allclose(depth, [[2.0, 0.0], [7.999, 0.0]])


def test_negative_depth_is_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        validate_depth(np.array([[-1.0, 2.0]]))


def test_depth_metrics() -> None:
    truth = np.array([[2.0, 4.0], [0.0, 1.0]])
    metrics = depth_metrics(np.array([[2.2, 4.0], [9.0, 2.0]]), truth)
    assert metrics["mae"] == pytest.approx(0.4)
    assert metrics["abs_rel"] == pytest.approx((0.1 + 0 + 1) / 3)
    assert metrics["delta1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="no valid depth"):
        depth_metrics(truth, np.zeros((2, 2)))


def test_focal_correction_scales_with_the_lens() -> None:
    camera = CameraIntrinsics(fx=866, fy=866, cx=500, cy=375, width=1000, height=750)
    assert focal_correction(camera) == pytest.approx(1.0)
    wider = camera.model_copy(update={"fx": 433.0})
    assert focal_correction(wider) == pytest.approx(0.5)


def test_distance_errors_match_the_same_objects(scene: Scene) -> None:
    pairs = distance_errors(scene.objects[1:], scene.objects)
    assert len(pairs) == 1
    summary = summarize_distances(pairs)
    assert summary["mean_abs_error_m"] == 0


def test_boxes_and_labels() -> None:
    assert box_iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert clip_box((-5, 0, 50, 700), 100, 100) == (0, 0, 50, 100)
    assert clip_box((99, 0, 200, 50), 100, 100) is None
    bed = Detection("bed", 0.9, (0, 0, 100, 100))
    repeat = Detection("bed", 0.5, (0, 0, 100, 90))
    pillow = Detection("pillow", 0.4, (10, 10, 40, 30))
    assert suppress_duplicates([repeat, pillow, bed]) == [bed, pillow]
    assert match_label("coffee table", ["table", "coffee table"]) == "coffee table"
    assert match_label("wooden chair", ["table", "chair"]) == "chair"
    assert match_label("coffee", ["table", "coffee table"]) == "coffee table"
    assert match_label("##", ["table"]) is None
    assert parse_labels(" Chair, coffee  table., ,chair") == ["chair", "coffee table"]


def sample(identifier: str, label: str, scene_name: str | None = None) -> SceneSample:
    return SceneSample(
        dataset="sun_rgbd",
        sample_id=identifier,
        split="train",
        rgb_path=Path(identifier) / "image" / "a.jpg",
        boxes_2d=[BoundingBox2D(label=label, xmin=1, ymin=1, xmax=9, ymax=9)],
        scene_name=scene_name,
    )


def test_training_examples() -> None:
    assert class_index("dining table") == class_index("coffeetable") == class_index("table")
    assert class_index("tv") == class_index("monitor")
    assert class_index("wall") is None
    overlap = sample("kv1/NYUdata/NYU0001", "chair")
    assert is_nyu_overlap(overlap)
    kept = build_examples([overlap, sample("kv2/a/1", "chair"), sample("kv2/a/2", "wall")])
    assert [str(item.image_path) for item in kept] == ["kv2/a/1/image/a.jpg"]


def test_validation_split_keeps_sequences_together() -> None:
    samples = [sample(f"s/{i}", "chair", f"sequence_{i % 40}") for i in range(400)]
    train, held_out = split_validation(samples)
    assert len(train) + len(held_out) == 400
    assert held_out
    assert not {s.scene_name for s in train} & {s.scene_name for s in held_out}
