"""Run each model wrapper through the real model classes, with tiny random weights.

This checks inputs, outputs and post-processing without downloading pretrained models. It
says nothing about accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import CAMERA
from PIL import Image

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.pipeline import SpatialPipeline
from spatialmind.training.rtdetr import CLASSES, Example, TrainConfig, evaluate, train
from spatialmind.types import Detection

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture
def photo() -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def tiny_rtdetr() -> tuple[Any, Any]:
    backbone = transformers.RTDetrResNetConfig(
        embedding_size=8,
        hidden_sizes=[8, 16, 24, 32],
        depths=[1, 1, 1, 1],
        layer_type="basic",
        out_features=["stage2", "stage3", "stage4"],
    )
    config = transformers.RTDetrConfig(
        backbone_config=backbone,
        encoder_in_channels=[16, 24, 32],
        encoder_hidden_dim=32,
        d_model=32,
        decoder_in_channels=[32, 32, 32],
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        decoder_layers=2,
        num_queries=20,
        num_denoising=4,
        id2label=dict(enumerate(CLASSES)),
        label2id={name: index for index, name in enumerate(CLASSES)},
    )
    processor = transformers.RTDetrImageProcessor(size={"height": 160, "width": 160})
    return transformers.RTDetrForObjectDetection(config), processor


def test_depth_wrapper(photo: Image.Image) -> None:
    from spatialmind.depth.estimator import DepthAnythingEstimator

    backbone = transformers.Dinov2Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        image_size=70,
        patch_size=14,
        out_indices=[1, 2, 3, 4],
        reshape_hidden_states=False,
        apply_layernorm=True,
    )
    config = transformers.DepthAnythingConfig(
        backbone_config=backbone,
        reassemble_hidden_size=32,
        neck_hidden_sizes=[8, 16, 24, 32],
        fusion_hidden_size=16,
        head_hidden_size=8,
        depth_estimation_type="metric",
        max_depth=20,
    )
    processor = transformers.DPTImageProcessor(
        size={"height": 70, "width": 70}, keep_aspect_ratio=True, ensure_multiple_of=14
    )
    estimator = DepthAnythingEstimator(
        transformers.DepthAnythingForDepthEstimation(config), processor, "cpu"
    )
    depth = estimator.predict(photo)
    assert depth.shape == (120, 160)
    assert depth.dtype == np.float32
    assert 0 <= depth.min() <= depth.max() <= 20


def test_grounding_dino_wrapper(photo: Image.Image, tmp_path: Path) -> None:
    from spatialmind.detection.detectors import GroundingDinoDetector

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?", "chair", "table"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(str(tmp_path / "vocab.txt"))
    config = transformers.GroundingDinoConfig(
        backbone_config=transformers.SwinConfig(
            image_size=64,
            embed_dim=8,
            depths=[1, 1, 1, 1],
            num_heads=[1, 1, 2, 2],
            window_size=4,
            out_features=["stage2", "stage3", "stage4"],
        ),
        text_config=transformers.BertConfig(
            vocab_size=len(words),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        ),
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        num_queries=15,
    )
    processor = transformers.GroundingDinoProcessor(
        transformers.GroundingDinoImageProcessor(size={"shortest_edge": 96, "longest_edge": 128}),
        tokenizer,
    )
    detector = GroundingDinoDetector(
        transformers.GroundingDinoForObjectDetection(config), processor, "cpu", 0.0, 0.0
    )
    found = detector.detect(photo, ["chair", "table"])
    assert found
    assert {item.label for item in found} <= {"chair", "table"}
    assert all(item.box[2] <= 160 and item.box[3] <= 120 for item in found)
    assert detector.detect(photo, []) == []


def test_sam2_wrapper(photo: Image.Image) -> None:
    from spatialmind.segmentation.segmenter import Sam2Segmenter

    model = transformers.Sam2Model(transformers.Sam2Config())
    processor = transformers.Sam2Processor(transformers.Sam2ImageProcessor())
    segmenter = Sam2Segmenter(model, processor, "cpu")
    masks = segmenter.segment(photo, [(5, 5, 60, 60), (70, 20, 150, 110), (0, 0, 20, 20)])
    assert [mask.shape for mask in masks] == [(120, 160)] * 3
    assert all(mask.dtype == bool for mask in masks)
    assert segmenter.segment(photo, []) == []


def test_rtdetr_training_and_reload(photo: Image.Image, tmp_path: Path) -> None:
    from spatialmind.detection.detectors import RTDetrDetector

    photo.save(tmp_path / "photo.jpg")
    example = Example(tmp_path / "photo.jpg", ((10, 10, 80, 90), (90, 20, 150, 100)), (1, 3))
    model, processor = tiny_rtdetr()
    config = TrainConfig(tmp_path / "run", epochs=2, batch_size=2, workers=0)
    checkpoint = train(model, processor, [example] * 4, [example], "cpu", config)
    assert len(config.history) == 2

    detector = RTDetrDetector.from_pretrained(str(checkpoint), "cpu")
    detector.threshold = 0.0
    assert {item.label for item in detector.detect(photo, ["chair"])} <= {"chair"}
    report = evaluate(detector.model, detector.processor, [example], "cpu")
    assert 0 <= report["map"] <= 1
    assert {"map_chair", "map_table"} <= set(report)


class FakeDepth:
    def predict(self, image: Image.Image) -> np.ndarray:
        depth = np.full((image.height, image.width), 5.0, dtype=np.float32)
        depth[100:180, 40:100] = 2.0
        return depth


class FakeDetector:
    def detect(self, image: Image.Image, labels: Any) -> list[Detection]:
        return [Detection("chair", 0.9, (40, 100, 100, 180))]


class FakeSegmenter:
    def segment(self, image: Image.Image, boxes: Any) -> list[np.ndarray]:
        masks = []
        for x0, y0, x1, y1 in boxes:
            mask = np.zeros((image.height, image.width), dtype=bool)
            mask[int(y0) : int(y1), int(x0) : int(x1)] = True
            masks.append(mask)
        return masks


def test_pipeline_and_app() -> None:
    gradio = pytest.importorskip("gradio")
    from spatialmind.deployment.app import build_app, object_rows, suggest_questions, summarize
    from spatialmind.multimodal.agent import SpatialAgent
    from spatialmind.visualization import draw_depth, draw_objects, measured_line, plot_scene

    pipeline = SpatialPipeline(FakeDepth(), FakeDetector(), FakeSegmenter(), max_side=320)
    photo = Image.new("RGB", (640, 480), "gray")
    scene = pipeline.run(photo)
    assert scene.image.shape == (240, 320, 3)
    assert scene.intrinsics_source == "assumed phone lens"
    assert "typical phone lens" in summarize(scene)
    assert object_rows(scene)[0][0] == "chair 1"
    assert suggest_questions(scene)[0] == "How far is chair 1 from the camera?"
    assert draw_objects(scene).size == draw_depth(scene).size == (320, 240)
    line = measured_line(scene, ["chair 1"], to_camera=True)
    assert len(plot_scene(scene).data) == 2
    assert "5.0" not in plot_scene(scene, line).layout.scene.annotations[-1].text
    assert measured_line(scene, ["chair 1"]) is None

    calibrated = pipeline.run(photo, intrinsics=CAMERA, distortion=[0.01, 0, 0, 0, 0])
    assert calibrated.intrinsics.fx == pytest.approx(200)
    portrait = CameraIntrinsics(fx=200, fy=200, cx=120, cy=160, width=240, height=320)
    with pytest.raises(ValueError, match="same orientation"):
        pipeline.run(photo, intrinsics=portrait)
    assert isinstance(build_app(pipeline, SpatialAgent()), gradio.Blocks)
