#!/usr/bin/env python3
"""Measure depth and object-distance error against real sensor depth.

Object distances use the annotated 2D boxes and the same SAM 2 masks for both sides, so the
error reflects depth and reconstruction only. A single depth scale is fitted on train images
and scored on separate test images, next to the unscaled model. Detection is measured by
train_rtdetr.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from spatialmind.data.loaders import ManifestLoader
from spatialmind.data.preprocessing import load_depth
from spatialmind.data.schema import SceneSample
from spatialmind.depth.estimator import DepthAnythingEstimator
from spatialmind.device import select_device
from spatialmind.evaluation.metrics import (
    average,
    depth_metrics,
    distance_errors,
    fit_depth_scale,
    summarize_distances,
)
from spatialmind.pipeline import build_objects
from spatialmind.segmentation.segmenter import Sam2Segmenter
from spatialmind.types import Detection

BACKGROUND = {"wall", "floor", "ceiling", "door", "window", "unknown", "picture", "curtain"}


def annotated_objects(sample: SceneSample, width: int, height: int) -> list[Detection]:
    """Up to eight clearly visible annotated objects, largest first."""
    boxes: dict[tuple[float, float, float, float], Detection] = {}
    for item in sample.boxes_2d:
        area = (item.xmax - item.xmin) * (item.ymax - item.ymin) / (width * height)
        if item.label not in BACKGROUND and 0.01 <= area <= 0.6:
            box = (item.xmin, item.ymin, item.xmax, item.ymax)
            boxes[box] = Detection(item.label, 1.0, box)
    return sorted(
        boxes.values(),
        key=lambda item: (item.box[2] - item.box[0]) * (item.box[3] - item.box[1]),
        reverse=True,
    )[:8]


def load_samples(root: Path, dataset: str, split: str, limit: int, seed: int) -> list[SceneSample]:
    """A repeatable random selection of images that have depth and camera intrinsics."""
    samples = [
        sample
        for sample in ManifestLoader(root / "prepared" / dataset, split)
        if sample.depth_path is not None and sample.intrinsics is not None
    ]
    if not samples:
        raise SystemExit(f"No {split} samples found. Run the preparation scripts first.")
    random.Random(seed).shuffle(samples)  # noqa: S311
    return samples[:limit]


def read_sample(sample: SceneSample) -> tuple[Image.Image, np.ndarray] | None:
    if sample.depth_path is None:
        return None
    with Image.open(sample.rgb_path) as source:
        image = source.convert("RGB")
    truth = load_depth(sample.depth_path)
    if truth.shape != (image.height, image.width) or not (truth > 0).any():
        print(f"skipped {sample.sample_id}: unusable depth")
        return None
    return image, truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=["sun_rgbd", "nyu_depth_v2"], default="sun_rgbd")
    parser.add_argument("--fit", type=int, default=300, help="train images used to fit the scale")
    parser.add_argument("--limit", type=int, default=300, help="test images used for the results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    estimator = DepthAnythingEstimator.from_pretrained(device=device)
    segmenter = Sam2Segmenter.from_pretrained(device=device) if args.dataset == "sun_rgbd" else None

    biases: list[float] = []
    fitting = load_samples(args.root, args.dataset, "train", args.fit, args.seed)
    for index, sample in enumerate(fitting, start=1):
        loaded = read_sample(sample)
        if loaded is not None:
            biases.append(depth_metrics(estimator.predict(loaded[0]), loaded[1])["bias"])
        print(f"fitting {index}/{len(fitting)}", end="\r", flush=True)
    scale = fit_depth_scale(biases)
    print(f"Depth scale from {len(biases)} train images: {scale:.3f}")

    scales = {"original": 1.0, "scaled": scale}
    depth_records: dict[str, list[dict[str, float]]] = {name: [] for name in scales}
    pairs: dict[str, list[tuple[float, float]]] = {name: [] for name in scales}
    latencies: list[float] = []
    testing = load_samples(args.root, args.dataset, "test", args.limit, args.seed)
    for index, sample in enumerate(testing, start=1):
        loaded = read_sample(sample)
        if loaded is None or sample.intrinsics is None:
            continue
        image, truth = loaded
        start = time.perf_counter()
        predicted = estimator.predict(image)
        latencies.append(time.perf_counter() - start)
        for name, factor in scales.items():
            depth_records[name].append(depth_metrics(predicted * factor, truth))

        if segmenter is not None:
            objects = annotated_objects(sample, image.width, image.height)
            masks = segmenter.segment(image, [item.box for item in objects])
            target = build_objects(objects, masks, truth, sample.intrinsics)
            for name, factor in scales.items():
                found = build_objects(objects, masks, predicted * factor, sample.intrinsics)
                pairs[name].extend(distance_errors(found, target))
        print(f"testing {index}/{len(testing)}", end="\r", flush=True)

    report = {
        "dataset": args.dataset,
        "device": device,
        "depth_scale": scale,
        "train_images": len(biases),
        "test_images": len(latencies),
        "depth": {name: average(records) for name, records in depth_records.items()},
        "distance": {name: summarize_distances(found) for name, found in pairs.items() if found},
        "median_depth_latency_s": float(np.median(latencies)),
    }
    output = args.output or Path("outputs") / f"evaluation_{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
