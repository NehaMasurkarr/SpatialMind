#!/usr/bin/env python3
"""Measure depth and object-distance error against real sensor depth.

Object distances use the annotated 2D boxes and the same SAM 2 masks for both sides, so the
error reflects depth and reconstruction only. Every image is scored with and without the
focal length correction. Choose settings on the train split and report the test split. Detection is measured by train_rtdetr.py.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from spatialmind.data.loaders import ManifestLoader
from spatialmind.data.preprocessing import load_depth
from spatialmind.data.schema import SceneSample
from spatialmind.depth.estimator import DepthAnythingEstimator, focal_correction
from spatialmind.device import select_device
from spatialmind.evaluation.metrics import (
    average,
    depth_metrics,
    distance_errors,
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


def peak_memory_gib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / 1024 ** (3 if sys.platform == "darwin" else 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=["sun_rgbd", "nyu_depth_v2"], default="sun_rgbd")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    samples = [
        sample
        for sample in ManifestLoader(args.root / "prepared" / args.dataset, args.split)
        if sample.depth_path is not None and sample.intrinsics is not None
    ]
    if not samples:
        raise SystemExit("No samples found. Run the preparation scripts first.")
    random.Random(args.seed).shuffle(samples)  # noqa: S311
    samples = samples[: args.limit]

    device = select_device(args.device)
    estimator = DepthAnythingEstimator.from_pretrained(device=device)
    use_objects = args.dataset == "sun_rgbd"
    segmenter = Sam2Segmenter.from_pretrained(device=device) if use_objects else None

    variants = ("original", "focal_corrected")
    depth_records: dict[str, list[dict[str, float]]] = {name: [] for name in variants}
    pairs: dict[str, list[tuple[float, float]]] = {name: [] for name in variants}
    latencies: list[float] = []
    for index, sample in enumerate(samples, start=1):
        if sample.depth_path is None or sample.intrinsics is None:
            continue
        with Image.open(sample.rgb_path) as source:
            image = source.convert("RGB")
        truth = load_depth(sample.depth_path)
        if truth.shape != (image.height, image.width) or not (truth > 0).any():
            print(f"skipped {sample.sample_id}: unusable depth")
            continue
        start = time.perf_counter()
        predicted = estimator.predict(image)
        latencies.append(time.perf_counter() - start)
        predictions = {
            "original": predicted,
            "focal_corrected": predicted * focal_correction(sample.intrinsics),
        }
        for name, depth in predictions.items():
            depth_records[name].append(depth_metrics(depth, truth))

        if segmenter is not None:
            objects = annotated_objects(sample, image.width, image.height)
            masks = segmenter.segment(image, [item.box for item in objects])
            target = build_objects(objects, masks, truth, sample.intrinsics)
            for name, depth in predictions.items():
                found = build_objects(objects, masks, depth, sample.intrinsics)
                pairs[name].extend(distance_errors(found, target))
        print(f"{index}/{len(samples)}", end="\r", flush=True)

    report = {
        "dataset": args.dataset,
        "split": args.split,
        "images": len(latencies),
        "device": device,
        "depth": {name: average(records) for name, records in depth_records.items()},
        "distance": {name: summarize_distances(values) for name, values in pairs.items() if values},
        "median_depth_latency_s": float(np.median(latencies)),
        "peak_process_memory_gib": peak_memory_gib(),
    }
    output = args.output or Path("outputs") / f"evaluation_{args.dataset}_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
