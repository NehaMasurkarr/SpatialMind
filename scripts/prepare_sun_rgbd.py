#!/usr/bin/env python3
"""Prepare SUN RGB-D manifests while preserving the official train/test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.io as sio
from PIL import Image

from spatialmind.data.preprocessing import load_depth
from spatialmind.data.schema import BoundingBox2D, BoundingBox3D, CameraIntrinsics, SceneSample
from spatialmind.data.visualization import save_rgb_depth_overlay


def decode_entry(value: object) -> str:
    array = np.asarray(value).reshape(-1)
    if array.size:
        return str(array[0]).strip()
    return ""


def clean_label(name: object) -> str:
    """Drop annotation suffixes such as ``chair:occluded``."""
    return str(name or "").split(":")[0].strip().lower() or "unknown"


def scene_group(relative: Path) -> str | None:
    """Return the capture sequence, or None when the folder is only a collection.

    Most samples sit at sensor/collection/sample and carry no scene identifier. The
    SUN3D samples are nested deeper, under place/sequence folders.
    """
    parents = relative.parts[:-1]
    return "/".join(parents) if len(parents) > 2 else None


def find_local_sample(sun_root: Path, official_path: str) -> Path | None:
    marker = "/SUNRGBD/"
    if marker not in official_path:
        candidate = sun_root / official_path.rsplit("SUNRGBD/", 1)[-1]
    else:
        candidate = sun_root / official_path.split(marker, 1)[1]
    if candidate.exists():
        return candidate
    basename = candidate.name
    matches = [path for path in sun_root.rglob(basename) if path.is_dir()]
    return matches[0] if matches else None


def read_intrinsics(path: Path, rgb_path: Path) -> CameraIntrinsics | None:
    try:
        matrix = np.loadtxt(path)
        if matrix.size == 9:
            matrix = matrix.reshape(3, 3)
        if matrix.ndim == 1:
            if matrix.size < 4:
                return None
            fx, fy, cx, cy = map(float, matrix[:4])
        else:
            if matrix.shape[0] < 3 or matrix.shape[1] < 3:
                return None
            fx = float(matrix[0, 0])
            fy = float(matrix[1, 1])
            cx = float(matrix[0, 2])
            cy = float(matrix[1, 2])
        if fx <= 0 or fy <= 0 or cx <= 0 or cy <= 0:
            return None
        rgb = np.asarray(Image.open(rgb_path))
        height, width = rgb.shape[:2]
        return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
    except (OSError, ValueError):
        return None


def read_2d_boxes(path: Path, width: int, height: int) -> list[BoundingBox2D]:
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    # Polygon indices refer to this file's own object list, not the 3D annotation list.
    label_names = [
        clean_label(record.get("name")) if isinstance(record, dict) else "unknown"
        for record in document.get("objects") or []
    ]
    boxes: list[BoundingBox2D] = []
    for frame in document.get("frames", []):
        for polygon in frame.get("polygon", []):
            xs = polygon.get("x", [])
            ys = polygon.get("y", [])
            if isinstance(xs, (int, float)):
                xs = [xs]
            if isinstance(ys, (int, float)):
                ys = [ys]
            if not xs or not ys:
                continue
            numeric_x = [float(value) for value in xs]
            numeric_y = [float(value) for value in ys]
            object_id = int(polygon.get("object", 0))
            label = (
                label_names[object_id]
                if 0 <= object_id < len(label_names)
                else f"object_{object_id}"
            )
            xmin = max(0.0, min(numeric_x))
            ymin = max(0.0, min(numeric_y))
            xmax = min(float(width), max(numeric_x))
            ymax = min(float(height), max(numeric_y))
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append(
                BoundingBox2D(
                    label=label,
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                )
            )
    return boxes


def read_3d_boxes(path: Path) -> list[BoundingBox3D]:
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    boxes: list[BoundingBox3D] = []
    for object_record in document.get("objects", []):
        if not isinstance(object_record, dict):
            continue
        name = clean_label(object_record.get("name"))
        polygons = object_record.get("polygon", [])
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for polygon in polygons:
            xs.extend(float(value) for value in polygon.get("X", []))
            ys.extend([float(polygon.get("Ymin", 0)), float(polygon.get("Ymax", 0))])
            zs.extend(float(value) for value in polygon.get("Z", []))
        if not xs or not ys or not zs:
            continue
        boxes.append(
            BoundingBox3D(
                label=name,
                centroid=(
                    (min(xs) + max(xs)) / 2,
                    (min(ys) + max(ys)) / 2,
                    (min(zs) + max(zs)) / 2,
                ),
                size=(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)),
            )
        )
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    sun_root = args.root / "raw" / "sun_rgbd" / "SUNRGBD"
    toolbox = args.root / "raw" / "sun_rgbd_toolbox" / "SUNRGBDtoolbox"
    split_path = toolbox / "traintestSUNRGBD" / "allsplit.mat"
    if not split_path.exists():
        raise FileNotFoundError(split_path)

    split_mat = sio.loadmat(split_path)
    manifests: dict[str, list[SceneSample]] = {"train": [], "test": []}

    split_keys: tuple[tuple[Literal["train", "test"], str], ...] = (
        ("train", "alltrain"),
        ("test", "alltest"),
    )
    for split_name, mat_key in split_keys:
        entries = split_mat[mat_key].reshape(-1)
        limit = len(entries) if args.limit <= 0 else min(len(entries), args.limit)
        for entry in entries[:limit]:
            official_path = decode_entry(entry)
            sample_dir = find_local_sample(sun_root, official_path)
            if sample_dir is None:
                continue

            rgb_candidates = list((sample_dir / "image").glob("*.jpg"))
            rgb_candidates.extend((sample_dir / "fullres").glob("*.jpg"))
            rgb_path = rgb_candidates[0] if rgb_candidates else None
            if rgb_path is None:
                continue

            depth_candidates = list((sample_dir / "depth_bfx").glob("*.png"))
            if not depth_candidates:
                depth_candidates = list((sample_dir / "depth").glob("*.png"))
            depth_path = depth_candidates[0] if depth_candidates else None

            intrinsics_path = sample_dir / "intrinsics.txt"
            intrinsics = (
                read_intrinsics(intrinsics_path, rgb_path) if intrinsics_path.exists() else None
            )

            box_3d_path = sample_dir / "annotation3Dfinal" / "index.json"
            boxes_3d = read_3d_boxes(box_3d_path)
            box_2d_path = sample_dir / "annotation2Dfinal" / "index.json"
            rgb_width, rgb_height = Image.open(rgb_path).size
            boxes_2d = read_2d_boxes(
                box_2d_path,
                intrinsics.width if intrinsics else rgb_width,
                intrinsics.height if intrinsics else rgb_height,
            )

            relative = sample_dir.relative_to(sun_root)
            manifests[split_name].append(
                SceneSample(
                    dataset="sun_rgbd",
                    sample_id=relative.as_posix(),
                    split=split_name,
                    rgb_path=rgb_path,
                    depth_path=(
                        depth_path if depth_path is not None and depth_path.exists() else None
                    ),
                    intrinsics=intrinsics,
                    boxes_2d=boxes_2d,
                    boxes_3d=boxes_3d,
                    scene_name=scene_group(relative),
                )
            )

    manifest_root = args.root / "prepared" / "sun_rgbd" / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    for manifest_split, samples in manifests.items():
        manifest = manifest_root / f"{manifest_split}.jsonl"
        with manifest.open("w", encoding="utf-8") as output:
            for sample in samples:
                output.write(sample.model_dump_json() + "\n")

    first = next((sample for split in ("train", "test") for sample in manifests[split]), None)
    if first is not None:
        if first.rgb_path.exists() and first.depth_path and first.depth_path.exists():
            rgb = np.asarray(Image.open(first.rgb_path).convert("RGB"))
            depth = load_depth(first.depth_path)
            visualization = args.root / "visualizations" / "sun_rgbd_sample.png"
            save_rgb_depth_overlay(first, rgb, depth, visualization)

    print(json.dumps({split: len(samples) for split, samples in manifests.items()}, indent=2))


if __name__ == "__main__":
    main()
