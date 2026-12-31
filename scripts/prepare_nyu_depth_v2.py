#!/usr/bin/env python3
"""Prepare the official NYU Depth V2 labeled MATLAB archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

# RGB camera calibration published in the official NYU Depth V2 toolbox (640x480).
NYU_INTRINSICS: dict[str, float | int] = {
    "fx": 518.857901,
    "fy": 519.469611,
    "cx": 325.582449,
    "cy": 253.736166,
    "width": 640,
    "height": 480,
}


def decode_array(dataset: h5py.Dataset, size: int) -> list[str]:
    values: list[str] = []
    array = np.asarray(dataset[()]).reshape(-1)
    for item in array:
        if isinstance(item, h5py.Reference):
            target = dataset.file[item]
            raw = np.asarray(target[()]).reshape(-1)
            if raw.dtype.kind in "US":
                text = "".join(str(value) for value in raw)
            else:
                text = bytes(raw.astype(np.uint8)).decode("utf-8", errors="replace")
            values.append(text.strip("\x00 "))
        else:
            values.append(str(item).strip())
    if len(values) < size:
        values.extend([""] * (size - len(values)))
    return values[:size]


def find_sample_axis(shape: tuple[int, ...], count: int) -> int:
    matches = [axis for axis, dimension in enumerate(shape) if dimension == count]
    if not matches:
        raise ValueError(f"cannot locate sample axis for count {count} in shape {shape}")
    return matches[0]


def normalize_rgb(images: h5py.Dataset, count: int) -> np.ndarray:
    array = np.asarray(images[()])
    sample_axis = find_sample_axis(array.shape, count)
    array = np.moveaxis(array, sample_axis, 0)
    if array.ndim == 4:
        channel_axis = next((axis for axis in range(1, 4) if array.shape[axis] == 3), None)
        if channel_axis is not None:
            array = np.moveaxis(array, channel_axis, -1)
    if array.shape[-1] != 3:
        raise ValueError(f"unexpected RGB shape after normalization: {array.shape}")
    # h5py exposes MATLAB arrays with reversed axes, so width comes before height.
    return np.asarray(array.swapaxes(1, 2), dtype=np.uint8)


def normalize_2d(array: np.ndarray, count: int) -> np.ndarray:
    sample_axis = find_sample_axis(array.shape, count)
    # h5py exposes MATLAB arrays with reversed axes, so width comes before height.
    return np.moveaxis(np.asarray(array), sample_axis, 0).swapaxes(1, 2)


def scene_split(scene: str) -> str:
    digest = hashlib.sha256(scene.encode("utf-8")).digest()[0]
    value = digest / 255
    if value < 0.80:
        return "train"
    if value < 0.90:
        return "val"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mat", type=Path, default=Path("data/raw/nyu_depth_v2/nyu_depth_v2_labeled.mat")
    )
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not args.mat.exists():
        raise FileNotFoundError(args.mat)

    prepared = args.root / "prepared" / "nyu_depth_v2"
    prepared.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.mat, "r") as mat:
        required = {
            "images",
            "depths",
            "rawDepths",
            "labels",
            "instances",
            "names",
            "scenes",
            "sceneTypes",
        }
        missing = sorted(required - set(mat.keys()))
        if missing:
            raise KeyError(f"missing NYU labeled fields: {missing}")

        rgb = normalize_rgb(
            mat["images"],
            mat["images"].shape[0] if mat["images"].shape[0] == 1449 else mat["depths"].shape[-1],
        )
        count = rgb.shape[0]
        limit = count if args.limit <= 0 else min(count, args.limit)
        depths = normalize_2d(np.asarray(mat["depths"][()]), count)
        raw_depths = normalize_2d(np.asarray(mat["rawDepths"][()]), count)
        labels = normalize_2d(np.asarray(mat["labels"][()]), count)
        instances = normalize_2d(np.asarray(mat["instances"][()]), count)
        scenes = decode_array(mat["scenes"], count)
        scene_types = decode_array(mat["sceneTypes"], count)

        manifests: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
        for index in range(limit):
            scene = scenes[index] or f"scene_{index:04d}"
            split = scene_split(scene)
            stem = f"{index:04d}"
            rgb_dir = prepared / split / "rgb"
            depth_dir = prepared / split / "depth"
            raw_depth_dir = prepared / split / "raw_depth"
            label_dir = prepared / split / "labels"
            instance_dir = prepared / split / "instances"
            for directory in (rgb_dir, depth_dir, raw_depth_dir, label_dir, instance_dir):
                directory.mkdir(parents=True, exist_ok=True)

            rgb_path = rgb_dir / f"{stem}.jpg"
            depth_path = depth_dir / f"{stem}.npy"
            raw_depth_path = raw_depth_dir / f"{stem}.npy"
            label_path = label_dir / f"{stem}.png"
            instance_path = instance_dir / f"{stem}.png"
            Image.fromarray(rgb[index]).save(rgb_path, quality=95)
            np.save(depth_path, np.asarray(depths[index], dtype=np.float32))
            np.save(raw_depth_path, np.asarray(raw_depths[index], dtype=np.float32))
            Image.fromarray(np.asarray(labels[index], dtype=np.uint16)).save(label_path)
            Image.fromarray(np.asarray(instances[index], dtype=np.uint16)).save(instance_path)

            manifests[split].append(
                {
                    "dataset": "nyu_depth_v2",
                    "sample_id": stem,
                    "split": split,
                    "rgb_path": str(rgb_path),
                    "depth_path": str(depth_path),
                    "intrinsics": NYU_INTRINSICS,
                    "scene_name": scene,
                    "scene_type": scene_types[index],
                    "label_path": str(label_path),
                    "instance_path": str(instance_path),
                }
            )

    manifest_root = prepared / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    for split, records in manifests.items():
        manifest = manifest_root / f"{split}.jsonl"
        with manifest.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record) + "\n")

    print(json.dumps({split: len(records) for split, records in manifests.items()}, indent=2))


if __name__ == "__main__":
    main()
