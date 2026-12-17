#!/usr/bin/env python3
"""Download official SUN RGB-D and NYU Depth V2 files with resume support."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

DATASETS = {
    "sun": (
        "https://rgbd.cs.princeton.edu/data/SUNRGBD.zip",
        "SUNRGBD.zip",
    ),
    "sun-toolbox": (
        "https://rgbd.cs.princeton.edu/data/SUNRGBDtoolbox.zip",
        "SUNRGBDtoolbox.zip",
    ),
    "nyu": (
        "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
        "nyu_depth_v2_labeled.mat",
    ),
    "nyu-toolbox": (
        "https://cs.nyu.edu/~fergus/datasets/toolbox_nyu_depth_v2.zip",
        "toolbox_nyu_depth_v2.zip",
    ),
}


def available_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return usage.free


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, minimum_free_gib: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = minimum_free_gib * 1024**3
    free = available_bytes(destination.parent)
    if free < required:
        raise RuntimeError(
            f"Only {free / 1024**3:.1f} GiB free; at least {minimum_free_gib:.1f} GiB required"
        )

    command = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--continue-at",
        "-",
        "--output",
        str(destination),
        url,
    ]
    print(f"Downloading {url}", flush=True)
    subprocess.run(command, check=True)  # noqa: S603
    print(f"SHA256 {destination.name} {sha256(destination)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--minimum-free-gib", type=float, default=12.0)
    args = parser.parse_args()

    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in selected:
        url, filename = DATASETS[name]
        download(url, args.root / "downloads" / filename, args.minimum_free_gib)


if __name__ == "__main__":
    main()
