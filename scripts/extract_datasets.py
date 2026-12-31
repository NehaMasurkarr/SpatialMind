#!/usr/bin/env python3
"""Safely extract downloaded SUN RGB-D and NYU Depth V2 archives."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def safe_destination(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError(f"Unsafe archive member: {member.filename}")


def extract_zip(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        safe_destination(archive, destination)
        archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()

    downloads = args.root / "downloads"
    datasets = args.root / "raw"

    extracts = {
        "SUNRGBD.zip": datasets / "sun_rgbd",
        "SUNRGBDtoolbox.zip": datasets / "sun_rgbd_toolbox",
        "toolbox_nyu_depth_v2.zip": datasets / "nyu_depth_v2_toolbox",
    }
    for filename, destination in extracts.items():
        archive = downloads / filename
        if archive.exists():
            print(f"Extracting {archive} -> {destination}", flush=True)
            extract_zip(archive, destination)

    nyu_mat = downloads / "nyu_depth_v2_labeled.mat"
    if nyu_mat.exists():
        nyu_destination = datasets / "nyu_depth_v2"
        nyu_destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(nyu_mat, nyu_destination / nyu_mat.name)


if __name__ == "__main__":
    main()
