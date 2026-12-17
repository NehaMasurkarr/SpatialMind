# Dataset Preparation

SpatialMind uses SUN RGB-D as its primary indoor RGB-D dataset and NYU Depth V2 as supplementary depth evaluation data.

## Verified Sources

- SUN RGB-D: `https://rgbd.cs.princeton.edu/`
  - RGB-D archive: 6.885 GB (`SUNRGBD.zip`)
  - Toolbox: `SUNRGBDtoolbox.zip`
  - Official metadata: 10,335 RGB-D images, 146,617 2D polygons, and 58,657 3D bounding boxes.
  - The official README asks for the SUN RGB-D CVPR 2015 paper citation and additional citations for sourced datasets.
- NYU Depth V2: `https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html`
  - Labeled MATLAB archive: 2.972 GB
  - The official page reports 1,449 densely labeled pairs, 464 scenes, and 407,024 unlabeled frames.
  - Labeled data supplies metric `depths`, projected `rawDepths`, RGB, dense labels, instances, scenes, and scene types.

A machine-readable license was not published by the SUN RGB-D or NYU Depth V2 download pages reviewed here. Users must verify source terms and use only as permitted before redistribution or commercial use.

## Storage

The scripts require at least 12 GiB of free space by default. SUN RGB-D and extracted files need substantially more; keep at least 30–40 GiB available for a full primary archive and extraction.

## Download

```bash
python scripts/download_datasets.py --root data --minimum-free-gib 12
```

Downloads use curl resume (`--continue-at -`) and retry interrupted transfers. The script prints a SHA-256 digest after every completed file.

## Extract

```bash
python scripts/extract_datasets.py --root data
```

Archive members are checked to prevent path traversal. `.mat` labeled data is copied into the NYU raw-data directory.

## Preparation

```bash
python scripts/prepare_data.py --root data
```

Prepared and downloaded data must remain under `data/`; root-level `data/` is excluded from Git.

## Dataset Isolation

- SUN RGB-D uses the official `allsplit.mat` training/testing split from its toolbox.
- NYU splits must be supplied explicitly for repeatable experiments. Scene identifiers, not individual frames, must define train/test partition boundaries.
- Never merge SUN RGB-D and NYU Depth V2 records into the same training split. NYU samples may be used for separate supplementary depth evaluation.

## Quality Gates

- Validate RGB dimensions and depth dimensions.
- Store depth in meters and preserve invalid pixels as zero or a validity mask.
- Validate camera intrinsics and 2D/3D bounding-box ranges.
- Record scene identifiers and verify that no scene appears across splits.
