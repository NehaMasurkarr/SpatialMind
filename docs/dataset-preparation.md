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
python scripts/prepare_sun_rgbd.py --root data
python scripts/prepare_nyu_depth_v2.py --root data
python scripts/prepare_data.py --root data
```

## File Formats

- SUN RGB-D depth PNGs store millimeters rotated left by three bits. Use `spatialmind.data.preprocessing.load_depth`, which returns meters and marks invalid pixels as zero.
- NYU Depth V2 is a MATLAB file. h5py reads its axes in reverse, so the preparation script swaps width and height back.
- SUN RGB-D 2D polygons refer to the object list in the same 2D annotation file, not the 3D one.

Prepared and downloaded data must remain under `data/`; root-level `data/` is excluded from Git.

## Dataset Isolation

- SUN RGB-D uses the official `allsplit.mat` training/testing split from its toolbox.
- NYU splits must be supplied explicitly for repeatable experiments. Scene identifiers, not individual frames, must define train/test partition boundaries.
- SUN RGB-D includes the NYU Depth V2 labeled images under `kv1/NYUdata`. Detector training skips them.
- Never merge SUN RGB-D and NYU Depth V2 records into the same training split. NYU samples may be used for separate supplementary depth evaluation.

## Quality Gates

- Validate RGB dimensions and depth dimensions.
- Store depth in meters and preserve invalid pixels as zero or a validity mask.
- Validate camera intrinsics and 2D/3D bounding-box ranges.
- Record scene identifiers and verify that no scene appears across splits.

## Recorded Acquisition Results

- SUN RGB-D archive: 6.4 GiB, SHA-256 `1a6dbf2a1c9044c4805a35ee648d616ea39a231fd5bd6f77e84cd2b8287fe41c`.
- SUN RGB-D toolbox: 544 MiB, SHA-256 `946ee4dada878d508bcc0b754066c6d20e80160563d0277782cddaaee7b6e193`.
- NYU labeled archive: 2.8 GiB, SHA-256 `2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa`.
- NYU toolbox: 30 KiB, SHA-256 `6211b20f78a3b90e111b4e9f8d549acf3cfc298fdcb25164222edb9a994f3e36`.
- Extracted SUN RGB-D: 7.3 GiB across 285,925 files.
- SUN official manifest counts: 5,285 train and 5,050 test records (10,335 total).
- NYU labeled prepared output: 1,449 records — 1,197 train, 148 val, 104 test, scene-hash based on the scene identifier.
- NYU prepared output size: approximately 3.5 GiB.
- Representative visualizations: `data/visualizations/sun_rgbd_sample.png` and `data/visualizations/nyu_depth_v2_sample.png`.

The NYU preparation script assigns samples to train, val, or test using a deterministic scene-name hash, keeping a scene within one split.
