# SpatialMind

### Multimodal 3D Scene Understanding & Spatial Reasoning

SpatialMind is a computer vision and multimodal AI project designed to transform indoor RGB images into spatially grounded 3D scene representations, combining monocular depth estimation, open-vocabulary object detection, instance segmentation, and geometry-based spatial reasoning.

## Technical Architecture

| Component | Technology |
|---|---|
| Metric Depth Estimation | Depth Anything V2 |
| Object Detection | Grounding DINO, RT-DETR |
| Instance Segmentation | SAM 2 |
| Camera Calibration | OpenCV |
| 3D Reconstruction | Open3D |
| Spatial Reasoning | NumPy, SciPy |
| Multimodal Question Answering | Qwen-VL, LangGraph |
| Model Training | PyTorch |
| Application Interface | Gradio |

## System Pipeline

1. Estimate metric depth from indoor RGB images.
2. Identify and segment objects using open-vocabulary detection.
3. Back-project image pixels into 3D coordinates using camera intrinsics.
4. Construct object-level point clouds and 3D bounding boxes.
5. Compute object distances, dimensions, and spatial relationships.
6. Ground natural-language questions in reconstructed scene geometry.

## Dataset Sources

- **SUN RGB-D** is the primary dataset. The downloaded archive is approximately 6.4 GiB; the official split contains 5,285 train and 5,050 test records (10,335 total).
- **NYU Depth V2** is supplementary depth evaluation data. The labeled archive is approximately 2.8 GiB and contains 1,449 densely labeled pairs. Prepared scene-hashed splits contain 1,197 train, 148 val, and 104 test records.

The official source pages and citation/licensing status are summarized in `docs/dataset-preparation.md`. Source terms must be reviewed before redistribution or commercial use.

## Data Preparation

```bash
python scripts/download_datasets.py --root data --minimum-free-gib 12
python scripts/extract_datasets.py --root data
python scripts/prepare_data.py --root data
```

Do not download, process, or commit datasets until the available disk and source terms have been reviewed. Dataset data remains outside Git tracking under `data/`.

## Evaluation Framework

- Depth estimation: MAE, RMSE, AbsRel
- Object detection: mAP, precision, recall
- Segmentation: IoU
- Spatial reasoning: absolute and relative distance error
- System performance: inference latency and memory utilization

## Engineering

The repository follows a modular Python architecture with independently configurable components, typed interfaces, automated testing, static type checking, and continuous integration through GitHub Actions.

## Installation

```bash
git clone https://github.com/NehaMasurkarr/SpatialMind.git
cd SpatialMind

python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Testing

```bash
pytest
ruff check .
ruff format --check .
mypy src tests
```

## License

MIT License.
