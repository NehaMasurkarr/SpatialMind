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

## Datasets

- **SUN RGB-D:** Indoor scene understanding, object detection, and 3D bounding box annotations.
- **NYU Depth V2:** Metric depth estimation and geometric evaluation.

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
