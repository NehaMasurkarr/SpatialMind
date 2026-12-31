# SpatialMind

### Multimodal 3D Scene Understanding & Spatial Reasoning

SpatialMind turns one indoor photo into a metric 3D scene, then answers questions such as "How far is the chair from the table?" from measured geometry instead of a language model's guess.

![SpatialMind start screen](docs/images/start.png)

## Results

Measured on 300 SUN RGB-D test images against real sensor depth.

| Metric | Pretrained model | With fitted depth scale |
|---|---|---|
| Object distance, median error | 0.28 m (21%) | **0.18 m (14%)** |
| Object distance, mean error | 0.48 m | **0.35 m** |
| Depth, mean absolute error | 0.68 m | **0.44 m** |
| Depth, mean relative error | 34% | **22%** |
| Depth pixels within 25% of the truth | 57% | **76%** |

The pretrained depth model reads these rooms as about 20% too deep. A single scale of 0.835, fitted on 300 separate training images, removes most of that bias, and the app applies it by default.

Object distances cover 5,927 pairs. They use annotated 2D boxes, so they measure depth and 3D reconstruction, not detection. Depth takes about 0.09 s per image on a MacBook Air.

**Still to do:** the RT-DETR training code is ready, but the model has not been trained yet.

## How It Works

1. **Depth:** Depth Anything V2 estimates the distance of every pixel in meters.
2. **Detection:** Grounding DINO finds the objects you name. A fine-tuned RT-DETR checkpoint can replace it.
3. **Segmentation:** SAM 2 outlines each object.
4. **3D reconstruction:** camera intrinsics turn pixels into a point cloud, and Open3D cleans each object's points before a 3D box is fitted.
5. **Spatial reasoning:** NumPy and SciPy compute distances, sizes and relative positions.
6. **Question answering:** a LangGraph agent uses Qwen-VL to choose a measuring tool. Code writes every measured number into the answer. Questions about color or style go to Qwen-VL and are labeled as visual judgments.

| Component | Default model or library |
|---|---|
| Metric depth | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` |
| Detection | `IDEA-Research/grounding-dino-tiny`, `PekingU/rtdetr_r18vd_coco_o365` |
| Segmentation | `facebook/sam2.1-hiera-tiny` |
| Vision-language model | `Qwen/Qwen3-VL-2B-Instruct` |
| Camera and 3D | OpenCV, Open3D |
| Agent | LangGraph |
| Interface | FastAPI, Three.js |

## Installation

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/NehaMasurkarr/SpatialMind.git
cd SpatialMind

python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,all]"
```

On macOS, Open3D also needs libusb: `brew install libusb`.

## Usage

The first run downloads the models. Apple Silicon and NVIDIA GPUs are used automatically.

```bash
# 3D web app, at http://127.0.0.1:7860
spatialmind app

# One photo from the command line
spatialmind analyze room.jpg --ask "How far is the chair from the table?"
```

In the app, a photo unfolds into a 3D point cloud. Select two objects, or ask a question, to draw a measuring line between them.

Add `--no-vlm` to skip Qwen-VL and plan questions with keyword rules, which needs much less memory.

### Camera calibration

Distances depend on the camera's focal length. SpatialMind uses a calibration file if you give one, then the photo's metadata, then a typical phone lens. To calibrate, print a checkerboard and photograph it from several angles:

```bash
spatialmind calibrate board/*.jpg --corners 9 6 --square-mm 25
spatialmind app --calibration outputs/calibration.json
```

## Data Preparation

- **SUN RGB-D** is the primary dataset, with 5,285 training and 5,050 test images in the official split.
- **NYU Depth V2** adds 1,449 images for depth evaluation. SUN RGB-D already contains these images, so they are left out of detector training.

```bash
python scripts/download_datasets.py --root data --minimum-free-gib 12
python scripts/extract_datasets.py --root data
python scripts/prepare_sun_rgbd.py --root data
python scripts/prepare_nyu_depth_v2.py --root data
python scripts/prepare_data.py --root data
```

Sources, licensing notes and file formats are in `docs/dataset-preparation.md`. Datasets stay outside Git under `data/`.

## Evaluation

```bash
python scripts/evaluate.py --dataset sun_rgbd
python scripts/evaluate.py --dataset nyu_depth_v2
```

- **Depth:** MAE (Mean Absolute Error), RMSE (Root Mean Squared Error), AbsRel (Absolute Relative error) and the share of pixels within 25% of the truth.
- **Object distance:** error between distances measured with predicted depth and with sensor depth, using the same object masks.
- **Depth scale:** one correction factor fitted on training images and tested on separate images.
- **Performance:** depth latency.

## Fine-Tuning RT-DETR

`scripts/train_rtdetr.py` trains on eight furniture classes that also exist in COCO, so the pretrained and fine-tuned models are scored on the same test images and classes. `notebooks/train_rtdetr_colab.ipynb` runs it on a free Colab GPU.

```bash
python scripts/train_rtdetr.py --epochs 10
spatialmind app --rtdetr outputs/rtdetr/best
```

## Limitations

- One photo only shows the surfaces facing the camera, so sizes cover the visible part of each object.
- Depth from a single photo is an estimate, and errors carry into every distance.
- Without calibration or photo metadata, the focal length is assumed.
- Left, right, above and behind are relative to the camera, not the room.

## Development

```bash
ruff check .
ruff format --check .
mypy src tests
pytest
```

## License

MIT License.
