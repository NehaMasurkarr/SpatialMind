# SpatialMind

SpatialMind is a research-oriented Python system for understanding indoor environments from visual input. The project targets 3D scene reconstruction, object localization, metric distance estimation, and natural-language spatial reasoning.

## Technical Objectives

- Estimate monocular or metric depth from RGB and, where available, RGB-D observations.
- Detect and segment indoor objects and architectural elements.
- Produce localized 3D scene representations from calibrated visual inputs.
- Estimate distances and infer spatial relations such as left, right, near, and above.
- Answer spatial questions grounded in reconstructed scene information.
- Provide repeatable training, evaluation, and deployment workflows.

## Implementation Status

### Implemented

- Python package structure and build configuration
- Modular namespace for depth, detection, segmentation, reconstruction, reasoning, multimodal QA, training, evaluation, and deployment
- Pytest setup, Ruff configuration, Mypy configuration, and macOS CI workflow
- Environment template and repository safeguards for credentials, datasets, and model artifacts

### Planned

- Depth-estimation models and calibration-aware preprocessing
- Object detection and instance/semantic segmentation pipelines
- Point-cloud and mesh reconstruction
- Metric spatial relation estimation
- Grounded multimodal question answering
- Training recipes, benchmark adapters, and quantitative reporting
- Model export and local/API deployment

No model weights, datasets, benchmark metrics, or implementation claims are included in this repository at this stage.

## Architecture

```text
src/spatialmind/
├── depth/               Depth estimation
├── detection/           Object detection
├── segmentation/        Semantic and instance segmentation
├── reconstruction/      3D scene reconstruction
├── spatial_reasoning/   Spatial relations and distances
├── multimodal/          Grounded visual question answering
├── training/            Training configuration and loops
├── evaluation/          Metrics and benchmark runners
└── deployment/          Export and serving interfaces
```

The package is designed around independently replaceable components behind typed interfaces. This allows the project to add classical, monocular, and learned reconstruction methods without coupling them to an application entry point.

## Technology Stack

- Python 3.11+
- NumPy and Pydantic
- PyTorch and TorchVision as planned optional model dependencies
- OpenCV as a planned visual-processing dependency
- Pytest for testing
- Ruff for linting and formatting
- Mypy for static type checking
- GitHub Actions for CI

## Setup

### Prerequisites

- macOS on Apple Silicon or Intel
- Python 3.11
- Git and GitHub CLI
- Xcode Command Line Tools for native Python package builds

### Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional components can be installed separately when implementation begins:

```bash
python -m pip install -e ".[ml]"
python -m pip install -e ".[deploy]"
```

Copy the environment template when local configuration is needed:

```bash
cp .env.example .env
```

### Development Commands

```bash
pytest
ruff check .
ruff format --check .
mypy src tests
```

## Repository Boundaries

Generated artifacts, datasets, credentials, virtual environments, model weights, outputs, and local caches must not be committed. The `.gitignore` is configured to prevent these common sources of unintended repository content.

## License

MIT License. See `LICENSE`.
