# Architecture

SpatialMind separates visual perception, scene reconstruction, spatial interpretation, and delivery concerns.

## Components

- **Depth**: converts calibrated or uncalibrated observations into depth representations.
- **Detection**: identifies and localizes objects in 2D image space.
- **Segmentation**: produces pixel-level object and scene structure masks.
- **Reconstruction**: combines depth and segmentation evidence into 3D points or surfaces.
- **Spatial reasoning**: derives metric distances and qualitative relations from scene geometry.
- **Multimodal**: connects scene representations with natural-language questions and answers.
- **Training**: defines data, optimization, and experiment workflows.
- **Evaluation**: implements geometry, localization, reasoning, and answer-quality metrics.
- **Deployment**: exposes inference and export integrations.

## Data Flow

```mermaid
flowchart LR
  I[RGB or RGB-D Input] --> D[Depth Estimation]
  I --> O[Detection and Segmentation]
  D --> R[3D Reconstruction]
  O --> R
  R --> S[Spatial Reasoning]
  S --> Q[Multimodal QA]
  Q --> A[Answer and Scene Evidence]
```

## Interfaces

Each model sits behind a small protocol (`DepthEstimator`, `ObjectDetector`, `Segmenter`, `VisionLanguageModel`), so models can be swapped or replaced by fakes in tests. `SpatialPipeline` returns a `Scene`, which holds the image, metric depth, camera intrinsics and the 3D objects.

Coordinates are in meters in the camera frame: x points right, y down and z forward.

## Question Answering

```mermaid
flowchart LR
  Q[Question] --> P[Plan: Qwen-VL or rules]
  P -->|distance, size, position, count| M[Measure from geometry]
  P -->|color, material, style| L[Look at the photo]
  P -->|unclear| C[Clarify]
```

A plan from the model is accepted only if it is valid JSON naming a known tool with the right number of objects. Otherwise the keyword rules are used. Measured answers are written by code, so the model cannot change a number.
