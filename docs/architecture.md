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

The exact interfaces and data contracts will be specified before model implementations are added, preventing training and deployment code from becoming coupled to a single model family.
