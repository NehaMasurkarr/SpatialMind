from __future__ import annotations

from pathlib import Path

import numpy as np

from spatialmind.data.schema import SceneSample


def save_rgb_depth_overlay(
    sample: SceneSample, rgb: np.ndarray, depth: np.ndarray, output: Path
) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for visualization") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB - {sample.sample_id}")
    axes[0].axis("off")

    image = axes[1].imshow(depth, cmap="magma", vmin=0)
    axes[1].set_title("Metric depth (meters)")
    axes[1].axis("off")
    figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)

    for box in sample.boxes_2d:
        width = box.xmax - box.xmin
        height = box.ymax - box.ymin
        axes[0].add_patch(
            Rectangle(
                (box.xmin, box.ymin),
                width,
                height,
                fill=False,
                edgecolor="lime",
                linewidth=1.5,
            )
        )
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
