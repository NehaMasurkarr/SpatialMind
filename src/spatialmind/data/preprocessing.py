from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np


@dataclass(frozen=True)
class DepthConfig:
    min_depth_m: float = 0.1
    max_depth_m: float = 10.0


def validate_depth(depth_m: np.ndarray, config: DepthConfig | None = None) -> np.ndarray:
    """Validate and clamp metric depth values to supported evaluation ranges."""
    config = config or DepthConfig()
    if depth_m.ndim != 2:
        raise ValueError(f"expected 2D depth map, got shape {depth_m.shape}")
    if not np.issubdtype(depth_m.dtype, np.floating):
        raise TypeError("depth map must contain floating-point metric values")

    finite = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    if finite.size:
        if float(finite.min()) < 0:
            raise ValueError("depth contains negative values")
        if float(finite.max()) > config.max_depth_m:
            raise ValueError(
                f"depth exceeds configured maximum: {float(finite.max())} > {config.max_depth_m}"
            )

    return cast(
        np.ndarray, np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
    )
