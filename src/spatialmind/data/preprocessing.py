from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DepthConfig:
    min_depth_m: float = 0.1
    max_depth_m: float = 10.0


def validate_depth(depth_m: np.ndarray, config: DepthConfig | None = None) -> np.ndarray:
    """Validate metric depth and replace non-finite pixels with zero (invalid)."""
    config = config or DepthConfig()
    if depth_m.ndim != 2:
        raise ValueError(f"expected 2D depth map, got shape {depth_m.shape}")
    if not np.issubdtype(depth_m.dtype, np.floating):
        raise TypeError("depth map must contain floating-point metric values")

    finite = depth_m[np.isfinite(depth_m)]
    if finite.size:
        if float(finite.min()) < 0:
            raise ValueError("depth contains negative values")
        if float(finite.max()) > config.max_depth_m:
            raise ValueError(
                f"depth exceeds configured maximum: {float(finite.max())} > {config.max_depth_m}"
            )

    return cast(np.ndarray, np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0))


def decode_sun_depth(encoded: np.ndarray) -> np.ndarray:
    """Decode a SUN RGB-D depth PNG to meters.

    SUN RGB-D stores millimeters rotated left by three bits in a 16-bit integer, so
    the bits must be rotated back before dividing by 1000.
    """
    if encoded.ndim != 2:
        raise ValueError(f"expected 2D depth map, got shape {encoded.shape}")
    raw = encoded.astype(np.uint16)
    millimeters = (raw >> 3) | (raw << 13)
    return cast(np.ndarray, millimeters.astype(np.float32) / 1000.0)


def load_depth(path: Path, config: DepthConfig | None = None) -> np.ndarray:
    """Load metric depth from SUN RGB-D (.png) or prepared NYU (.npy) files.

    Pixels outside the supported range are set to zero, which marks them invalid.
    """
    config = config or DepthConfig()
    if path.suffix == ".npy":
        depth = np.load(path).astype(np.float32)
    else:
        with Image.open(path) as image:
            depth = decode_sun_depth(np.asarray(image))
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth[(depth < config.min_depth_m) | (depth > config.max_depth_m)] = 0.0
    return validate_depth(depth, config)
