from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from spatialmind.types import SceneObject


def center_distance(first: SceneObject, second: SceneObject) -> float:
    """Distance in meters between the centers of two object boxes."""
    return float(np.linalg.norm(first.center - second.center))


def surface_gap(first: SceneObject, second: SceneObject) -> float:
    """Smallest distance in meters between the visible surfaces of two objects."""
    distances, _ = cKDTree(first.points).query(second.points)
    return float(np.min(distances))


def camera_distance(item: SceneObject) -> float:
    """Distance in meters from the camera to the object's center."""
    return float(np.linalg.norm(item.center))


def relations(first: SceneObject, second: SceneObject, margin_m: float = 0.15) -> list[str]:
    """Describe where ``first`` is relative to ``second``, as seen from the camera.

    Offsets smaller than ``margin_m`` are treated as aligned.
    """
    x, y, z = (float(value) for value in first.center - second.center)
    found: list[str] = []
    if abs(x) > margin_m:
        found.append("to the right of" if x > 0 else "to the left of")
    if abs(y) > margin_m:
        found.append("below" if y > 0 else "above")
    if abs(z) > margin_m:
        found.append("behind" if z > 0 else "in front of")
    return found or ["level with"]
