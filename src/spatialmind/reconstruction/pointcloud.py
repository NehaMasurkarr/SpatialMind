from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from spatialmind.data.schema import CameraIntrinsics


def back_project(
    depth: np.ndarray, camera: CameraIntrinsics, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Lift pixels with valid depth into 3D camera coordinates.

    Returns N x 3 points in meters and the matching N x 2 (row, column) pixels.
    """
    if depth.shape != (camera.height, camera.width):
        raise ValueError(
            f"depth shape {depth.shape} does not match camera {(camera.height, camera.width)}"
        )
    valid = depth > 0
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError(f"mask shape {mask.shape} does not match depth {depth.shape}")
        valid &= mask
    rows, columns = np.nonzero(valid)
    z = depth[rows, columns].astype(np.float64)
    x = (columns + 0.5 - camera.cx) * z / camera.fx
    y = (rows + 0.5 - camera.cy) * z / camera.fy
    return np.stack([x, y, z], axis=1), np.stack([rows, columns], axis=1)


def shrink_mask(mask: np.ndarray, pixels: int = 3) -> np.ndarray:
    """Trim mask borders, where depth blends into the background.

    Thin objects that would mostly disappear keep their original mask.
    """
    eroded = np.asarray(ndimage.binary_erosion(mask, iterations=pixels), dtype=bool)
    return eroded if eroded.sum() >= 0.3 * mask.sum() else mask


def object_points(
    depth: np.ndarray,
    camera: CameraIntrinsics,
    mask: np.ndarray,
    min_points: int = 50,
    max_points: int = 4000,
) -> np.ndarray | None:
    """Build a cleaned point cloud for one object, or None if too little depth is valid."""
    import open3d as o3d

    core = depth[shrink_mask(mask) & (depth > 0)]
    if len(core) < min_points:
        return None

    # Learn the object's depth range from its core using median absolute deviation, then
    # apply it to the full mask. This drops background pixels without shrinking the object.
    median = float(np.median(core))
    spread = max(1.4826 * float(np.median(np.abs(core - median))), 0.02)
    inside = core[np.abs(core - median) <= 4 * spread]
    points, _ = back_project(
        depth, camera, mask & (depth >= inside.min()) & (depth <= inside.max())
    )

    if len(points) > max_points:
        rng = np.random.default_rng(0)
        points = points[rng.choice(len(points), max_points, replace=False)]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    cleaned = np.asarray(cloud.points).copy()
    return cleaned if len(cleaned) >= min_points // 2 else None


def bounding_box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera-aligned 3D box that ignores the most extreme 1% of points on each side."""
    return np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)


def save_scene_cloud(
    path: Path, image: np.ndarray, depth: np.ndarray, camera: CameraIntrinsics
) -> None:
    """Write the full colored scene as a PLY file for Open3D, MeshLab or Blender."""
    import open3d as o3d

    points, pixels = back_project(depth, camera)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    colors = image[pixels[:, 0], pixels[:, 1]].astype(np.float64) / 255.0
    cloud.colors = o3d.utility.Vector3dVector(colors)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(f"could not write point cloud: {path}")
