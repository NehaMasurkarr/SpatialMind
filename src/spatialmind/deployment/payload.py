"""Convert a scene into the compact form the browser draws."""

from __future__ import annotations

import base64
import math
from itertools import pairwise
from typing import Any

import numpy as np
from scipy import ndimage

from spatialmind.multimodal.agent import Answer
from spatialmind.reconstruction.pointcloud import back_project
from spatialmind.spatial_reasoning.geometry import camera_distance
from spatialmind.types import Scene, SceneObject

MAX_SUGGESTIONS = 4


def encode(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode()


def stray_points(depth: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Mark points that sit far outside the room or smear across an object's edge."""
    low, high = np.percentile(points, (1, 97), axis=0)
    outside = np.any((points < low - 0.3) | (points > high + 0.3), axis=1)
    spread = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)
    smeared = (spread > 0.06 * np.maximum(depth, 0.1))[depth > 0]
    return np.asarray(outside | smeared)


def encode_points(scene: Scene, max_points: int = 150_000) -> dict[str, Any]:
    """Sample the image on a regular grid so the photo can unfold into the point cloud."""
    points, pixels = back_project(scene.depth, scene.intrinsics)
    if not len(points):
        return {"count": 0, "positions": "", "colors": "", "pixels": "", "stray": ""}
    stray = stray_points(scene.depth, points)
    step = max(1, math.ceil(math.sqrt(scene.depth.size / max_points)))
    grid = np.all(pixels % step == 0, axis=1)
    points, pixels, stray = points[grid], pixels[grid], stray[grid]
    return {
        "count": len(points),
        "step": step,
        "positions": encode(points.astype("<f4")),
        "colors": encode(scene.image[pixels[:, 0], pixels[:, 1]].astype(np.uint8)),
        "pixels": encode(pixels[:, ::-1].astype("<u2")),
        "stray": encode(stray.astype(np.uint8)),
    }


def describe_object(item: SceneObject) -> dict[str, Any]:
    return {
        "id": item.object_id,
        "score": round(item.score, 2),
        "distance": round(camera_distance(item), 2),
        "size": [round(float(value), 2) for value in item.size],
        "center": item.center.tolist(),
        "min": item.box_min.tolist(),
        "max": item.box_max.tolist(),
    }


def suggest_questions(scene: Scene) -> list[str]:
    """Questions that can be answered for the objects in this photo."""
    names = [item.object_id for item in scene.objects]
    questions = [f"How far is {a} from {b}?" for a, b in pairwise(names)][:2]
    if names:
        questions.append(f"How far is {names[0]} from the camera?")
        questions.append(f"How wide is {names[-1]}?")
    return questions[:MAX_SUGGESTIONS]


def describe_scene(scene: Scene, scene_id: str) -> dict[str, Any]:
    camera = scene.intrinsics
    return {
        "id": scene_id,
        "camera": camera.model_dump(),
        "lens_assumed": scene.intrinsics_source == "assumed phone lens",
        "seconds": round(sum(scene.timings.values()), 1),
        "points": encode_points(scene),
        "objects": [describe_object(item) for item in scene.objects],
        "suggestions": suggest_questions(scene),
    }


def describe_answer(scene: Scene, answer: Answer) -> dict[str, Any]:
    """Answer text plus the endpoints of the line to draw, if a distance was measured."""
    centers = {item.object_id: item.center.tolist() for item in scene.objects}
    ends = [centers[name] for name in answer.object_ids if name in centers]
    if answer.tool == "distance_to_camera" and len(ends) == 1:
        ends.insert(0, [0.0, 0.0, 0.0])
    drawn = answer.tool in ("distance", "nearest", "distance_to_camera") and len(ends) == 2
    return {
        "text": answer.text,
        "measured": answer.source == "geometry",
        "objects": list(answer.object_ids),
        "line": ends if drawn else None,
    }
