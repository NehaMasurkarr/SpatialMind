"""Interactive and annotated views of a reconstructed scene."""

from __future__ import annotations

import colorsys
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatialmind.reconstruction.pointcloud import back_project
from spatialmind.types import Scene

SCENE_COLOR = "#12343B"
MEASURE_COLOR = "#F7C600"

_BOX_PATH = (0, 1, 3, 2, 0, 4, 5, 7, 6, 4, 5, 1, 3, 7, 6, 2)


def object_color(index: int) -> tuple[int, int, int]:
    red, green, blue = colorsys.hsv_to_rgb((index * 0.618) % 1.0, 0.75, 0.95)
    return int(red * 255), int(green * 255), int(blue * 255)


def draw_objects(scene: Scene) -> Image.Image:
    """Photo with object masks, boxes and ids."""
    canvas = scene.image.astype(np.float32).copy()
    for index, item in enumerate(scene.objects):
        canvas[item.mask] = 0.6 * canvas[item.mask] + 0.4 * np.array(object_color(index))
    image = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, image.width // 50))
    for index, item in enumerate(scene.objects):
        draw.rectangle(item.box_2d, outline=object_color(index), width=3)
        corner = (max(item.box_2d[0], 0) + 4, max(item.box_2d[1], 0) + 4)
        bounds = draw.textbbox(corner, item.object_id, font=font)
        draw.rectangle((bounds[0] - 3, bounds[1] - 3, bounds[2] + 3, bounds[3] + 3), fill="black")
        draw.text(corner, item.object_id, fill="white", font=font)
    return image


def draw_depth(scene: Scene) -> Image.Image:
    """Depth map colored from near (bright) to far (dark)."""
    from matplotlib import colormaps

    valid = scene.depth[scene.depth > 0]
    near, far = np.percentile(valid, (2, 98)) if valid.size else (0.0, 1.0)
    scaled = np.clip((scene.depth - near) / max(float(far - near), 1e-6), 0, 1)
    return Image.fromarray((colormaps["magma"](1 - scaled)[..., :3] * 255).astype(np.uint8))


def measured_line(scene: Scene, object_ids: Sequence[str], to_camera: bool = False) -> Any:
    """Endpoints of a measurement: two object centers, or the camera and one object."""
    centers = {item.object_id: item.center for item in scene.objects}
    ends = [centers[name] for name in object_ids if name in centers]
    if to_camera and len(ends) == 1:
        ends.insert(0, np.zeros(3))
    return np.stack(ends) if len(ends) == 2 else None


def _view_limits(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Range that frames the room and ignores stray far-away points."""
    low, high = np.percentile(points, (1, 97), axis=0)
    return low, high


def plot_scene(scene: Scene, line: np.ndarray | None = None, max_points: int = 45000) -> Any:
    """Interactive 3D point cloud with labeled boxes and an optional measuring line.

    The room is dimmed while a line is shown, so the measurement stands out.
    """
    import plotly.graph_objects as go

    def to_plot(points: np.ndarray) -> np.ndarray:
        # Camera coordinates point down and forward; the plot points up and away.
        return np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)

    def trace(points: np.ndarray, **style: Any) -> Any:
        x, y, z = to_plot(points).T
        return go.Scatter3d(x=x, y=y, z=z, hoverinfo="skip", **style)

    def label(point: np.ndarray, text: str, **style: Any) -> dict[str, Any]:
        x, y, z = to_plot(point[None])[0]
        return {"x": x, "y": y, "z": z, "text": text, "showarrow": False, "borderpad": 4, **style}

    figure = go.Figure()
    points, pixels = back_project(scene.depth, scene.intrinsics)
    axes: dict[str, Any] = {name: {"visible": False} for name in ("xaxis", "yaxis", "zaxis")}
    if len(points):
        low, high = _view_limits(points)
        inside = np.all((points >= low - 0.15) & (points <= high + 0.15), axis=1)
        points, pixels = points[inside], pixels[inside]
        if len(points) > max_points:
            chosen = np.random.default_rng(0).choice(len(points), max_points, replace=False)
            points, pixels = points[chosen], pixels[chosen]
        colors = scene.image[pixels[:, 0], pixels[:, 1]]
        figure.add_trace(
            trace(
                points,
                mode="markers",
                marker={"size": 2.4, "color": [f"rgb({r},{g},{b})" for r, g, b in colors]},
                opacity=1.0 if line is None else 0.3,
            )
        )
        framed = to_plot(points)
        for index, name in enumerate(axes):
            axes[name]["range"] = [
                float(framed[:, index].min()) - 0.05,
                float(framed[:, index].max()) + 0.05,
            ]

    annotations = []
    for index, item in enumerate(scene.objects):
        corners = np.array(
            [
                [(item.box_min, item.box_max)[i][0], (item.box_min, item.box_max)[j][1], depth]
                for i in (0, 1)
                for j in (0, 1)
                for depth in (item.box_min[2], item.box_max[2])
            ]
        )[list(_BOX_PATH)]
        color = "rgb({},{},{})".format(*object_color(index))
        figure.add_trace(
            trace(corners, mode="lines", line={"color": color, "width": 3}, opacity=0.75)
        )
        top = np.array([item.center[0], item.box_min[1], item.center[2]])
        annotations.append(
            label(top, item.object_id, font={"color": "white", "size": 14}, bgcolor=SCENE_COLOR)
        )
    if line is not None:
        length = float(np.linalg.norm(line[0] - line[1]))
        figure.add_trace(
            trace(
                line,
                mode="lines+markers",
                line={"color": MEASURE_COLOR, "width": 14},
                marker={"color": MEASURE_COLOR, "size": 7},
            )
        )
        annotations.append(
            label(
                line.mean(axis=0),
                f"<b>{length:.2f} m</b>",
                font={"color": SCENE_COLOR, "size": 20},
                bgcolor=MEASURE_COLOR,
            )
        )
    figure.update_layout(
        scene={
            **axes,
            "aspectmode": "data",
            "annotations": annotations,
            "camera": {
                "eye": {"x": 0.0, "y": -1.45, "z": 0.65},
                "center": {"x": 0.0, "y": 0.0, "z": -0.12},
            },
        },
        height=560,
        showlegend=False,
        paper_bgcolor=SCENE_COLOR,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        uirevision="scene",
    )
    return figure
