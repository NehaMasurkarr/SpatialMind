"""Interactive and annotated views of a reconstructed scene."""

from __future__ import annotations

import colorsys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatialmind.reconstruction.pointcloud import back_project
from spatialmind.types import Scene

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


def plot_scene(scene: Scene, max_points: int = 25000) -> Any:
    """Interactive 3D point cloud with a labeled box around each object."""
    import plotly.graph_objects as go

    points, pixels = back_project(scene.depth, scene.intrinsics)
    if len(points) > max_points:
        chosen = np.random.default_rng(0).choice(len(points), max_points, replace=False)
        points, pixels = points[chosen], pixels[chosen]
    colors = scene.image[pixels[:, 0], pixels[:, 1]]
    figure = go.Figure(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 2],
            z=-points[:, 1],
            mode="markers",
            marker={"size": 1.5, "color": [f"rgb({r},{g},{b})" for r, g, b in colors]},
            hoverinfo="skip",
            name="scene",
        )
    )
    for index, item in enumerate(scene.objects):
        low, high = item.box_min, item.box_max
        corners = np.array(
            [
                [(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]
                for i in (0, 1)
                for j in (0, 1)
                for k in (0, 1)
            ]
        )[list(_BOX_PATH)]
        figure.add_trace(
            go.Scatter3d(
                x=corners[:, 0],
                y=corners[:, 2],
                z=-corners[:, 1],
                mode="lines",
                line={"color": "rgb({},{},{})".format(*object_color(index)), "width": 5},
                name=item.object_id,
            )
        )
    figure.update_layout(
        scene={
            "aspectmode": "data",
            "xaxis_title": "right (m)",
            "yaxis_title": "forward (m)",
            "zaxis_title": "up (m)",
            "camera": {"eye": {"x": 0.2, "y": -1.8, "z": 0.7}},
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    return figure
