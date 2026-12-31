"""Annotated images of a reconstructed scene."""

from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatialmind.types import Scene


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
