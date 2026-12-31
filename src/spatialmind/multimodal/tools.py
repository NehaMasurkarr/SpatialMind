"""Measurement tools the agent can call. Every number in an answer is computed here."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

from spatialmind.spatial_reasoning.geometry import (
    camera_distance,
    center_distance,
    relations,
    surface_gap,
)
from spatialmind.types import Scene, SceneObject


@dataclass(frozen=True)
class Measurement:
    text: str
    object_ids: tuple[str, ...] = ()


class ObjectNotFoundError(LookupError):
    """Raised when a question mentions an object that was not detected."""


def resolve(scene: Scene, name: str) -> list[SceneObject]:
    """Find objects by id ("chair 2") or by label ("chair", "chairs")."""
    wanted = " ".join(re.sub(r"[_#]", " ", name.lower()).split())
    exact = [item for item in scene.objects if item.object_id == wanted]
    if exact:
        return exact
    for candidate in (wanted, re.sub(r"s$", "", wanted), re.sub(r"(es)$", "", wanted)):
        matches = [item for item in scene.objects if item.label == candidate]
        if matches:
            return matches
    raise ObjectNotFoundError(name)


def _nearest(items: Sequence[SceneObject]) -> SceneObject:
    return min(items, key=camera_distance)


def _note(items: Sequence[SceneObject], chosen: SceneObject) -> str:
    if len(items) == 1:
        return ""
    return f" I found {len(items)} matching {chosen.label} objects and used {chosen.object_id}."


def _pair(scene: Scene, first: str, second: str) -> tuple[SceneObject, SceneObject, str]:
    left, right = resolve(scene, first), resolve(scene, second)
    pairs = [(a, b) for a, b in product(left, right) if a.object_id != b.object_id]
    if not pairs:
        raise ObjectNotFoundError(f"a second {second}")
    a, b = min(pairs, key=lambda pair: center_distance(*pair))
    if left == right:
        return a, b, f" This is the closest pair out of {len(left)}." if len(left) > 2 else ""
    return a, b, _note(left, a) + _note(right, b)


def distance(scene: Scene, first: str, second: str) -> Measurement:
    a, b, note = _pair(scene, first, second)
    return Measurement(
        f"{a.object_id.capitalize()} and {b.object_id} are about "
        f"{center_distance(a, b):.2f} m apart center to center, "
        f"with a {surface_gap(a, b):.2f} m gap between visible surfaces.{note}",
        (a.object_id, b.object_id),
    )


def distance_to_camera(scene: Scene, name: str) -> Measurement:
    items = resolve(scene, name)
    item = _nearest(items)
    return Measurement(
        f"{item.object_id.capitalize()} is about {camera_distance(item):.2f} m from the camera."
        f"{_note(items, item)}",
        (item.object_id,),
    )


def size(scene: Scene, name: str) -> Measurement:
    items = resolve(scene, name)
    item = _nearest(items)
    width, height, depth = item.size
    return Measurement(
        f"The visible part of {item.object_id} is about {width:.2f} m wide, "
        f"{height:.2f} m high and {depth:.2f} m deep.{_note(items, item)}",
        (item.object_id,),
    )


def relation(scene: Scene, first: str, second: str) -> Measurement:
    a, b, note = _pair(scene, first, second)
    return Measurement(
        f"From the camera's view, {a.object_id} is {', '.join(relations(a, b))} "
        f"{b.object_id}.{note}",
        (a.object_id, b.object_id),
    )


def nearest(scene: Scene, name: str) -> Measurement:
    items = resolve(scene, name)
    item = _nearest(items)
    others = [other for other in scene.objects if other.object_id != item.object_id]
    if not others:
        raise ObjectNotFoundError("any other object")
    other = min(others, key=lambda candidate: center_distance(item, candidate))
    return Measurement(
        f"The closest object to {item.object_id} is {other.object_id}, about "
        f"{center_distance(item, other):.2f} m away center to center.{_note(items, item)}",
        (item.object_id, other.object_id),
    )


def count(scene: Scene, name: str) -> Measurement:
    try:
        total = len(resolve(scene, name))
    except ObjectNotFoundError:
        total = 0
    return Measurement(f"I detected {total} matching '{name}'.")


def list_objects(scene: Scene) -> Measurement:
    if not scene.objects:
        return Measurement("I did not detect any objects.")
    names = ", ".join(item.object_id for item in scene.objects)
    return Measurement(f"I detected: {names}.")


TOOLS: dict[str, tuple[int, Callable[..., Measurement]]] = {
    "distance": (2, distance),
    "distance_to_camera": (1, distance_to_camera),
    "size": (1, size),
    "relation": (2, relation),
    "nearest": (1, nearest),
    "count": (1, count),
    "list_objects": (0, list_objects),
}
