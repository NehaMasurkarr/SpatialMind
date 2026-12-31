"""Turn a question into a tool call."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from spatialmind.multimodal.tools import TOOLS

LOOK = "look"


@dataclass(frozen=True)
class Plan:
    tool: str
    objects: tuple[str, ...] = ()


PLANNER_PROMPT = """You route questions about a photo to one tool. Do not answer the question.

Tools:
- distance: how far apart two objects are (2 objects)
- distance_to_camera: how far one object is from the camera or viewer (1 object)
- size: width, height or depth of one object (1 object)
- relation: left/right, above/below, in front/behind (2 objects)
- nearest: which object is closest to one object (1 object)
- count: how many of one kind (1 object)
- list_objects: what is in the room (0 objects)
- look: anything about color, material, style or activity (0 objects)

Detected objects: {objects}

Question: {question}

Reply with JSON only, for example {{"tool": "distance", "objects": ["chair 1", "table"]}}"""


def parse_plan(text: str) -> Plan | None:
    """Read a model reply, returning None unless it is a valid tool call."""
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    tool, objects = payload.get("tool"), payload.get("objects") or []
    if not isinstance(objects, list) or not all(isinstance(item, str) for item in objects):
        return None
    if tool == LOOK:
        return Plan(LOOK)
    if tool not in TOOLS or len(objects) != TOOLS[tool][0]:
        return None
    return Plan(str(tool), tuple(objects))


def find_mentions(question: str, labels: Sequence[str]) -> list[str]:
    """List known objects in the order the question mentions them."""
    text = question.lower().replace("_", " ")
    found: list[tuple[int, str]] = []
    # Longer labels first, and blank out matches, so "coffee table" is not also "table".
    for label in sorted(set(labels), key=len, reverse=True):
        pattern = re.compile(rf"\b{re.escape(label)}(?:e?s)?(?:\s+(\d+))?\b")
        for match in pattern.finditer(text):
            name = f"{label} {match.group(1)}" if match.group(1) else label
            found.append((match.start(), name))
        text = pattern.sub(lambda match: " " * len(match.group()), text)
    return [name for _, name in sorted(found)]


def rule_plan(question: str, labels: Sequence[str]) -> Plan | None:
    """Keyword planner used without a language model, or when its plan is invalid."""
    text = question.lower()
    mentions = find_mentions(question, labels)

    def has(pattern: str) -> bool:
        return re.search(pattern, text) is not None

    if has(r"\bhow many\b|\bcount\b|\bnumber of\b") and mentions:
        return Plan("count", (mentions[0],))
    if has(r"\b(left|right|above|below|under|behind|in front|on top)\b|\bwhere\b"):
        if len(mentions) >= 2:
            return Plan("relation", (mentions[0], mentions[1]))
    if has(r"\b(closest|nearest)\b") and len(mentions) == 1 and not has(r"\b(me|camera)\b"):
        return Plan("nearest", (mentions[0],))
    if has(r"\b(far|distance|apart|between|gap|close|meters?|metres?|away|near)\b"):
        if len(mentions) >= 2:
            return Plan("distance", (mentions[0], mentions[1]))
        if len(mentions) == 1:
            if has(r"\bbetween\b") and has(rf"\b{re.escape(mentions[0])}s\b"):
                return Plan("distance", (mentions[0], mentions[0]))
            # A second object may have been named but not detected; do not guess.
            if has(r"\b(me|i|camera|viewer|you|here)\b"):
                return Plan("distance_to_camera", (mentions[0],))
        return None
    if has(r"\b(big|large|small|size|wide|width|tall|high|height|deep|dimensions?|long)\b"):
        return Plan("size", (mentions[0],)) if mentions else None
    if has(r"\b(what|which|list)\b.*\b(objects?|things?|items?|in the (room|photo|scene))\b"):
        return Plan("list_objects")
    return None
