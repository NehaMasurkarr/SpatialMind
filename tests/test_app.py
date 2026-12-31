from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient
from test_models import fake_pipeline

from spatialmind.deployment.app import build_app
from spatialmind.multimodal.agent import SpatialAgent


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(fake_pipeline(), SpatialAgent()))


def upload(client: TestClient, content: bytes) -> Any:
    return client.post("/api/analyze", files={"photo": ("room.jpg", content)})


def photo_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), "gray").save(buffer, "JPEG")
    return buffer.getvalue()


def test_analyze_then_ask(client: TestClient) -> None:
    events = [json.loads(line) for line in upload(client, photo_bytes()).text.splitlines()]
    assert [event["step"] for event in events[:-1]] == [
        "depth",
        "detection",
        "segmentation",
        "reconstruction",
    ]
    scene = events[-1]["scene"]
    points = scene["points"]
    positions = np.frombuffer(base64.b64decode(points["positions"]), "<f4").reshape(-1, 3)
    assert len(positions) == points["count"]
    assert positions[:, 2].min() == pytest.approx(2.0)
    assert scene["lens_assumed"]
    assert scene["objects"][0]["id"] == "chair 1"

    reply = client.post(
        "/api/ask", json={"scene_id": scene["id"], "question": scene["suggestions"][0]}
    ).json()
    assert reply["measured"]
    assert reply["line"][0] == [0, 0, 0]
    assert f"{np.linalg.norm(reply['line'][1]):.2f} m" in reply["text"]


def test_problems_are_explained(client: TestClient) -> None:
    assert upload(client, b"not a photo").status_code == 415
    missing = client.post("/api/ask", json={"scene_id": "gone", "question": "How far?"})
    assert missing.status_code == 404
    assert "Analyze the photo again" in missing.json()["detail"]


def test_page_and_assets_are_served(client: TestClient) -> None:
    assert "SpatialMind" in client.get("/").text
    for name in ("app.js", "app.css", "vendor/three.bundle.min.js", "vendor/mona-sans.woff2"):
        assert client.get(f"/web/{name}").status_code == 200
