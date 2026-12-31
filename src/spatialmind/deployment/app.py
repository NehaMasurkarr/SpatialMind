"""Local web app: upload a room photo, explore it in 3D and measure it."""

from __future__ import annotations

import io
import json
import logging
import queue
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.deployment.payload import describe_answer, describe_scene
from spatialmind.detection.detectors import DEFAULT_LABELS, parse_labels
from spatialmind.multimodal.agent import SpatialAgent
from spatialmind.pipeline import SpatialPipeline
from spatialmind.types import Scene

logger = logging.getLogger(__name__)

WEB_ROOT = Path(__file__).parent / "web"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_SCENES = 5


class Question(BaseModel):
    scene_id: str
    question: str = Field(min_length=1, max_length=500)


def build_app(
    pipeline: SpatialPipeline,
    agent: SpatialAgent,
    intrinsics: CameraIntrinsics | None = None,
    distortion: Sequence[float] = (),
) -> FastAPI:
    app = FastAPI(title="SpatialMind")
    scenes: OrderedDict[str, Scene] = OrderedDict()
    model_lock = threading.Lock()  # One photo or question at a time keeps memory use low.

    def analyze_events(photo: Image.Image, labels: list[str]) -> Iterator[str]:
        """Yield one JSON line per pipeline step, then the finished scene or an error."""
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def work() -> None:
            try:
                with model_lock:
                    scene = pipeline.run(
                        photo,
                        labels,
                        intrinsics,
                        distortion,
                        lambda name: events.put({"step": name}),
                    )
                scene_id = uuid.uuid4().hex
                scenes[scene_id] = scene
                while len(scenes) > MAX_SCENES:
                    scenes.popitem(last=False)
                events.put({"scene": describe_scene(scene, scene_id)})
            except Exception as error:
                logger.exception("Analysis failed")
                events.put({"error": f"{type(error).__name__}: {error}"})
            finally:
                events.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    @app.post("/api/analyze")
    def analyze(
        photo: Annotated[UploadFile, File()], labels: Annotated[str, Form()] = ""
    ) -> StreamingResponse:
        content = photo.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "This photo is larger than 30 MB. Use a smaller one.")
        try:
            image = Image.open(io.BytesIO(content))
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(
                415, "This file can't be opened as a photo. Use a JPG or PNG."
            ) from error
        chosen = parse_labels(labels) or list(DEFAULT_LABELS)
        return StreamingResponse(analyze_events(image, chosen), media_type="application/x-ndjson")

    @app.post("/api/ask")
    def ask(request: Question) -> dict[str, Any]:
        scene = scenes.get(request.scene_id)
        if scene is None:
            raise HTTPException(404, "This room is no longer loaded. Analyze the photo again.")
        with model_lock:
            answer = agent.ask(scene, request.question)
        return describe_answer(scene, answer)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_ROOT / "index.html")

    app.mount("/web", StaticFiles(directory=WEB_ROOT), name="web")
    return app


def launch(
    pipeline: SpatialPipeline, agent: SpatialAgent, calibration: Path | None, port: int = 7860
) -> None:
    import uvicorn

    from spatialmind.reconstruction.camera import load_calibration

    intrinsics, distortion = load_calibration(calibration) if calibration else (None, [])
    app = build_app(pipeline, agent, intrinsics, distortion)
    print(f"\nSpatialMind is ready: http://127.0.0.1:{port}  (Ctrl + C to stop)\n")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
