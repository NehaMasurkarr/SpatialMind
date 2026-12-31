"""Gradio demo: upload a room photo, explore it in 3D and ask questions."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.detection.detectors import DEFAULT_LABELS, parse_labels
from spatialmind.multimodal.agent import SpatialAgent
from spatialmind.pipeline import SpatialPipeline
from spatialmind.spatial_reasoning.geometry import camera_distance
from spatialmind.types import Scene
from spatialmind.visualization import draw_depth, draw_objects, plot_scene

logger = logging.getLogger(__name__)

HEADERS = ["Object", "Confidence", "From camera (m)", "Width (m)", "Height (m)", "Depth (m)"]


def object_rows(scene: Scene) -> list[list[str]]:
    return [
        [
            item.object_id,
            f"{item.score:.2f}",
            f"{camera_distance(item):.2f}",
            *(f"{value:.2f}" for value in item.size),
        ]
        for item in scene.objects
    ]


def summarize(scene: Scene) -> str:
    seconds = sum(scene.timings.values())
    text = f"Found {len(scene.objects)} objects in {seconds:.1f} s."
    if not scene.objects:
        text += " Check the names under 'Objects to find' and try again."
    if scene.intrinsics_source == "assumed phone lens":
        text += " This photo has no lens information, so distances use a typical phone lens."
    return text


def build_app(
    pipeline: SpatialPipeline,
    agent: SpatialAgent,
    intrinsics: CameraIntrinsics | None = None,
    distortion: Sequence[float] = (),
) -> Any:
    import gradio as gr

    def analyze(path: str | None, vocabulary: str) -> tuple[Any, ...]:
        if not path:
            raise gr.Error("Upload a photo first.")
        if "?" in vocabulary:
            raise gr.Error(
                "'Objects to find' needs object names, such as: chair, table, sofa. "
                "Type your question in the Question box after the analysis."
            )
        labels = parse_labels(vocabulary) or list(DEFAULT_LABELS)
        try:
            with Image.open(path) as photo:
                scene = pipeline.run(photo, labels, intrinsics, distortion)
        except Exception as error:
            # Show the cause in the browser; the full traceback still goes to the terminal.
            logger.exception("Analysis failed")
            raise gr.Error(f"{type(error).__name__}: {error}", duration=None) from error
        return (
            scene,
            draw_objects(scene),
            draw_depth(scene),
            plot_scene(scene),
            object_rows(scene),
            summarize(scene),
        )

    def ask(scene: Scene | None, question: str) -> str:
        if scene is None:
            return "Analyze a photo first."
        if not question.strip():
            return "Type a question first."
        return agent.ask(scene, question).text

    with gr.Blocks(title="SpatialMind") as app:
        gr.Markdown(
            "# SpatialMind\nUpload a room photo to rebuild it in 3D, then ask about distances."
        )
        state = gr.State(None)
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="filepath", label="Room photo", sources=["upload"])
                vocabulary = gr.Textbox(
                    ", ".join(DEFAULT_LABELS),
                    label="Objects to find (names, separated by commas)",
                    lines=2,
                )
                run = gr.Button("Analyze", variant="primary")
                status = gr.Markdown()
            with gr.Column():
                with gr.Tab("3D scene"):
                    plot = gr.Plot(show_label=False)
                with gr.Tab("Objects"):
                    annotated = gr.Image(show_label=False)
                with gr.Tab("Depth"):
                    depth = gr.Image(show_label=False)
        question = gr.Textbox(
            label="Question (ask after analyzing)",
            placeholder="How far is the chair from the table?",
            submit_btn=True,
        )
        answer = gr.Textbox(label="Answer", interactive=False)
        table = gr.Dataframe(headers=HEADERS, label="Measurements", interactive=False)
        run.click(
            analyze, [photo, vocabulary], [state, annotated, depth, plot, table, status]
        ).then(lambda: "", outputs=answer)
        question.submit(ask, [state, question], answer)
    return app


def launch(pipeline: SpatialPipeline, agent: SpatialAgent, calibration: Path | None) -> None:
    from spatialmind.reconstruction.camera import load_calibration

    intrinsics, distortion = load_calibration(calibration) if calibration else (None, [])
    build_app(pipeline, agent, intrinsics, distortion).queue(default_concurrency_limit=1).launch()
