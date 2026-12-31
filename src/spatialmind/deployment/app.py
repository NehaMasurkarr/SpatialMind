"""Gradio demo: upload a room photo, explore it in 3D and ask questions."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from html import escape
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image

from spatialmind.data.schema import CameraIntrinsics
from spatialmind.deployment import style
from spatialmind.detection.detectors import DEFAULT_LABELS, parse_labels
from spatialmind.multimodal.agent import SpatialAgent
from spatialmind.pipeline import SpatialPipeline
from spatialmind.spatial_reasoning.geometry import camera_distance
from spatialmind.types import Scene
from spatialmind.visualization import draw_depth, draw_objects, measured_line, plot_scene

logger = logging.getLogger(__name__)

HEADERS = ["Object", "Confidence", "From camera (m)", "Width (m)", "Height (m)", "Depth (m)"]
COMMON_LABELS = ["chair", "table", "sofa", "bed", "desk", "lamp", "cabinet", "monitor"]
STEPS = {
    "depth": (0.1, "Estimating depth"),
    "detection": (0.35, "Finding objects"),
    "segmentation": (0.65, "Outlining objects"),
    "reconstruction": (0.9, "Building the 3D scene"),
}
MAX_SUGGESTIONS = 4

MASTHEAD = "<h1>SpatialMind</h1><p>Measure a room from a single photo.</p>"
WAITING = (
    "<div><h2>Your room will appear here in 3D</h2>"
    "<p>Add a photo and choose the objects to find. You can then ask how far apart "
    "they are.</p></div>"
)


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
    count = len(scene.objects)
    text = f"Found {count} object{'' if count == 1 else 's'} in {seconds:.1f} s."
    if not scene.objects:
        text += " Choose other objects to find, or try a clearer photo."
    if scene.intrinsics_source == "assumed phone lens":
        text += " This photo has no lens information, so distances use a typical phone lens."
    return text


def suggest_questions(scene: Scene) -> list[str]:
    """Questions that can be answered for the objects in this photo."""
    names = [item.object_id for item in scene.objects]
    questions = [f"How far is {a} from {b}?" for a, b in pairwise(names)]
    questions = questions[:2]
    if names:
        questions += [
            f"How far is {names[0]} from the camera?",
            f"How wide is {names[-1]}?",
        ]
    return questions[:MAX_SUGGESTIONS]


def render_table(scene: Scene) -> str:
    if not scene.objects:
        return ""
    head = "".join(f"<th>{escape(name)}</th>" for name in HEADERS)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in object_rows(scene)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_answer(question: str, text: str, measured: bool) -> str:
    kind = "reading" if measured else "reading unmeasured"
    return f'<div class="{kind}"><span class="asked">{escape(question)}</span>{escape(text)}</div>'


def build_app(
    pipeline: SpatialPipeline,
    agent: SpatialAgent,
    intrinsics: CameraIntrinsics | None = None,
    distortion: Sequence[float] = (),
) -> Any:
    import gradio as gr

    def analyze(
        path: str | None,
        chosen: list[str],
        progress: Any = gr.Progress(),  # noqa: B008
    ) -> list[Any]:
        if not path:
            raise gr.Error("Add a room photo first.")
        labels = parse_labels(",".join(chosen or [])) or list(DEFAULT_LABELS)
        try:
            with Image.open(path) as photo:
                scene = pipeline.run(
                    photo,
                    labels,
                    intrinsics,
                    distortion,
                    lambda name: progress(STEPS[name][0], desc=STEPS[name][1]),
                )
        except Exception as error:
            # Show the cause in the browser; the full traceback still goes to the terminal.
            logger.exception("Analysis failed")
            raise gr.Error(f"{type(error).__name__}: {error}", duration=None) from error
        questions = suggest_questions(scene)
        found = bool(scene.objects)
        return [
            scene,
            gr.update(visible=False),
            gr.update(value=plot_scene(scene), visible=True),
            draw_objects(scene),
            draw_depth(scene),
            summarize(scene),
            render_table(scene),
            "",
            gr.update(value="", interactive=found, placeholder="Ask about these objects"),
            *(
                gr.update(value=questions[i], visible=True)
                if i < len(questions)
                else gr.update(visible=False)
                for i in range(MAX_SUGGESTIONS)
            ),
        ]

    def ask(scene: Scene | None, question: str) -> tuple[Any, str]:
        if scene is None or not question.strip():
            return gr.skip(), ""
        answer = agent.ask(scene, question)
        line = None
        if answer.tool in ("distance", "nearest", "distance_to_camera"):
            line = measured_line(scene, answer.object_ids, answer.tool == "distance_to_camera")
        return plot_scene(scene, line), render_answer(
            question, answer.text, answer.source == "geometry"
        )

    with gr.Blocks(title="SpatialMind", fill_width=True) as app:
        state = gr.State(None)
        gr.HTML(MASTHEAD, elem_id="masthead", padding=False)
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=1, min_width=300, elem_id="controls"):
                photo = gr.Image(
                    type="filepath",
                    label="Room photo",
                    show_label=False,
                    sources=["upload"],
                    height=260,
                    elem_id="photo",
                )
                objects = gr.Dropdown(
                    list(DEFAULT_LABELS),
                    value=COMMON_LABELS,
                    multiselect=True,
                    allow_custom_value=True,
                    label="Objects to find",
                    elem_id="objects",
                )
                run = gr.Button("Analyze photo", variant="primary", elem_id="analyze")
                status = gr.Markdown(elem_id="status")
            with gr.Column(scale=3, min_width=320, elem_id="viewer"):
                with gr.Tab("3D scene"):
                    waiting = gr.HTML(WAITING, elem_id="waiting")
                    plot = gr.Plot(show_label=False, visible=False, elem_id="scene")
                with gr.Tab("Outlined photo"):
                    outlines = gr.Image(show_label=False, interactive=False, elem_id="outlines")
                with gr.Tab("Depth"):
                    depth = gr.Image(show_label=False, interactive=False, elem_id="depth")
                answer = gr.HTML(elem_id="answer", padding=False)
                with gr.Row(elem_id="ask-row"):
                    question = gr.Textbox(
                        label="Question",
                        placeholder="Analyze a photo to start asking",
                        interactive=False,
                        submit_btn="Ask",
                        elem_id="question",
                    )
                with gr.Row(elem_id="suggestions"):
                    suggestions = [
                        gr.Button(visible=False, size="sm") for _ in range(MAX_SUGGESTIONS)
                    ]
                table = gr.HTML(elem_id="table", padding=False)

        run.click(
            analyze,
            [photo, objects],
            [state, waiting, plot, outlines, depth, status, table, answer, question, *suggestions],
            show_progress_on=status,
        )
        question.submit(ask, [state, question], [plot, answer], show_progress_on=answer)
        for button in suggestions:
            button.click(ask, [state, button], [plot, answer], show_progress_on=answer)
    return app


def launch(pipeline: SpatialPipeline, agent: SpatialAgent, calibration: Path | None) -> None:
    from spatialmind.reconstruction.camera import load_calibration

    intrinsics, distortion = load_calibration(calibration) if calibration else (None, [])
    build_app(pipeline, agent, intrinsics, distortion).queue(default_concurrency_limit=1).launch(
        theme=style.theme(), css=style.css(), js=style.FORCE_LIGHT
    )
