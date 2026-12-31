import pytest
from PIL import Image

from spatialmind.multimodal.agent import SpatialAgent
from spatialmind.multimodal.planner import Plan, parse_plan, rule_plan
from spatialmind.spatial_reasoning.geometry import center_distance
from spatialmind.types import Scene

LABELS = ["chair", "table", "coffee table", "sofa"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How far is the chair from the table?", Plan("distance", ("chair", "table"))),
        (
            "What is the distance between chair 2 and the sofa?",
            Plan("distance", ("chair 2", "sofa")),
        ),
        ("Distance between the two chairs?", Plan("distance", ("chair", "chair"))),
        ("How far am I from the coffee table?", Plan("distance_to_camera", ("coffee table",))),
        ("Is the sofa to the left of the table?", Plan("relation", ("sofa", "table"))),
        ("What is closest to the sofa?", Plan("nearest", ("sofa",))),
        ("How many chairs are there?", Plan("count", ("chair",))),
        ("How wide is the table?", Plan("size", ("table",))),
        ("What objects are in the room?", Plan("list_objects")),
        ("How far is the piano from the chair?", None),
        ("What color is the sofa?", None),
    ],
)
def test_rule_planner(question: str, expected: Plan | None) -> None:
    assert rule_plan(question, LABELS) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('```json\n{"tool": "size", "objects": ["sofa"]}\n```', Plan("size", ("sofa",))),
        ('{"tool": "look", "objects": []}', Plan("look")),
        ('{"tool": "distance", "objects": ["sofa"]}', None),
        ('{"tool": "delete", "objects": []}', None),
        ("It is 3 meters.", None),
    ],
)
def test_model_plans_are_validated(reply: str, expected: Plan | None) -> None:
    assert parse_plan(reply) == expected


class FakeVLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def generate(self, prompt: str, image: Image.Image | None = None) -> str:
        return self.replies.pop(0)


def test_answers_use_measured_geometry(scene: Scene) -> None:
    pytest.importorskip("langgraph")
    answer = SpatialAgent().ask(scene, "How far is chair 1 from the table?")
    assert answer.source == "geometry"
    assert answer.object_ids == ("chair 1", "table 1")
    expected = center_distance(scene.objects[0], scene.objects[1])
    assert f"{expected:.2f} m apart" in answer.text


def test_model_cannot_invent_a_number(scene: Scene) -> None:
    pytest.importorskip("langgraph")
    agent = SpatialAgent(FakeVLM("The chair is 9.99 meters away."))
    answer = agent.ask(scene, "How far is chair 1 from the table?")
    assert answer.planner == "rules"
    assert "9.99" not in answer.text
    assert "m apart center to center" in answer.text


def test_model_understands_synonyms(scene: Scene) -> None:
    pytest.importorskip("langgraph")
    agent = SpatialAgent(FakeVLM('{"tool": "distance_to_camera", "objects": ["table"]}'))
    answer = agent.ask(scene, "How far away is the desk?")
    assert (answer.planner, answer.tool) == ("qwen-vl", "distance_to_camera")
    assert answer.object_ids == ("table 1",)


def test_missing_objects_and_visual_questions(scene: Scene) -> None:
    pytest.importorskip("langgraph")
    missing = SpatialAgent(FakeVLM('{"tool": "size", "objects": ["piano"]}'))
    answer = missing.ask(scene, "How big is the piano?")
    assert answer.source == "none"
    assert "could not find piano" in answer.text

    visual = SpatialAgent(FakeVLM('{"tool": "look"}', "The chair is gray."))
    answer = visual.ask(scene, "What color is the chair?")
    assert answer.source == "visual"
    assert "not measured" in answer.text

    assert SpatialAgent().ask(scene, "What color is the chair?").source == "none"


@pytest.mark.parametrize(
    ("question", "text"),
    [
        ("How many chairs are there?", "2 matching"),
        ("Distance between the two chairs?", "Chair 1 and chair 2"),
        ("What is closest to the table?", "is chair 1"),
        ("How wide is the table?", "m wide"),
        ("Is the chair to the left of the table?", "to the left of"),
        ("What objects are in the room?", "chair 1, table 1, chair 2"),
    ],
)
def test_every_tool(scene: Scene, question: str, text: str) -> None:
    pytest.importorskip("langgraph")
    assert text in SpatialAgent().ask(scene, question).text
