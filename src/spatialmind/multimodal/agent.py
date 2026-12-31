"""LangGraph agent that answers questions from measured geometry.

The language model only picks a tool. Distances, sizes and relations are computed from
the 3D scene and written into the answer by code, so the model cannot invent a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from PIL import Image

from spatialmind.multimodal.planner import LOOK, PLANNER_PROMPT, Plan, parse_plan, rule_plan
from spatialmind.multimodal.tools import TOOLS, ObjectNotFoundError, list_objects
from spatialmind.multimodal.vlm import VisionLanguageModel
from spatialmind.types import Scene


class AgentState(TypedDict, total=False):
    question: str
    scene: Scene
    plan: Plan | None
    planner: str
    answer: str
    object_ids: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class Answer:
    text: str
    source: str
    """"geometry" when measured, "visual" when judged from the photo, else "none"."""
    tool: str | None
    planner: str
    object_ids: tuple[str, ...] = ()
    """Objects the answer was measured from."""


class SpatialAgent:
    def __init__(self, vlm: VisionLanguageModel | None = None) -> None:
        self.vlm = vlm
        self.graph = self._build()

    def ask(self, scene: Scene, question: str) -> Answer:
        state = self.graph.invoke({"scene": scene, "question": question.strip()})
        plan = state.get("plan")
        return Answer(
            state["answer"],
            state["source"],
            plan.tool if plan else None,
            state["planner"],
            state.get("object_ids", ()),
        )

    def _build(self) -> Any:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(AgentState)
        graph.add_node("make_plan", self._plan)
        graph.add_node("measure", self._measure)
        graph.add_node("look", self._look)
        graph.add_node("clarify", self._clarify)
        graph.add_edge(START, "make_plan")
        graph.add_conditional_edges("make_plan", self._route, ["measure", "look", "clarify"])
        for node in ("measure", "look", "clarify"):
            graph.add_edge(node, END)
        return graph.compile()

    def _plan(self, state: AgentState) -> AgentState:
        scene, question = state["scene"], state["question"]
        if self.vlm is not None:
            objects = ", ".join(item.object_id for item in scene.objects) or "none"
            reply = self.vlm.generate(PLANNER_PROMPT.format(objects=objects, question=question))
            plan = parse_plan(reply)
            if plan is not None:
                return {"plan": plan, "planner": "qwen-vl"}
        return {"plan": rule_plan(question, scene.labels()), "planner": "rules"}

    def _route(self, state: AgentState) -> str:
        plan = state["plan"]
        if plan is None:
            return "clarify"
        return "look" if plan.tool == LOOK else "measure"

    def _measure(self, state: AgentState) -> AgentState:
        plan, scene = state["plan"], state["scene"]
        if plan is None:
            return self._clarify(state)
        try:
            result = TOOLS[plan.tool][1](scene, *plan.objects)
        except ObjectNotFoundError as error:
            return {
                "answer": f"I could not find {error} in the photo. {list_objects(scene).text}",
                "source": "none",
            }
        return {"answer": result.text, "source": "geometry", "object_ids": result.object_ids}

    def _look(self, state: AgentState) -> AgentState:
        if self.vlm is None:
            return self._clarify(state)
        prompt = (
            "Answer in one short sentence from the photo. Do not estimate any distance or size. "
            f"Question: {state['question']}"
        )
        reply = self.vlm.generate(prompt, Image.fromarray(state["scene"].image))
        return {"answer": f"{reply} (Visual judgment, not measured.)", "source": "visual"}

    def _clarify(self, state: AgentState) -> AgentState:
        return {
            "answer": (
                "I can measure distances, sizes, positions and counts for detected objects. "
                f"{list_objects(state['scene']).text}"
            ),
            "source": "none",
        }
