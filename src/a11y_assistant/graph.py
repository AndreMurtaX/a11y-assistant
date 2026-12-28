"""The path a question takes, from the classification to the answer."""

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from a11y_assistant.nodes import AssistantState, Nodes
from a11y_assistant.steps import Category

MAX_ATTEMPTS = 2


def after_classify(state: AssistantState) -> Literal["refuse", "retrieve"]:
    """Out of scope questions are refused. All others look for sources."""
    if state["category"] is Category.OUT_OF_SCOPE:
        return "refuse"
    return "retrieve"


def after_retrieve(state: AssistantState) -> Literal["generate", "no_source"]:
    """Without sources there is nothing to base an answer on."""
    return "generate" if state["sources"] else "no_source"


def after_judge(state: AssistantState) -> Literal["generate", "human_review", "respond"]:
    """Try again, call a person, or answer."""
    approved = state["verdict"].approved
    if not approved and state["attempts"] < MAX_ATTEMPTS:
        return "generate"
    if not approved or state["category"] is Category.SENSITIVE:
        return "human_review"
    return "respond"


def build_graph(
    nodes: Nodes, checkpointer: BaseCheckpointSaver[str]
) -> CompiledStateGraph[AssistantState, None, AssistantState, AssistantState]:
    graph = StateGraph(AssistantState)

    graph.add_node("classify", nodes.classify)
    graph.add_node("refuse", nodes.refuse)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("no_source", nodes.no_source)
    graph.add_node("generate", nodes.generate)
    graph.add_node("judge", nodes.judge)
    graph.add_node("human_review", nodes.human_review)
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", after_classify)
    graph.add_edge("refuse", END)
    graph.add_conditional_edges("retrieve", after_retrieve)
    graph.add_edge("no_source", END)
    graph.add_edge("generate", "judge")
    graph.add_conditional_edges("judge", after_judge)
    graph.add_edge("human_review", END)
    graph.add_edge("respond", END)

    return graph.compile(checkpointer=checkpointer)
