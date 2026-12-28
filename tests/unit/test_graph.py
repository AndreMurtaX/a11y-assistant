"""One test for each path through the graph."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.graph import build_graph
from a11y_assistant.index import build_index
from a11y_assistant.nodes import Nodes, Status, open_checkpoints
from tests.fakes import ScriptedChatModel, WordEmbeddings

THREAD: Any = {"configurable": {"thread_id": "t1"}}
VISITOR = User("visitor", AccessLevel.PUBLIC)

IN_SCOPE = '{"category": "in_scope"}'
SENSITIVE = '{"category": "sensitive"}'
OUT_OF_SCOPE = '{"category": "out_of_scope"}'


def verdict(*, good: bool) -> str:
    return json.dumps(
        {"faithful": good, "relevant": True, "hallucination": False, "feedback": "Cite it."}
    )


GOOD, BAD = verdict(good=True), verdict(good=False)


def source(level: AccessLevel) -> Document:
    metadata = {"title": "Guide", "section": "Intro", "source": "url", "access": level.value}
    return Document(id=level.name, page_content="captions are required", metadata=metadata)


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    return build_index([source(AccessLevel.PUBLIC)], WordEmbeddings(), "words", tmp_path / "index")


@pytest.fixture
def checkpoints(tmp_path: Path) -> Iterator[BaseCheckpointSaver[str]]:
    with open_checkpoints(tmp_path / "checkpoints.sqlite") as saver:
        yield saver


class Run:
    """Runs one question with scripted models and keeps what happened."""

    def __init__(
        self,
        store: Chroma,
        checkpoints: BaseCheckpointSaver[str],
        replies: list[str],
        verdicts: list[str],
    ) -> None:
        self.model = ScriptedChatModel(replies=replies)
        self.judge = ScriptedChatModel(replies=verdicts)
        self.graph = build_graph(Nodes(store, self.model, self.judge), checkpoints)
        self.path: list[str] = []
        self._advance({"question": "Are captions required?", "user": VISITOR})

    def resume(self, decision: dict[str, Any]) -> None:
        self._advance(Command(resume=decision))

    def _advance(self, given: Any) -> None:  # noqa: ANN401
        for step in self.graph.stream(given, THREAD, stream_mode="updates"):
            self.path.extend(step)

    @property
    def state(self) -> dict[str, Any]:
        return self.graph.get_state(THREAD).values


def test_a_good_answer_goes_straight_to_the_user(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [IN_SCOPE, "Yes [1]."], [GOOD])

    assert run.path == ["classify", "retrieve", "generate", "judge", "respond"]
    assert run.state["answer"] == "Yes [1]."
    assert run.state["status"] is Status.ANSWERED


def test_an_out_of_scope_question_is_refused(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [OUT_OF_SCOPE], [])

    assert run.path == ["classify", "refuse"]
    assert run.state["status"] is Status.OUT_OF_SCOPE


def test_without_accessible_sources_nothing_is_generated(
    tmp_path: Path, checkpoints: BaseCheckpointSaver[str]
) -> None:
    secret = [source(AccessLevel.INTERNAL)]
    store = build_index(secret, WordEmbeddings(), "words", tmp_path / "index")

    run = Run(store, checkpoints, [IN_SCOPE], [])

    assert run.path == ["classify", "retrieve", "no_source"]
    assert run.state["status"] is Status.NO_SOURCE


def test_a_rejected_answer_is_tried_again_with_the_feedback(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [IN_SCOPE, "Bad.", "Yes [1]."], [BAD, GOOD])

    assert run.path == [
        "classify",
        "retrieve",
        *["generate", "judge"] * 2,
        "respond",
    ]
    assert "Cite it." in str(run.model.prompts[-1][1].content)
    assert run.state["answer"] == "Yes [1]."


def test_two_rejections_wait_for_a_person(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [IN_SCOPE, "Bad.", "Still bad."], [BAD, BAD])

    assert run.path[-1] == "__interrupt__"
    assert run.path.count("generate") == 2
    assert "answer" not in run.state


def test_a_sensitive_question_waits_even_when_the_answer_is_good(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [SENSITIVE, "Yes [1]."], [GOOD])

    assert run.path == ["classify", "retrieve", "generate", "judge", "__interrupt__"]
    assert "answer" not in run.state


def test_a_sensitive_question_with_a_bad_answer_is_tried_again_first(
    store: Chroma, checkpoints: BaseCheckpointSaver[str]
) -> None:
    run = Run(store, checkpoints, [SENSITIVE, "Bad.", "Yes [1]."], [BAD, GOOD])

    assert run.path.count("generate") == 2
    assert run.path[-1] == "__interrupt__"


@pytest.mark.parametrize(
    ("decision", "answer", "status"),
    [
        ({"approved": True}, "Yes [1].", Status.ANSWERED),
        ({"approved": True, "answer": "Better [1]."}, "Better [1].", Status.ANSWERED),
        ({"approved": False}, None, Status.NOT_APPROVED),
    ],
)
def test_the_reviewer_decides(
    store: Chroma,
    checkpoints: BaseCheckpointSaver[str],
    decision: dict[str, Any],
    answer: str | None,
    status: Status,
) -> None:
    run = Run(store, checkpoints, [SENSITIVE, "Yes [1]."], [GOOD])
    run.resume(decision)

    assert run.state["status"] is status
    assert "Yes [1]." not in run.state["answer"] or answer == "Yes [1]."
    if answer:
        assert run.state["answer"] == answer


def test_a_paused_question_survives_a_restart(store: Chroma, tmp_path: Path) -> None:
    file = tmp_path / "restart.sqlite"
    with open_checkpoints(file) as saver:
        Run(store, saver, [SENSITIVE, "Yes [1]."], [GOOD])

    # A new connection and new models with no replies: nothing may be generated again.
    with open_checkpoints(file) as saver:
        nodes = Nodes(store, ScriptedChatModel(replies=[]), ScriptedChatModel(replies=[]))
        graph = build_graph(nodes, saver)
        state = graph.invoke(Command(resume={"approved": True}), THREAD)

    assert state["answer"] == "Yes [1]."
    assert state["user"] == VISITOR
