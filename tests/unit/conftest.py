from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pytest
from langchain_chroma import Chroma
from langgraph.checkpoint.base import BaseCheckpointSaver

from a11y_assistant.access import AccessLevel
from a11y_assistant.assistant import Assistant
from a11y_assistant.config import Provider
from a11y_assistant.index import build_index
from a11y_assistant.nodes import Nodes, open_checkpoints
from tests.fakes import ScriptedChatModel, WordEmbeddings, source


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    return build_index([source(AccessLevel.PUBLIC)], WordEmbeddings(), "words", tmp_path / "index")


@pytest.fixture
def checkpoints(tmp_path: Path) -> Iterator[BaseCheckpointSaver[str]]:
    with open_checkpoints(tmp_path / "checkpoints.sqlite") as saver:
        yield saver


class MakeAssistant(Protocol):
    def __call__(self, replies: list[str], verdicts: list[str]) -> Assistant: ...


@pytest.fixture
def make_assistant(
    store: Chroma, checkpoints: BaseCheckpointSaver[str], tmp_path: Path
) -> MakeAssistant:
    def make(replies: list[str], verdicts: list[str]) -> Assistant:
        nodes = Nodes(
            store, ScriptedChatModel(replies=replies), ScriptedChatModel(replies=verdicts)
        )
        return Assistant(nodes, checkpoints, tmp_path / "runs.sqlite", Provider.ANTHROPIC)

    return make
