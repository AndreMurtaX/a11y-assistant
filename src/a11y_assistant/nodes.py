"""The nodes of the graph. Each one reads the state and returns what it changes."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from sqlite3 import connect
from typing import NotRequired, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.judge import Verdict, judge
from a11y_assistant.retriever import retrieve
from a11y_assistant.steps import Category, classify, generate

OUT_OF_SCOPE = (
    "I can only answer questions about digital accessibility.\n"
    "Só posso responder perguntas sobre acessibilidade digital."
)
NO_SOURCE = (
    "I have no source available to answer this question.\n"
    "Não tenho uma fonte disponível para responder a esta pergunta."
)
NOT_APPROVED = (
    "I could not give a reliable answer to this question.\n"
    "Não consegui dar uma resposta confiável a esta pergunta."
)


class Status(StrEnum):
    ANSWERED = "answered"
    OUT_OF_SCOPE = "out_of_scope"
    NO_SOURCE = "no_source"
    NOT_APPROVED = "not_approved"
    # The two below describe a run that did not reach an answer. No node sets them.
    PENDING_REVIEW = "pending_review"
    FAILED = "failed"


class AssistantState(TypedDict):
    question: str
    user: User
    category: NotRequired[Category]
    translation: NotRequired[str]
    sources: NotRequired[list[Document]]
    # Unchecked text. Only `answer` may be shown to the user.
    draft: NotRequired[str]
    attempts: NotRequired[int]
    verdict: NotRequired[Verdict]
    answer: NotRequired[str]
    status: NotRequired[Status]


class Update(TypedDict, total=False):
    """What a node may return: any part of the state, except who is asking what."""

    category: Category
    translation: str
    sources: list[Document]
    draft: str
    attempts: int
    verdict: Verdict
    answer: str
    status: Status


class Decision(BaseModel):
    """What the reviewer sends to resume a paused run."""

    # A misspelt field must fail: ignoring "anwser" would send the uncorrected draft.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    approved: bool
    # A corrected answer, to be sent in place of the draft.
    answer: str | None = Field(None, min_length=1)


@dataclass(frozen=True, slots=True)
class Nodes:
    store: Chroma
    model: BaseChatModel
    judge_model: BaseChatModel

    def classify(self, state: AssistantState) -> Update:
        result = classify(self.model, state["question"])
        return {"category": result.category, "translation": result.translation}

    def refuse(self, state: AssistantState) -> Update:
        return {"answer": OUT_OF_SCOPE, "status": Status.OUT_OF_SCOPE}

    def retrieve(self, state: AssistantState) -> Update:
        translation = state.get("translation", "")
        return {"sources": retrieve(self.store, state["question"], state["user"], translation)}

    def no_source(self, state: AssistantState) -> Update:
        return {"answer": NO_SOURCE, "status": Status.NO_SOURCE}

    def generate(self, state: AssistantState) -> Update:
        feedback = state["verdict"].feedback if "verdict" in state else ""
        draft = generate(self.model, state["question"], state["sources"], feedback)
        return {"draft": draft, "attempts": state.get("attempts", 0) + 1}

    def judge(self, state: AssistantState) -> Update:
        return {
            "verdict": judge(self.judge_model, state["question"], state["draft"], state["sources"])
        }

    def human_review(self, state: AssistantState) -> Update:
        # A node runs again from its first line on resume, so nothing with a cost
        # or a side effect can come before the interrupt.
        reply = interrupt(
            {
                "question": state["question"],
                "draft": state["draft"],
                "category": state["category"].value,
                "feedback": state["verdict"].feedback,
            }
        )
        decision = Decision.model_validate(reply)
        if not decision.approved:
            return {"answer": NOT_APPROVED, "status": Status.NOT_APPROVED}
        return {"answer": decision.answer or state["draft"], "status": Status.ANSWERED}

    def respond(self, state: AssistantState) -> Update:
        return {"answer": state["draft"], "status": Status.ANSWERED}


@contextmanager
def open_checkpoints(path: Path) -> Iterator[SqliteSaver]:
    """Paused runs are kept in this file, so they survive a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Only these classes can be rebuilt from the file, whatever is written in it.
    allowed = [
        (cls.__module__, cls.__name__) for cls in (AccessLevel, User, Category, Status, Verdict)
    ]
    # Safe across threads: SqliteSaver holds a lock around every access.
    with closing(connect(path, check_same_thread=False)) as connection:
        yield SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
