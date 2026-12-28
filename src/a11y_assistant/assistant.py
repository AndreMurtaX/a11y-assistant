"""The application itself. The CLI, the API and the evaluation all go through it."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from a11y_assistant.access import User
from a11y_assistant.config import Provider, Settings
from a11y_assistant.corpus import load_chunks
from a11y_assistant.embeddings import make_embeddings
from a11y_assistant.graph import build_graph
from a11y_assistant.index import build_index, open_index
from a11y_assistant.llm import make_chat_model
from a11y_assistant.nodes import AssistantState, Decision, Nodes, Status, open_checkpoints
from a11y_assistant.steps import cited_numbers
from a11y_assistant.telemetry import Run, UsageMeter, record


class AssistantError(RuntimeError):
    """The run stopped because something it depends on failed."""


class UnknownThreadError(LookupError):
    """There is no such question."""


class NotPendingError(RuntimeError):
    """The question is not waiting for a review."""


@dataclass(frozen=True, slots=True)
class Citation:
    number: int
    title: str
    section: str
    source: str


@dataclass(frozen=True, slots=True)
class Outcome:
    """What the person who asked may see. It never contains a draft."""

    thread_id: str
    status: Status
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PendingReview:
    """What a reviewer sees."""

    thread_id: str
    question: str
    draft: str
    category: str
    feedback: str
    sources: list[Citation]


class Assistant:
    def __init__(
        self,
        nodes: Nodes,
        checkpointer: BaseCheckpointSaver[str],
        runs_path: Path,
        provider: Provider,
    ) -> None:
        self._graph = build_graph(nodes, checkpointer)
        self._checkpointer = checkpointer
        self._runs_path = runs_path
        self._provider = provider
        self._review_lock = Lock()

    def ask(self, question: str, user: User) -> Outcome:
        thread_id = uuid4().hex
        self._run("ask", {"question": question, "user": user}, thread_id, user)
        return self.outcome(thread_id)

    def outcome(self, thread_id: str, user: User | None = None) -> Outcome:
        """The current result. With `user`, only that user's own questions exist."""
        state = self.state(thread_id)
        if user is not None and state["user"].id != user.id:
            raise UnknownThreadError(thread_id)
        if self._is_pending(thread_id):
            return Outcome(thread_id, Status.PENDING_REVIEW)
        if "status" not in state:
            return Outcome(thread_id, Status.FAILED)
        answer = state["answer"]
        cited = cited_numbers(answer) if state["status"] is Status.ANSWERED else set()
        citations = [item for item in _citations(state) if item.number in cited]
        return Outcome(thread_id, state["status"], answer, citations)

    def pending(self) -> list[PendingReview]:
        saved = self._checkpointer.list(None)
        threads = sorted({item.config["configurable"]["thread_id"] for item in saved})
        return [self._pending_review(thread) for thread in threads if self._is_pending(thread)]

    def review(self, thread_id: str, decision: Decision, reviewer: User) -> Outcome:
        if not reviewer.is_reviewer:
            raise PermissionError("only a reviewer can resolve a review")
        # Without the lock, two reviewers could both pass the check and both resume.
        with self._review_lock:
            self.state(thread_id)
            if not self._is_pending(thread_id):
                raise NotPendingError(thread_id)
            self._run("review", Command(resume=decision.model_dump()), thread_id, reviewer)
        return self.outcome(thread_id)

    def state(self, thread_id: str) -> AssistantState:
        """Everything known about a question, including what must not be shown."""
        values = self._graph.get_state(_config(thread_id)).values
        if not values:
            raise UnknownThreadError(thread_id)
        return cast(AssistantState, values)

    def _is_pending(self, thread_id: str) -> bool:
        return bool(self._graph.get_state(_config(thread_id)).interrupts)

    def _pending_review(self, thread_id: str) -> PendingReview:
        state = self.state(thread_id)
        return PendingReview(
            thread_id=thread_id,
            question=state["question"],
            draft=state["draft"],
            category=state["category"].value,
            feedback=state["verdict"].feedback,
            sources=_citations(state),
        )

    def _run(self, action: str, given: Any, thread_id: str, user: User) -> None:  # noqa: ANN401
        meter = UsageMeter(self._provider)
        config = _config(thread_id)
        config["callbacks"] = [meter]
        path: list[str] = []
        status = Status.FAILED
        started_at, start = datetime.now(UTC).isoformat(timespec="seconds"), perf_counter()
        try:
            for step in self._graph.stream(given, config, stream_mode="updates"):
                path.extend("human_review" if name == "__interrupt__" else name for name in step)
            status = self.outcome(thread_id).status
        except Exception as error:
            raise AssistantError("the question could not be processed") from error
        finally:
            run = Run(
                started_at=started_at,
                thread_id=thread_id,
                user_id=user.id,
                action=action,
                status=status.value,
                path=path,
                latency_s=perf_counter() - start,
                calls=meter.calls,
                input_tokens=meter.input_tokens,
                output_tokens=meter.output_tokens,
                cost_usd=meter.cost,
            )
            record(self._runs_path, run)


def ingest(settings: Settings) -> int:
    """Build the index from the documents. Returns the number of chunks."""
    chunks = load_chunks(settings.documents_path)
    build_index(chunks, make_embeddings(settings), settings.embedding_model, settings.index_path)
    return len(chunks)


@contextmanager
def open_assistant(settings: Settings) -> Iterator[Assistant]:
    embeddings = make_embeddings(settings)
    nodes = Nodes(
        store=open_index(embeddings, settings.embedding_model, settings.index_path),
        model=make_chat_model(settings, settings.llm_model),
        judge_model=make_chat_model(settings, settings.judge_model),
    )
    with open_checkpoints(settings.checkpoints_path) as checkpointer:
        yield Assistant(nodes, checkpointer, settings.runs_path, settings.llm_provider)


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _citations(state: AssistantState) -> list[Citation]:
    return [
        Citation(number, item.metadata["title"], item.metadata["section"], item.metadata["source"])
        for number, item in enumerate(state.get("sources", []), start=1)
    ]
