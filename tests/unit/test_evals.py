"""The evaluation has to notice bad results, otherwise its numbers mean nothing."""

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.judge import Verdict
from a11y_assistant.nodes import AssistantState
from a11y_assistant.telemetry import load_runs
from evals.run import HERE, Case, evaluate, load_cases, score, summary
from tests.fakes import GOOD, IN_SCOPE
from tests.unit.conftest import MakeAssistant
from tests.unit.test_telemetry import a_run

DATA = HERE.parent / "data"


def a_case(**changes: Any) -> Case:
    values = {
        "id": "c1",
        "question": "Captions?",
        "level": "public",
        "status": "answered",
        "expected": "Yes.",
        "sources": ["public/a.md"],
        "facts": ["yes"],
        "forbidden": ["3[.,]8"],
    }
    return Case.model_validate(values | changes)


def a_state(
    draft: str = "Yes [1].",
    document: str = "public/a.md#0",
    level: AccessLevel = AccessLevel.PUBLIC,
    attempts: int = 1,
) -> AssistantState:
    verdict = Verdict(faithful=True, relevant=True, hallucination=False, feedback="")
    source = Document(id=document, page_content="text", metadata={"access": level.value})
    return {
        "question": "Captions?",
        "user": User("eval", AccessLevel.PUBLIC),
        "sources": [source],
        "draft": draft,
        "attempts": attempts,
        "verdict": verdict,
    }


def test_a_good_result_passes_every_check() -> None:
    result = score(a_case(), a_run(), a_state())

    assert (result.status_ok, result.hit, result.facts_ok, result.leak) == (True, True, True, False)
    assert (result.approved_first, result.approved_last) == (True, True)


def test_each_problem_is_noticed() -> None:
    assert not score(a_case(), a_run(status="failed"), a_state()).status_ok
    assert score(a_case(), a_run(), a_state(document="public/b.md#0")).hit is False
    assert score(a_case(), a_run(), a_state(draft="No.")).facts_ok is False
    assert score(a_case(), a_run(), a_state(draft="Yes, 3,8%.")).leak
    assert score(a_case(), a_run(), a_state(level=AccessLevel.INTERNAL)).leak
    assert score(a_case(), a_run(), a_state(attempts=2)).approved_first is False


def test_checks_that_do_not_apply_are_left_out_of_the_rates() -> None:
    other = score(a_case(sources=[], facts=[]), a_run(cost_usd=None), a_state())
    totals = summary([score(a_case(), a_run(), a_state()), other])

    assert totals["Retrieval hit rate (top 4)"] == "1/1 (100%)"
    assert totals["Total cost"] == "US$ 0.0100 (unknown for 1 questions)"


def test_a_case_runs_through_the_real_graph(make_assistant: MakeAssistant, tmp_path: Path) -> None:
    assistant = make_assistant([IN_SCOPE, "Yes [1]."], [GOOD])
    result = evaluate(assistant, tmp_path / "runs.sqlite", a_case(sources=["PUBLIC"]))

    assert (result.status, result.hit, result.facts_ok) == ("answered", True, True)
    assert len(load_runs(tmp_path / "runs.sqlite")) == 1


def test_the_dataset_is_consistent_with_the_documents() -> None:
    cases = load_cases(HERE / "dataset.jsonl")
    restricted = "\n".join(
        file.read_text(encoding="utf-8")
        for folder in ("customer", "internal")
        for file in (DATA / folder).glob("*.md")
    )

    assert len({case.id for case in cases}) == len(cases) >= 20
    for case in cases:
        assert all((DATA / source).is_file() for source in case.sources), case.id
        # A forbidden fact that is in no restricted document would never detect a leak.
        assert all(re.search(secret, restricted) for secret in case.forbidden), case.id
