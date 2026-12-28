from pathlib import Path

import pytest

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.assistant import AssistantError, NotPendingError, UnknownThreadError
from a11y_assistant.nodes import Decision, Status
from a11y_assistant.telemetry import load_runs
from tests.fakes import BAD, GOOD, IN_SCOPE, OUT_OF_SCOPE, SENSITIVE
from tests.unit.conftest import MakeAssistant

ANA = User("ana", AccessLevel.PUBLIC)
REVIEWER = User("rita", AccessLevel.INTERNAL, is_reviewer=True)


def test_an_answer_comes_with_the_sources_it_cites(make_assistant: MakeAssistant) -> None:
    outcome = make_assistant([IN_SCOPE, "Yes [1]."], [GOOD]).ask("Captions?", ANA)

    assert outcome.answer == "Yes [1]."
    assert [(item.number, item.title, item.source) for item in outcome.citations] == [
        (1, "Guide", "url")
    ]


def test_a_fixed_reply_has_no_citations(make_assistant: MakeAssistant) -> None:
    outcome = make_assistant([OUT_OF_SCOPE], []).ask("Cake?", ANA)

    assert outcome.status is Status.OUT_OF_SCOPE
    assert outcome.citations == []


def test_a_pending_question_shows_the_draft_only_to_reviewers(
    make_assistant: MakeAssistant,
) -> None:
    assistant = make_assistant([SENSITIVE, "Secret draft [1]."], [GOOD])
    outcome = assistant.ask("Should I sue?", ANA)

    assert outcome.status is Status.PENDING_REVIEW
    assert "Secret draft" not in repr(outcome)
    assert [item.draft for item in assistant.pending()] == ["Secret draft [1]."]


def test_the_person_who_asked_gets_the_reviewed_answer(make_assistant: MakeAssistant) -> None:
    assistant = make_assistant([SENSITIVE, "Draft [1]."], [GOOD])
    thread = assistant.ask("Should I sue?", ANA).thread_id
    assistant.review(thread, Decision(approved=True, answer="Ask a lawyer [1]."), REVIEWER)

    outcome = assistant.outcome(thread, ANA)
    assert (outcome.status, outcome.answer) == (Status.ANSWERED, "Ask a lawyer [1].")
    assert len(outcome.citations) == 1
    assert assistant.pending() == []


def test_nobody_reads_the_question_of_another_user(make_assistant: MakeAssistant) -> None:
    assistant = make_assistant([IN_SCOPE, "Yes [1]."], [GOOD])
    thread = assistant.ask("Captions?", ANA).thread_id

    with pytest.raises(UnknownThreadError):
        assistant.outcome(thread, User("bob", AccessLevel.INTERNAL))


def test_a_review_needs_a_reviewer_and_happens_once(make_assistant: MakeAssistant) -> None:
    assistant = make_assistant([SENSITIVE, "Draft [1]."], [GOOD])
    thread = assistant.ask("Should I sue?", ANA).thread_id
    no = Decision(approved=False)

    with pytest.raises(PermissionError):
        assistant.review(thread, no, ANA)
    assert assistant.review(thread, no, REVIEWER).status is Status.NOT_APPROVED
    with pytest.raises(NotPendingError):
        assistant.review(thread, no, REVIEWER)
    with pytest.raises(UnknownThreadError):
        assistant.review("missing", no, REVIEWER)


def test_every_run_is_recorded(make_assistant: MakeAssistant, tmp_path: Path) -> None:
    assistant = make_assistant([IN_SCOPE, "Bad.", "Still bad."], [BAD, BAD])
    thread = assistant.ask("Captions?", ANA).thread_id
    assistant.review(thread, Decision(approved=True), REVIEWER)

    asked, reviewed = load_runs(tmp_path / "runs.sqlite")
    assert asked.path == ["classify", "retrieve", *["generate", "judge"] * 2, "human_review"]
    assert (asked.status, asked.user_id, asked.calls) == ("pending_review", "ana", 5)
    # Five calls of 1000 tokens in and 100 out at Opus prices.
    assert asked.cost_usd == pytest.approx(0.03)
    assert (reviewed.action, reviewed.user_id, reviewed.path) == (
        "review",
        "rita",
        ["human_review"],
    )
    assert (reviewed.status, reviewed.calls, reviewed.cost_usd) == ("answered", 0, 0)


def test_a_failed_run_is_recorded_too(make_assistant: MakeAssistant, tmp_path: Path) -> None:
    assistant = make_assistant([IN_SCOPE], [])  # no reply left for the generator

    with pytest.raises(AssistantError):
        assistant.ask("Captions?", ANA)

    (run,) = load_runs(tmp_path / "runs.sqlite")
    assert (run.status, run.path, run.cost_usd) == ("failed", ["classify", "retrieve"], None)
    assert assistant.outcome(run.thread_id, ANA).status is Status.FAILED
