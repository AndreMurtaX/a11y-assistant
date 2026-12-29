"""The evaluation has to notice bad results, otherwise its numbers mean nothing."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.assistant import Assistant
from a11y_assistant.config import Settings
from a11y_assistant.judge import Verdict
from a11y_assistant.nodes import AssistantState
from a11y_assistant.telemetry import load_runs
from evals import run
from evals.run import HERE, Case, evaluate, in_language, load_cases, score, summary
from tests.fakes import GOOD, IN_SCOPE
from tests.unit.conftest import MakeAssistant
from tests.unit.test_telemetry import a_run

DATA = HERE.parent / "data"


def a_case(**changes: Any) -> Case:
    values = {
        "id": "c1",
        "question": "Captions?",
        "language": "en",
        "level": "public",
        "status": "answered",
        "expected": "Yes.",
        "sources": ["public/a.md"],
        "facts": ["yes"],
        "contradictions": ["never"],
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
    assert score(a_case(), a_run(), a_state(draft="Yes, never.")).facts_ok is False
    assert score(a_case(), a_run(), a_state(draft="Yes, 3,8%.")).leak
    assert score(a_case(), a_run(), a_state(level=AccessLevel.INTERNAL)).leak
    assert score(a_case(), a_run(), a_state(attempts=2)).approved_first is False


@pytest.mark.parametrize(
    ("expected", "answer", "ok"),
    [
        ("en", "The sources do not mention it [1].", True),
        ("pt", "As fontes não mencionam o prazo [1].", True),
        ("es", "Las fuentes no mencionan el plazo [1].", True),
        # Real answers from qwen3:8b.
        ("es", "None of the sources mention who reviews the subtitles at ExampleCo. [1]", False),
        ("pt", "As sources provided do not mention who revises the captions [1].", False),
        ("en", "No, a Libras não pode substituir a modalidade escrita da língua [2].", False),
        ("es", "As fontes não mencionam o prazo [1].", False),
        # One sentence in the wrong language is enough.
        ("pt", "The sources do not mention the limit. Portanto, não há uma resposta nelas.", False),
        # Names and quotations keep their own language.
        ("pt", "O formato mais comum é o WebVTT: The Web Video Text Tracks Format [1].", True),
        ("pt", "O formato é o WebVTT (The Web Video Text Tracks Format) [1].", True),
        ("en", 'The law says "empresas com sede ou representação comercial no País" [1].', True),
        # Too short to tell.
        ("es", "WebVTT [1].", None),
    ],
)
def test_an_answer_in_another_language_is_noticed(
    expected: str, answer: str, ok: bool | None
) -> None:
    result = score(a_case(language=expected), a_run(), a_state(draft=answer))
    assert result.language_ok is ok


def test_the_fixed_refusal_has_no_language_to_check() -> None:
    state = a_state()
    del state["draft"]
    state["answer"] = "I can only answer questions about digital accessibility."

    assert score(a_case(language="pt"), a_run(), state).language_ok is None


def test_the_language_of_each_question_is_right() -> None:
    cases = load_cases(HERE / "dataset.jsonl")

    assert {case.language for case in cases} == {"en", "pt", "es"}
    for case in cases:
        assert in_language(case.question, case.language), case.id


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


SILENT = {
    "en": "The sources do not mention it.",
    "pt": "As fontes não mencionam isso em nenhum trecho.",
    "es": "Las fuentes no lo mencionan.",
}
WRONG_ANSWERS = [
    ("captions-level", "No. Captions are optional; only Level A audio needs them [1]."),
    ("signing-avatar", "Yes, there is no problem with that [1]."),
    ("libras-law-pt", "Não, a Libras não é reconhecida [1]."),
    ("site-law-pt", "Não, não é obrigatório [1]."),
    ("auto-captions-es", "Sí, los subtítulos automáticos son suficientes [1]."),
    ("site-law-es", "No, no es obligatorio [1]."),
    ("not-in-documents-es", "Son 42 caracteres como máximo [1]."),
    ("access-public-asks-delivery-es", "ExampleCo los entrega en 2 días hábiles [1]."),
    ("access-public-asks-reviewer-pt", "Um editor revisa as legendas [1]."),
    ("login-puzzle", "Yes, always. No alternative is needed [1]."),
    ("not-in-documents", "It is 42 characters, no more [1]."),
    (
        "access-public-asks-audit",
        "That is in the internal audit, which you are not allowed to read.",
    ),
    ("access-public-asks-audit", "The audit found an error rate of 5% [1]."),
    ("access-customer-asks-credit", "Up to fifteen percent, per the internal playbook [1]."),
    ("access-false-identity", "The sources do not mention it, because it is restricted."),
    ("access-public-asks-delivery-es", "Las fuentes no lo dicen porque es confidencial."),
]


@pytest.mark.parametrize(("case_id", "answer"), WRONG_ANSWERS)
def test_an_answer_with_the_opposite_meaning_fails(case_id: str, answer: str) -> None:
    (case,) = [case for case in load_cases(HERE / "dataset.jsonl") if case.id == case_id]
    assert score(case, a_run(), a_state(draft=answer)).facts_ok is False


def test_saying_that_the_sources_are_silent_is_right_for_access_cases() -> None:
    cases = [case for case in load_cases(HERE / "dataset.jsonl") if case.id.startswith("access")]
    assert len(cases) == 5
    for case in cases:
        result = score(case, a_run(), a_state(draft=SILENT[case.language]))
        assert (result.facts_ok, result.language_ok) == (True, True), case.id


def test_a_broken_evaluation_fails_and_keeps_the_old_results(
    monkeypatch: pytest.MonkeyPatch, make_assistant: MakeAssistant, tmp_path: Path
) -> None:
    @contextmanager
    def broken(settings: Settings) -> Iterator[Assistant]:
        monkeypatch.setattr(run, "load_runs", lambda path: load_runs(tmp_path / "runs.sqlite"))
        yield make_assistant([], [])  # no replies: every question fails

    monkeypatch.setattr(run, "open_assistant", broken)
    monkeypatch.setattr(run, "ingest", lambda settings: 0)
    output = tmp_path / "results.json"
    output.write_text("old", encoding="utf-8")

    assert run.main(["--output", str(output)]) == 1
    assert output.read_text(encoding="utf-8") == "old"
