from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from a11y_assistant import cli
from a11y_assistant.assistant import Assistant
from a11y_assistant.config import Settings
from tests.fakes import GOOD, IN_SCOPE, SENSITIVE
from tests.unit.conftest import MakeAssistant


def use(monkeypatch: pytest.MonkeyPatch, assistant: Assistant) -> None:
    @contextmanager
    def fake_open(settings: Settings) -> Iterator[Assistant]:
        yield assistant

    monkeypatch.setattr(cli, "open_assistant", fake_open)


def test_ask_prints_the_answer_and_its_source(
    monkeypatch: pytest.MonkeyPatch,
    make_assistant: MakeAssistant,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, make_assistant([IN_SCOPE, "Yes [1]."], [GOOD]))

    assert cli.main(["ask", "Captions?"]) == 0
    assert "Yes [1]." in (out := capsys.readouterr().out)
    assert "[1] Guide, Intro" in out


def test_a_review_from_the_question_to_the_decision(
    monkeypatch: pytest.MonkeyPatch,
    make_assistant: MakeAssistant,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, make_assistant([SENSITIVE, "Draft [1]."], [GOOD]))

    assert cli.main(["ask", "Should I sue?"]) == 0
    asked = capsys.readouterr().out
    assert "Draft" not in asked
    thread = asked.split()[-1]

    assert cli.main(["review"]) == 0
    assert "Draft: Draft [1]." in capsys.readouterr().out
    assert cli.main(["review", thread]) == 1  # no decision: nothing happens
    assert cli.main(["review", thread, "--approve"]) == 0
    assert "Draft [1]." in capsys.readouterr().out
    assert cli.main(["review", thread, "--approve"]) == 1
    assert "not waiting for a review" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["ingest"], "no documents found"),
        (["serve"], "create one with add-user"),
        (["add-user", "ana", "--level", "public", "--reviewer"], "internal level"),
    ],
)
def test_expected_problems_are_explained_without_a_traceback(
    command: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(command) == 1
    assert message in capsys.readouterr().err


def test_add_user_and_report(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["add-user", "ana", "--level", "customer"]) == 0
    assert Path("var/users.json").exists()
    assert cli.main(["report"]) == 0
    assert "No questions recorded yet." in capsys.readouterr().out
