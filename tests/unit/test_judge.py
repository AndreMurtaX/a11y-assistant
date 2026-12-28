import itertools
import json

import pytest
from langchain_core.documents import Document

from a11y_assistant.judge import Verdict, judge
from tests.fakes import ScriptedChatModel

QUESTION = "Do videos need captions?"
ANSWER = "Yes, they do [1]."
SOURCES = [
    Document(
        page_content="Captions are required.",
        metadata={"title": "WCAG", "section": "1.2.2", "source": "https://example.com"},
    )
]


def reply(*, faithful: bool = True, relevant: bool = True, hallucination: bool = False) -> str:
    return json.dumps(
        {
            "faithful": faithful,
            "relevant": relevant,
            "hallucination": hallucination,
            "feedback": "Fix it.",
        }
    )


@pytest.mark.parametrize(
    ("faithful", "relevant", "hallucination"), list(itertools.product([True, False], repeat=3))
)
def test_only_a_perfect_verdict_approves(
    faithful: bool, relevant: bool, hallucination: bool
) -> None:
    verdict = Verdict(
        faithful=faithful, relevant=relevant, hallucination=hallucination, feedback=""
    )

    assert verdict.approved is ((faithful, relevant, hallucination) == (True, True, False))


def test_a_good_answer_is_approved() -> None:
    model = ScriptedChatModel(replies=[reply()])

    assert judge(model, QUESTION, ANSWER, SOURCES).approved


def test_a_bad_answer_is_rejected_with_feedback() -> None:
    model = ScriptedChatModel(replies=[reply(faithful=False)])

    verdict = judge(model, QUESTION, ANSWER, SOURCES)

    assert not verdict.approved
    assert verdict.feedback == "Fix it."


def test_the_judge_sees_question_answer_and_sources_in_the_right_place() -> None:
    model = ScriptedChatModel(replies=[reply()])

    judge(model, QUESTION, ANSWER, SOURCES)

    data = str(model.prompts[0][1].content)
    assert f"<question>\n{QUESTION}\n</question>" in data
    assert f"<answer>\n{ANSWER}\n</answer>" in data
    assert "Captions are required." in data


@pytest.mark.parametrize("text", ["", "Looks good to me!", '{"faithful": true}'])
def test_an_unreadable_verdict_is_a_rejection(text: str) -> None:
    model = ScriptedChatModel(replies=[text])

    assert not judge(model, QUESTION, ANSWER, SOURCES).approved


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Yes, they do [2].",
        "Yes [1], they do [0].",
        "Yes [1]: http://evil.example",
        "See www.evil.xyz [1].",
        "See [here](evil.xyz) [1].",
        "See evil.example/login [1].",
        "Visit evil.com [1].",
    ],
)
def test_obvious_problems_are_rejected_without_a_model(answer: str) -> None:
    model = ScriptedChatModel(replies=[])

    assert not judge(model, QUESTION, answer, SOURCES).approved
