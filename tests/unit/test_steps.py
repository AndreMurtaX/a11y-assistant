import pytest
from langchain_core.documents import Document

from a11y_assistant.steps import Category, cited_numbers, classify, generate
from tests.fakes import ScriptedChatModel

SOURCE = Document(
    page_content="Captions are required.",
    metadata={"title": "WCAG", "section": "1.2.2", "source": "https://example.com"},
)


@pytest.mark.parametrize("category", list(Category))
def test_classify_returns_the_category(category: Category) -> None:
    model = ScriptedChatModel(replies=[f'{{"category": "{category}", "translation": ""}}'])

    assert classify(model, "Do videos need captions?").category is category


def test_classify_returns_the_question_in_english() -> None:
    reply = '{"category": "in_scope", "translation": " Do videos need captions? "}'
    model = ScriptedChatModel(replies=[reply])

    result = classify(model, "Vídeos precisam de legenda?")

    assert result.translation == "Do videos need captions?"


@pytest.mark.parametrize("reply", ["", "in_scope", '{"category": "other"}'])
def test_an_unusable_classification_goes_to_a_person(reply: str) -> None:
    model = ScriptedChatModel(replies=[reply])

    result = classify(model, "Do videos need captions?")

    assert (result.category, result.translation) == (Category.SENSITIVE, "")


def test_generate_returns_the_text_of_the_answer() -> None:
    model = ScriptedChatModel(replies=["  Yes, they do [1].\n"])

    assert generate(model, "Do videos need captions?", [SOURCE]) == "Yes, they do [1]."
    assert "Captions are required." in str(model.prompts[0][1].content)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Yes [1].", {1}),
        ("Yes [1][3], and [2, 3].", {1, 2, 3}),
        ("No citation.", set()),
        ("See [link] and [2024-01].", set()),
    ],
)
def test_cited_numbers(answer: str, expected: set[int]) -> None:
    assert cited_numbers(answer) == expected
