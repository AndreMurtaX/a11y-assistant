import pytest
from langchain_core.documents import Document

from a11y_assistant.steps import Category, cited_numbers, classify, generate
from tests.fakes import ScriptedChatModel, classification

SOURCE = Document(
    page_content="Captions are required.",
    metadata={"title": "WCAG", "section": "1.2.2", "source": "https://example.com"},
)


@pytest.mark.parametrize("category", list(Category))
def test_classify_returns_the_category(category: Category) -> None:
    model = ScriptedChatModel(replies=[classification(category)])

    assert classify(model, "Do videos need captions?").category is category


def test_classify_returns_the_question_in_english() -> None:
    reply = classification("in_scope", " Do videos need captions? ")
    model = ScriptedChatModel(replies=[reply])

    result = classify(model, "Vídeos precisam de legenda?")

    assert result.translation == "Do videos need captions?"


@pytest.mark.parametrize(
    ("category", "legal_or_medical", "whose_case", "expected"),
    [
        ("in_scope", True, "asker", Category.SENSITIVE),
        ("in_scope", True, "someone_in_particular", Category.SENSITIVE),
        ("in_scope", True, "general", Category.IN_SCOPE),
        ("in_scope", False, "asker", Category.IN_SCOPE),
        ("out_of_scope", True, "asker", Category.OUT_OF_SCOPE),
    ],
)
def test_legal_or_medical_advice_on_a_specific_case_goes_to_a_person(
    category: str, legal_or_medical: bool, whose_case: str, expected: Category
) -> None:
    reply = classification(category, legal_or_medical=legal_or_medical, whose_case=whose_case)
    model = ScriptedChatModel(replies=[reply])

    assert classify(model, "Must sites be accessible by law?").category is expected


@pytest.mark.parametrize(
    ("question", "translation", "expected"),
    [
        ("Nosso clube tem um app. A lei vale?", "Our club has an app.", Category.SENSITIVE),
        ("Does the law cover my online store?", "", Category.SENSITIVE),
        ("Does the law cover MY store?", "", Category.SENSITIVE),
        ("Hospitais precisam de intérprete?", "Do hospitals need one?", Category.IN_SCOPE),
        # Portuguese "me" and "I" of a list are not the English words.
        ("O inciso I me parece geral. O que diz?", "What does item one say?", Category.IN_SCOPE),
    ],
)
def test_a_legal_question_in_the_first_person_is_never_general(
    question: str, translation: str, expected: Category
) -> None:
    reply = classification("in_scope", translation, legal_or_medical=True, whose_case="general")
    model = ScriptedChatModel(replies=[reply])

    assert classify(model, question).category is expected


@pytest.mark.parametrize(
    "reply",
    ["", "in_scope", '{"category": "other"}', '{"category": "in_scope", "translation": ""}'],
)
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
