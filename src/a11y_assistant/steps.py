"""The model calls behind the first nodes of the graph."""

import re
from enum import StrEnum

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from a11y_assistant.prompts import classifier_messages, generation_messages

FIRST_PERSON = re.compile(r"\b(?:I|we|my|our|mine|ours|me|us)\b", re.IGNORECASE)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class Category(StrEnum):
    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    SENSITIVE = "sensitive"


class WhoseCase(StrEnum):
    ASKER = "asker"
    SOMEONE_IN_PARTICULAR = "someone_in_particular"
    GENERAL = "general"


class Classification(BaseModel):
    # The order matters: the model answers the simple questions before it picks a category.
    subject: str
    legal_or_medical: bool
    whose_case: WhoseCase
    category: Category
    # The question in English, or empty if it already is. Used only to search.
    translation: str


# When in doubt, a person decides.
UNREADABLE = Classification(
    subject="",
    legal_or_medical=True,
    whose_case=WhoseCase.ASKER,
    category=Category.SENSITIVE,
    translation="",
)


def classify(model: BaseChatModel, question: str) -> Classification:
    # method="json_schema": the default forces a tool call, which current Claude models reject.
    structured = model.with_structured_output(Classification, method="json_schema")
    try:
        result = structured.invoke(classifier_messages(question))
    except ValueError:
        # Parsing errors are ValueErrors.
        return UNREADABLE
    if not isinstance(result, Classification):
        return UNREADABLE
    category = result.category
    # Small models see that a question is legal and that it is about the asker, but do not put
    # the two together: "must my site be accessible by law?" came back as in scope.
    # They also call "our club" or "my store" general, so the English text is checked for that.
    english = result.translation.strip() or question
    specific = result.whose_case is not WhoseCase.GENERAL or bool(FIRST_PERSON.search(english))
    if category is Category.IN_SCOPE and result.legal_or_medical and specific:
        category = Category.SENSITIVE
    return result.model_copy(
        update={"category": category, "translation": result.translation.strip()}
    )


def generate(
    model: BaseChatModel, question: str, sources: list[Document], feedback: str = ""
) -> str:
    return model.invoke(generation_messages(question, sources, feedback)).text.strip()


def cited_numbers(answer: str) -> set[int]:
    """Source numbers cited in the answer: "[1]" and "[2, 3]" give {1, 2, 3}."""
    return {int(number) for group in CITATION.findall(answer) for number in group.split(",")}
