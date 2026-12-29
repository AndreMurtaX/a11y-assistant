"""The model calls behind the first nodes of the graph."""

import re
from enum import StrEnum

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from a11y_assistant.prompts import classifier_messages, generation_messages

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class Category(StrEnum):
    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    SENSITIVE = "sensitive"


class Classification(BaseModel):
    category: Category
    # The question in English, or empty if it already is. Used only to search.
    translation: str


# When in doubt, a person decides.
UNREADABLE = Classification(category=Category.SENSITIVE, translation="")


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
    return result.model_copy(update={"translation": result.translation.strip()})


def generate(
    model: BaseChatModel, question: str, sources: list[Document], feedback: str = ""
) -> str:
    return model.invoke(generation_messages(question, sources, feedback)).text.strip()


def cited_numbers(answer: str) -> set[int]:
    """Source numbers cited in the answer: "[1]" and "[2, 3]" give {1, 2, 3}."""
    return {int(number) for group in CITATION.findall(answer) for number in group.split(",")}
