"""Checks an answer before it is shown to the user."""

import re

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from a11y_assistant.prompts import judge_messages
from a11y_assistant.steps import cited_numbers

# Full URLs, Markdown links, "site.xyz/page" and bare domains with a common ending.
LINK = re.compile(
    r"://|\bwww\.|\]\(|\b[a-z0-9-]+\.[a-z]{2,}/"
    r"|\b[a-z0-9-]+\.(?:com|net|org|io|dev|app|info|gov|edu|br|example)\b",
    re.IGNORECASE,
)


class Verdict(BaseModel):
    faithful: bool
    relevant: bool
    hallucination: bool
    feedback: str

    @property
    def approved(self) -> bool:
        """True only when all three checks are good."""
        return self.faithful and self.relevant and not self.hallucination


def rejected(feedback: str) -> Verdict:
    return Verdict(faithful=False, relevant=False, hallucination=False, feedback=feedback)


def judge(model: BaseChatModel, question: str, answer: str, sources: list[Document]) -> Verdict:
    """Ask `model` for a verdict. Anything unexpected is a rejection."""
    if not answer:
        return rejected("The answer was empty.")
    if not cited_numbers(answer) <= set(range(1, len(sources) + 1)):
        return rejected("The answer cites a source number that does not exist.")
    if LINK.search(answer):
        # The application adds the links. One written by the model may come from an attack.
        return rejected("The answer contains a link. Cite source numbers only.")

    structured = model.with_structured_output(Verdict, method="json_schema")
    try:
        verdict = structured.invoke(judge_messages(question, answer, sources))
    except ValueError:
        return rejected("The verdict was unreadable.")

    return verdict if isinstance(verdict, Verdict) else rejected("The verdict was unreadable.")
