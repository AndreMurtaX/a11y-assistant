"""Identity-aware retrieval."""

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from a11y_assistant.access import User


def retrieve(store: Chroma, question: str, user: User, k: int = 4) -> list[Document]:
    """Return up to `k` chunks relevant to `question` that `user` may read."""
    allowed: dict[str, Any] = {"access": {"$lte": user.level.value}}
    return store.similarity_search(question, k=k, filter=allowed)
