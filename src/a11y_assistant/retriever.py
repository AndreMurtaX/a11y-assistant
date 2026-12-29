"""Identity-aware retrieval."""

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from a11y_assistant.access import User

# How many results of each search take part in the ranking.
POOL = 16
# Usual value for reciprocal rank fusion: being in both lists counts more than being first in one.
RANK_OFFSET = 60


def retrieve(
    store: Chroma, question: str, user: User, translation: str = "", k: int = 4
) -> list[Document]:
    """Return up to `k` chunks relevant to `question` that `user` may read.

    The embedding model is weaker across languages: a question in Portuguese can miss its
    answer in an English document. So `translation` is searched as well, and both rankings
    are combined.
    """
    allowed: dict[str, Any] = {"access": {"$lte": user.level.value}}
    scores: dict[str, float] = {}
    chunks: dict[str, Document] = {}
    for query in filter(None, (question, translation)):
        found = store.similarity_search(query, k=max(k, POOL), filter=allowed)
        for rank, chunk in enumerate(found, start=1):
            key = str(chunk.id)
            chunks[key] = chunk
            scores[key] = scores.get(key, 0.0) + 1 / (RANK_OFFSET + rank)
    best = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [chunks[key] for key in best[:k]]
