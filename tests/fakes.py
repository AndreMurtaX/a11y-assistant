"""Deterministic stand-ins for the services that need a model."""

import re
from zlib import crc32

from langchain_core.embeddings import Embeddings


class WordEmbeddings(Embeddings):
    """Texts that share words get close vectors. No model, no network."""

    SIZE = 256

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.SIZE
        for word in re.findall(r"\w+", text.lower()):
            # crc32 instead of hash(): Python randomises hash() of strings on every run.
            vector[crc32(word.encode()) % self.SIZE] += 1.0
        return vector
