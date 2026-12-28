"""Embedding providers behind LangChain's `Embeddings` interface."""

from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from a11y_assistant.config import EmbeddingProvider, Settings


class FastEmbedEmbeddings(Embeddings):
    """Runs the model on the local CPU. The first use downloads it."""

    def __init__(self, model: str, cache: Path) -> None:
        # fastembed caches in the temporary folder by default, which systems clean up.
        self._model = TextEmbedding(model, cache_dir=str(cache))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def make_embeddings(settings: Settings) -> Embeddings:
    match settings.embedding_provider:
        case EmbeddingProvider.FASTEMBED:
            return FastEmbedEmbeddings(settings.embedding_model, settings.models_path)
        case EmbeddingProvider.OLLAMA:
            return OllamaEmbeddings(model=settings.embedding_model)
        case EmbeddingProvider.OPENAI:
            return OpenAIEmbeddings(
                model=settings.embedding_model, openai_api_key=settings.openai_api_key
            )
