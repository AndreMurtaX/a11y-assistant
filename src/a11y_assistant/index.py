"""Builds and opens the local vector index."""

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

COLLECTION = "a11y"
MODEL_KEY = "embedding_model"


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model."""


def build_index(chunks: list[Document], embeddings: Embeddings, model: str, path: Path) -> Chroma:
    """Replace the whole index, so that withdrawn documents disappear from it."""
    path.mkdir(parents=True, exist_ok=True)
    client = _client(path)
    if COLLECTION in {collection.name for collection in client.list_collections()}:
        client.delete_collection(COLLECTION)
    store = Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=embeddings,
        collection_metadata={MODEL_KEY: model},
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(chunks)
    return store


def open_index(embeddings: Embeddings, model: str, path: Path) -> Chroma:
    if not path.is_dir():
        raise FileNotFoundError(f"no index at {path}: run the ingest command first")
    client = _client(path)
    try:
        metadata = client.get_collection(COLLECTION).metadata or {}
    except NotFoundError as error:
        raise FileNotFoundError(f"no index at {path}: run the ingest command first") from error
    if metadata.get(MODEL_KEY) != model:
        raise IndexMismatchError(
            f"the index was built with {metadata.get(MODEL_KEY)}, not {model}: ingest again"
        )
    return Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )


def _client(path: Path) -> ClientAPI:
    return chromadb.PersistentClient(str(path), ChromaSettings(anonymized_telemetry=False))
