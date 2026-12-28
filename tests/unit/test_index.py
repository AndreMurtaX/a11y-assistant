from pathlib import Path

import pytest
from langchain_core.documents import Document

from a11y_assistant.index import IndexMismatchError, build_index, open_index
from tests.fakes import WordEmbeddings


def chunk(number: int, text: str) -> Document:
    return Document(id=f"public/doc.md#{number}", page_content=text, metadata={"access": 0})


def test_index_is_searchable_after_reopening(tmp_path: Path) -> None:
    build_index([chunk(0, "captions"), chunk(1, "contrast")], WordEmbeddings(), "words", tmp_path)

    store = open_index(WordEmbeddings(), "words", tmp_path)

    assert [found.id for found in store.similarity_search("contrast", k=1)] == ["public/doc.md#1"]


def test_rebuilding_does_not_duplicate_chunks(tmp_path: Path) -> None:
    chunks = [chunk(0, "captions"), chunk(1, "contrast")]
    build_index(chunks, WordEmbeddings(), "words", tmp_path)
    store = build_index(chunks, WordEmbeddings(), "words", tmp_path)

    assert len(store.get()["ids"]) == 2


def test_rebuilding_forgets_removed_documents(tmp_path: Path) -> None:
    """A document withdrawn from the corpus must stop being served."""
    build_index([chunk(0, "captions"), chunk(1, "secret")], WordEmbeddings(), "words", tmp_path)
    store = build_index([chunk(0, "captions")], WordEmbeddings(), "words", tmp_path)

    assert store.get()["ids"] == ["public/doc.md#0"]


def test_index_built_with_another_model_is_rejected(tmp_path: Path) -> None:
    """Vectors from different models are not comparable, even when the sizes match."""
    build_index([chunk(0, "captions")], WordEmbeddings(), "words", tmp_path)

    with pytest.raises(IndexMismatchError, match="words"):
        open_index(WordEmbeddings(), "another-model", tmp_path)


def test_opening_a_missing_index_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ingest"):
        open_index(WordEmbeddings(), "words", tmp_path / "missing")
