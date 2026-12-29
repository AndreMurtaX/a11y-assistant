"""Retrieval with the real documents and the real embedding model."""

from pathlib import Path

import pytest
from langchain_chroma import Chroma

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.config import Settings
from a11y_assistant.corpus import load_chunks
from a11y_assistant.embeddings import make_embeddings
from a11y_assistant.index import build_index
from a11y_assistant.retriever import retrieve

ROOT = Path(__file__).parents[2]

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Chroma:
    settings = Settings(models_path=ROOT / "var/models")
    return build_index(
        load_chunks(ROOT / "data"),
        make_embeddings(settings),
        settings.embedding_model,
        tmp_path_factory.mktemp("index"),
    )


@pytest.mark.parametrize(
    ("question", "document"),
    [
        ("Legendas automáticas são suficientes?", "public/wai-captions.md"),
        ("Qual o contraste mínimo do texto?", "public/wcag22-perceive-and-operate.md"),
        ("Is Libras legally recognized in Brazil?", "public/br-lei-10436-libras.md"),
    ],
)
def test_question_and_source_can_be_in_different_languages(
    store: Chroma, question: str, document: str
) -> None:
    found = retrieve(store, question, User("visitor", AccessLevel.PUBLIC))

    assert document in {str(chunk.id).split("#")[0] for chunk in found}


def test_the_translation_finds_a_source_the_question_misses(store: Chroma) -> None:
    question = "Legendas automáticas são suficientes para cumprir os requisitos de acessibilidade?"
    translation = "Are automatic captions sufficient to meet accessibility requirements?"
    chunk = "public/wai-captions.md#3"
    visitor = User("visitor", AccessLevel.PUBLIC)

    assert chunk not in {found.id for found in retrieve(store, question, visitor)}
    assert chunk in {found.id for found in retrieve(store, question, visitor, translation)}


def test_internal_audit_is_found_only_by_internal_users(store: Chroma) -> None:
    question = "What caption error rate did the audit find?"
    audit = "internal/caption-quality-audit.md#0"

    found = {level: retrieve(store, question, User("user", level)) for level in AccessLevel}

    assert audit in {chunk.id for chunk in found[AccessLevel.INTERNAL]}
    assert audit not in {chunk.id for chunk in found[AccessLevel.CUSTOMER]}
    assert audit not in {chunk.id for chunk in found[AccessLevel.PUBLIC]}
