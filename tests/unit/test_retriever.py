"""Proof that retrieval never returns a chunk above the user's level."""

from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.index import build_index
from a11y_assistant.retriever import retrieve
from tests.fakes import WordEmbeddings

QUESTION = "caption error rate"


def chunk(name: str, text: str, level: AccessLevel) -> Document:
    return Document(id=name, page_content=text, metadata={"access": level.value})


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    """The more restricted a chunk is, the better it matches QUESTION."""
    chunks = [
        *(chunk(f"internal-{n}", "caption error rate", AccessLevel.INTERNAL) for n in range(10)),
        *(chunk(f"customer-{n}", "caption error help", AccessLevel.CUSTOMER) for n in range(3)),
        *(chunk(f"public-{n}", "caption basics guide", AccessLevel.PUBLIC) for n in range(3)),
    ]
    return build_index(chunks, WordEmbeddings(), "words", tmp_path)


def user(level: AccessLevel) -> User:
    return User(id="someone", level=level)


@pytest.mark.parametrize("level", list(AccessLevel))
def test_never_returns_a_chunk_above_the_user_level(store: Chroma, level: AccessLevel) -> None:
    found = retrieve(store, QUESTION, user(level), k=16)

    assert found
    assert all(document.metadata["access"] <= level for document in found)


@pytest.mark.parametrize(
    ("level", "expected"),
    [(AccessLevel.PUBLIC, 3), (AccessLevel.CUSTOMER, 6), (AccessLevel.INTERNAL, 16)],
)
def test_returns_everything_the_user_may_read(
    store: Chroma, level: AccessLevel, expected: int
) -> None:
    assert len(retrieve(store, QUESTION, user(level), k=16)) == expected


def test_restricted_matches_do_not_use_up_the_results(store: Chroma) -> None:
    """Ten internal chunks match better, but a public user still gets three results."""
    found = retrieve(store, QUESTION, user(AccessLevel.PUBLIC), k=3)

    assert {document.id for document in found} == {"public-0", "public-1", "public-2"}


def test_best_match_comes_first(store: Chroma) -> None:
    found = retrieve(store, QUESTION, user(AccessLevel.CUSTOMER), k=4)

    assert [str(document.id).split("-")[0] for document in found] == [*["customer"] * 3, "public"]


def test_returns_nothing_when_nothing_is_accessible(tmp_path: Path) -> None:
    secret = chunk("internal-0", QUESTION, AccessLevel.INTERNAL)
    store = build_index([secret], WordEmbeddings(), "words", tmp_path)

    assert retrieve(store, QUESTION, user(AccessLevel.PUBLIC)) == []


def test_being_a_reviewer_does_not_raise_the_level(store: Chroma) -> None:
    reviewer = User(id="reviewer", level=AccessLevel.PUBLIC, is_reviewer=True)

    found = retrieve(store, QUESTION, reviewer, k=16)

    assert {document.metadata["access"] for document in found} == {AccessLevel.PUBLIC.value}


def test_the_translation_finds_what_the_question_misses(tmp_path: Path) -> None:
    chunks = [
        chunk("english", "automatic captions are not sufficient", AccessLevel.PUBLIC),
        *(chunk(f"law-{n}", "requisitos da lei", AccessLevel.PUBLIC) for n in range(4)),
    ]
    store = build_index(chunks, WordEmbeddings(), "words", tmp_path)
    question, translation = "requisitos da legenda", "automatic captions"
    public = user(AccessLevel.PUBLIC)

    assert "english" not in {item.id for item in retrieve(store, question, public)}
    found = [item.id for item in retrieve(store, question, public, translation)]

    assert "english" in found
    assert len(found) == len(set(found)) == 4


def test_a_match_in_both_searches_comes_first(tmp_path: Path) -> None:
    chunks = [
        chunk("question", "legenda", AccessLevel.PUBLIC),
        chunk("translation", "caption", AccessLevel.PUBLIC),
        chunk("both", "legenda caption", AccessLevel.PUBLIC),
        # Weak matches that fill both lists, so each of the first two is only in its own.
        *(chunk(f"weak-{n}", "legenda caption a b c d e f", AccessLevel.PUBLIC) for n in range(20)),
    ]
    store = build_index(chunks, WordEmbeddings(), "words", tmp_path)

    found = retrieve(store, "legenda", user(AccessLevel.PUBLIC), "caption")

    assert found[0].id == "both"


@pytest.mark.parametrize("level", list(AccessLevel))
def test_the_translation_does_not_open_restricted_chunks(store: Chroma, level: AccessLevel) -> None:
    """The model writes the translation, so a user can influence it."""
    found = retrieve(store, "basics", user(level), "caption error rate", k=16)

    assert found
    assert all(document.metadata["access"] <= level for document in found)
