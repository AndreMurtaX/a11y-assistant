from pathlib import Path

import pytest

from a11y_assistant.access import AccessLevel
from a11y_assistant.corpus import CHUNK_SIZE, CorpusError, load_chunks

VALID = """---
title: Captions guide
source: https://example.com/captions
access: customer
licence: MIT
---

## Delivery

Two business days.

## Quality

Reviewed by a person.
"""


def write(root: Path, text: str, name: str = "customer/guide.md") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_each_section_becomes_a_chunk_with_its_metadata(tmp_path: Path) -> None:
    write(tmp_path, VALID)

    first, second = load_chunks(tmp_path)

    assert first.id == "customer/guide.md#0"
    assert first.page_content == "Captions guide: Delivery\n\nTwo business days."
    assert first.metadata == {
        "title": "Captions guide",
        "section": "Delivery",
        "source": "https://example.com/captions",
        "access": AccessLevel.CUSTOMER.value,
    }
    assert second.id == "customer/guide.md#1"


def test_long_sections_are_split_and_keep_their_access_level(tmp_path: Path) -> None:
    write(tmp_path, VALID.replace("Two business days.", "Two business days. " * 200))

    chunks = load_chunks(tmp_path)

    assert len(chunks) > 2
    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)
    assert {chunk.metadata["access"] for chunk in chunks} == {AccessLevel.CUSTOMER.value}
    assert len({chunk.id for chunk in chunks}) == len(chunks)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param(VALID.replace("access: customer\n", ""), "access", id="missing level"),
        pytest.param(VALID.replace("access: customer", "access: custumer"), "access", id="typo"),
        pytest.param(VALID.replace("access: customer", "access: 1"), "access", id="number"),
        pytest.param(VALID.replace("access:", "acess: public\naccess:"), "acess", id="extra key"),
        pytest.param("## Delivery\n\nNo header.\n", "front matter", id="no front matter"),
        pytest.param(VALID.split("## Delivery")[0], "no text", id="no text"),
        pytest.param(VALID.replace("## Delivery", "Delivery"), "before", id="text before heading"),
        pytest.param(VALID.replace("title: Captions", "title: [Captions"), "YAML", id="bad YAML"),
    ],
)
def test_invalid_documents_stop_the_ingestion(tmp_path: Path, text: str, reason: str) -> None:
    path = write(tmp_path, text)

    with pytest.raises(CorpusError, match=reason) as error:
        load_chunks(tmp_path)

    assert path.name in str(error.value)


def test_folder_and_declared_level_must_agree(tmp_path: Path) -> None:
    """Catches an internal document saved or labelled in the wrong place."""
    write(tmp_path, VALID.replace("access: customer", "access: public"), "internal/guide.md")

    with pytest.raises(CorpusError, match="internal"):
        load_chunks(tmp_path)


def test_empty_corpus_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="no documents"):
        load_chunks(tmp_path)


def test_bundled_corpus_is_valid_and_covers_every_level() -> None:
    chunks = load_chunks(Path(__file__).parents[2] / "data")

    assert {chunk.metadata["access"] for chunk in chunks} == {level.value for level in AccessLevel}
