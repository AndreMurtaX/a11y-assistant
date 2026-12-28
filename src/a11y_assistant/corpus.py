"""Turns Markdown files into chunks that carry their access level."""

import re
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, ConfigDict, ValidationError

from a11y_assistant.access import AccessLevel

CHUNK_SIZE = 1000
FRONT_MATTER = re.compile(r"\A---\n(?P<header>.*?)\n---\n(?P<body>.*)\Z", re.DOTALL)
SECTION = re.compile(r"^## (?P<name>.+)$", re.MULTILINE)


class CorpusError(ValueError):
    """A document cannot be trusted, so nothing is ingested."""


class FrontMatter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    source: str
    # No default: a document without a level must fail, not become public.
    access: Literal["public", "customer", "internal"]
    licence: str
    notice: str = ""


def load_chunks(root: Path) -> list[Document]:
    """Read every Markdown file under `root`. One bad file stops the whole load."""
    paths = sorted(root.rglob("*.md"))
    if not paths:
        raise CorpusError(f"no documents found in {root}")
    return [chunk for path in paths for chunk in _load_file(path, root)]


def _load_file(path: Path, root: Path) -> list[Document]:
    match = FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise CorpusError(f"{path}: front matter not found")
    try:
        header = FrontMatter.model_validate(yaml.safe_load(match["header"]))
    except yaml.YAMLError as error:
        raise CorpusError(f"{path}: invalid YAML: {error}") from error
    except ValidationError as error:
        raise CorpusError(f"{path}: {error}") from error

    relative = path.relative_to(root)
    if relative.parts[0] != header.access:
        raise CorpusError(
            f"{path}: declared {header.access}, but stored in the {relative.parts[0]} folder"
        )

    chunks: list[Document] = []
    for section, text in _sections(match["body"], path):
        # The heading goes into the text so that the embedding sees the topic.
        prefix = f"{header.title}: {section}\n\n"
        for part in _split(text, CHUNK_SIZE - len(prefix)):
            chunks.append(
                Document(
                    id=f"{relative.as_posix()}#{len(chunks)}",
                    page_content=prefix + part,
                    metadata={
                        "title": header.title,
                        "section": section,
                        "source": header.source,
                        "access": AccessLevel[header.access.upper()].value,
                    },
                )
            )
    if not chunks:
        raise CorpusError(f"{path}: no text under a '## ' heading")
    return chunks


def _sections(body: str, path: Path) -> list[tuple[str, str]]:
    # re.split with one group alternates: text before, name, text, name, text...
    before, *parts = SECTION.split(body)
    if before.strip():
        raise CorpusError(f"{path}: text before the first '## ' heading would be lost")
    return list(zip(parts[::2], parts[1::2], strict=True))


def _split(text: str, size: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
    return splitter.split_text(text)
