"""Deterministic stand-ins for the services that need a model."""

import json
import re
from typing import Any
from zlib import crc32

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from a11y_assistant.access import AccessLevel


def classification(
    category: str,
    translation: str = "",
    *,
    legal_or_medical: bool = False,
    whose_case: str = "general",
) -> str:
    return json.dumps(
        {
            "subject": "videos",
            "legal_or_medical": legal_or_medical,
            "whose_case": whose_case,
            "category": category,
            "translation": translation,
        }
    )


IN_SCOPE = classification("in_scope")
SENSITIVE = classification("sensitive")
OUT_OF_SCOPE = classification("out_of_scope")


def verdict(*, good: bool) -> str:
    return json.dumps(
        {"faithful": good, "relevant": True, "hallucination": False, "feedback": "Cite it."}
    )


GOOD, BAD = verdict(good=True), verdict(good=False)


def source(level: AccessLevel) -> Document:
    metadata = {"title": "Guide", "section": "Intro", "source": "url", "access": level.value}
    return Document(id=level.name, page_content="captions are required", metadata=metadata)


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


class ScriptedChatModel(BaseChatModel):
    """Answers with prepared replies, in order, and remembers what it was asked."""

    replies: list[str]
    prompts: list[list[BaseMessage]] = Field(default_factory=list)
    model_name: str = "claude-opus-5-6"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.prompts.append(messages)
        reply = AIMessage(
            content=self.replies.pop(0),
            response_metadata={"model_name": self.model_name},
            usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, Any]:
        # The other method forces a tool call, which current Claude models reject.
        assert kwargs.get("method") == "json_schema"
        assert isinstance(schema, type)
        assert issubclass(schema, BaseModel)
        return self | PydanticOutputParser(pydantic_object=schema)
