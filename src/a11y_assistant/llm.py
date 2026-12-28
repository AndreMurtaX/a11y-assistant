"""Chat model providers behind LangChain's `BaseChatModel` interface."""

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from a11y_assistant.config import Provider, Settings

# Thinking counts towards this limit, so a low value could cut an answer short.
MAX_TOKENS = 16_000
TIMEOUT_SECONDS = 120
# Ollama silently drops the start of a prompt that does not fit its context.
OLLAMA_CONTEXT = 16_384


def make_chat_model(settings: Settings, model: str) -> BaseChatModel:
    match settings.llm_provider:
        case Provider.ANTHROPIC:
            return ChatAnthropic(
                model=model,
                max_tokens=MAX_TOKENS,
                timeout=TIMEOUT_SECONDS,
                **_key(anthropic_api_key=settings.anthropic_api_key),
            )
        case Provider.OPENAI:
            return ChatOpenAI(
                model=model, timeout=TIMEOUT_SECONDS, **_key(api_key=settings.openai_api_key)
            )
        case Provider.OLLAMA:
            return ChatOllama(
                model=model,
                num_ctx=OLLAMA_CONTEXT,
                reasoning=False,
                client_kwargs={"timeout": TIMEOUT_SECONDS},
            )


def _key(**values: SecretStr | None) -> dict[str, Any]:
    """Leave out a missing key, so that the client can report it in its own way."""
    return {name: value for name, value in values.items() if value is not None}
