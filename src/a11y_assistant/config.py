"""Application settings, read from the environment and an optional .env file."""

from enum import StrEnum
from typing import Any, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


# OpenAI is absent on purpose: the user has to choose that model.
DEFAULT_MODELS = {
    Provider.ANTHROPIC: "claude-opus-5-6",
    Provider.OLLAMA: "qwen3:8b",
}


def _default_model(values: dict[str, Any]) -> str:
    return DEFAULT_MODELS.get(values.get("llm_provider", Provider.ANTHROPIC), "")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="A11Y_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    llm_provider: Provider = Provider.ANTHROPIC
    # Each default depends on the fields already validated above it.
    llm_model: str = Field(default_factory=_default_model)
    judge_model: str = Field(default_factory=lambda values: str(values.get("llm_model", "")))

    @model_validator(mode="after")
    def _require_model(self) -> Self:
        if not self.llm_model:
            raise ValueError(f"set A11Y_LLM_MODEL to use the {self.llm_provider} provider")
        return self
