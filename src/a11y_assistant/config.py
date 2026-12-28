"""Application settings, read from the environment and an optional .env file."""

from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class EmbeddingProvider(StrEnum):
    FASTEMBED = "fastembed"
    OLLAMA = "ollama"
    OPENAI = "openai"


# OpenAI is absent on purpose: the user has to choose that model.
DEFAULT_MODELS = {
    Provider.ANTHROPIC: "claude-opus-5-6",
    Provider.OLLAMA: "qwen3:8b",
}

DEFAULT_EMBEDDING_MODELS = {
    EmbeddingProvider.FASTEMBED: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    EmbeddingProvider.OLLAMA: "nomic-embed-text",
    EmbeddingProvider.OPENAI: "text-embedding-3-small",
}


def _default_model(values: dict[str, Any]) -> str:
    return DEFAULT_MODELS.get(values.get("llm_provider", Provider.ANTHROPIC), "")


def _default_embedding_model(values: dict[str, Any]) -> str:
    provider = values.get("embedding_provider", EmbeddingProvider.FASTEMBED)
    return DEFAULT_EMBEDDING_MODELS[provider]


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

    embedding_provider: EmbeddingProvider = EmbeddingProvider.FASTEMBED
    embedding_model: str = Field(default_factory=_default_embedding_model)

    # The usual variable names, without our prefix. SecretStr hides the value in logs.
    anthropic_api_key: SecretStr | None = Field(None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(None, validation_alias="OPENAI_API_KEY")

    documents_path: Path = Path("data")
    index_path: Path = Path("var/index")
    models_path: Path = Path("var/models")
    checkpoints_path: Path = Path("var/checkpoints.sqlite")
    runs_path: Path = Path("var/runs.sqlite")
    users_path: Path = Path("var/users.json")

    @model_validator(mode="after")
    def _require_model(self) -> Self:
        if not self.llm_model:
            raise ValueError(f"set A11Y_LLM_MODEL to use the {self.llm_provider} provider")
        return self
