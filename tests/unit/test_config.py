import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from a11y_assistant.config import Provider, Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's own variables and .env file out of the tests."""
    for name in [name for name in os.environ if name.upper().startswith("A11Y_")]:
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def test_defaults_to_anthropic() -> None:
    settings = Settings()

    assert settings.llm_provider is Provider.ANTHROPIC
    assert settings.llm_model == "claude-opus-5-6"


def test_judge_uses_the_main_model_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_LLM_MODEL", "some-model")

    assert Settings().judge_model == "some-model"


def test_judge_can_use_its_own_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_JUDGE_MODEL", "judge-model")

    settings = Settings()

    assert settings.judge_model == "judge-model"
    assert settings.llm_model == "claude-opus-5-6"


def test_ollama_has_a_default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_LLM_PROVIDER", "ollama")

    assert Settings().llm_model == "qwen3:8b"


def test_openai_requires_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_LLM_PROVIDER", "openai")

    with pytest.raises(ValidationError, match="A11Y_LLM_MODEL"):
        Settings()


def test_unknown_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_LLM_PROVIDER", "antropic")

    with pytest.raises(ValidationError, match="llm_provider"):
        Settings()


def test_empty_variable_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A11Y_LLM_MODEL", "")

    assert Settings().llm_model == "claude-opus-5-6"


def test_reads_dotenv_but_the_environment_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(
        "A11Y_LLM_MODEL=from-file\nA11Y_JUDGE_MODEL=judge-from-file\n", encoding="utf-8"
    )
    monkeypatch.setenv("A11Y_LLM_MODEL", "from-environment")

    settings = Settings()

    assert settings.llm_model == "from-environment"
    assert settings.judge_model == "judge-from-file"


def test_other_variables_in_dotenv_are_allowed(tmp_path: Path) -> None:
    """Provider keys such as ANTHROPIC_API_KEY share the same .env file."""
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=placeholder\n", encoding="utf-8")

    assert Settings().llm_provider is Provider.ANTHROPIC


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("fastembed", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
        ("ollama", "nomic-embed-text"),
        ("openai", "text-embedding-3-small"),
    ],
)
def test_each_embedding_provider_has_a_default_model(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    monkeypatch.setenv("A11Y_EMBEDDING_PROVIDER", provider)

    assert Settings().embedding_model == model
