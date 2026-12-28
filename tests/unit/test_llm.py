from pathlib import Path

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from a11y_assistant.config import Settings
from a11y_assistant.llm import make_chat_model


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("anthropic", ChatAnthropic), ("openai", ChatOpenAI), ("ollama", ChatOllama)],
)
def test_the_provider_is_chosen_by_variable(
    monkeypatch: pytest.MonkeyPatch, provider: str, expected: type[BaseChatModel]
) -> None:
    monkeypatch.setenv("A11Y_LLM_PROVIDER", provider)
    monkeypatch.setenv("A11Y_LLM_MODEL", "main-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder")
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")

    settings = Settings()
    model = make_chat_model(settings, settings.llm_model)

    assert isinstance(model, expected)
    assert model._get_ls_params()["ls_model_name"] == "main-model"


def test_keys_from_dotenv_reach_the_client(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=from-dotenv\n", encoding="utf-8")

    model = make_chat_model(Settings(), "main-model")

    assert isinstance(model, ChatAnthropic)
    assert model.anthropic_api_key.get_secret_value() == "from-dotenv"


def test_keys_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "do-not-log-me")

    assert "do-not-log-me" not in repr(Settings())
