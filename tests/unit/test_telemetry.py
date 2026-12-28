from pathlib import Path

import pytest
from langchain_core.outputs import ChatGeneration, LLMResult

from a11y_assistant.config import Provider
from a11y_assistant.telemetry import Run, UsageMeter, format_report, load_runs, percentile, record
from tests.fakes import ScriptedChatModel


def a_run(**changes: object) -> Run:
    values: dict[str, object] = {
        "started_at": "2026-12-28T10:00:00+00:00",
        "thread_id": "t1",
        "user_id": "ana",
        "action": "ask",
        "status": "answered",
        "path": ["classify", "respond"],
        "latency_s": 2.0,
        "calls": 3,
        "input_tokens": 1000,
        "output_tokens": 100,
        "cost_usd": 0.01,
    }
    return Run(**(values | changes))  # type: ignore[arg-type]


def meter_after(provider: Provider, *models: str) -> UsageMeter:
    meter = UsageMeter(provider)
    for name in models:
        ScriptedChatModel(replies=["ok"], model_name=name).invoke("hi", {"callbacks": [meter]})
    return meter


def test_cost_adds_input_and_output_prices() -> None:
    meter = meter_after(Provider.ANTHROPIC, "claude-opus-5-6", "claude-sonnet-5-6")

    assert (meter.calls, meter.input_tokens, meter.output_tokens) == (2, 2000, 200)
    # 1000 in and 100 out each: 0.004 + 0.002 for Opus, 0.002 + 0.001 for Sonnet.
    assert meter.cost == pytest.approx(0.009)


def test_one_unpriced_model_makes_the_cost_unknown() -> None:
    meter = meter_after(Provider.OPENAI, "claude-opus-5-6", "some-new-model")

    assert meter.cost is None
    assert meter.input_tokens == 2000


def test_a_call_that_failed_makes_the_cost_unknown() -> None:
    meter = UsageMeter(Provider.ANTHROPIC)
    with pytest.raises(IndexError):
        ScriptedChatModel(replies=[]).invoke("hi", {"callbacks": [meter]})

    assert meter.cost is None


def test_a_reply_without_token_counts_makes_the_cost_unknown() -> None:
    meter = UsageMeter(Provider.ANTHROPIC)
    meter.on_chat_model_start({}, [[]])
    empty = ChatGeneration.model_validate({"message": {"type": "ai", "content": "ok"}})
    meter.on_llm_end(LLMResult(generations=[[empty]]))

    assert meter.cost is None


def test_local_models_cost_nothing_and_so_does_a_run_without_calls() -> None:
    assert meter_after(Provider.OLLAMA, "qwen3:8b").cost == 0
    assert UsageMeter(Provider.ANTHROPIC).cost == 0


def test_runs_are_read_back_as_they_were_saved(tmp_path: Path) -> None:
    file = tmp_path / "new" / "runs.sqlite"
    runs = [a_run(), a_run(cost_usd=None, status="failed", path=[])]
    for run in runs:
        record(file, run)

    assert load_runs(file) == runs


def test_the_report_shows_unknown_costs_as_unknown() -> None:
    report = format_report(
        [
            a_run(),
            a_run(cost_usd=None),
            a_run(action="review", latency_s=99.0, path=["human_review"]),
        ]
    )

    assert "Questions: 2    Reviews: 1" in report
    assert "US$ 0.0200, plus 1 runs with unknown cost" in report
    assert "2  classify > respond" in report
    # The time of a review is not the time a user waited for a model.
    assert "p95 2.0 s" in report


def test_the_report_works_without_runs(tmp_path: Path) -> None:
    assert format_report(load_runs(tmp_path / "missing.sqlite")) == "No questions recorded yet."


@pytest.mark.parametrize(("share", "expected"), [(0.5, 2), (0.95, 4), (0.0, 1)])
def test_percentile(share: float, expected: float) -> None:
    assert percentile([4, 1, 3, 2], share) == expected
