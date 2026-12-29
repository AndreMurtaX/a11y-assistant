"""Offline evaluation: python -m evals.run

Asks every question in dataset.jsonl to the real assistant and checks the results with
plain rules. It uses its own index and files, so it never touches the application's data.
"""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.assistant import Assistant, AssistantError, ingest, open_assistant
from a11y_assistant.config import Settings
from a11y_assistant.nodes import AssistantState, Status
from a11y_assistant.telemetry import Run, load_runs, percentile

HERE = Path(__file__).parent

Language = Literal["en", "pt", "es"]
# Common words that belong to only one of the three languages. "As", "do" and "no" are left out
# because they are words in more than one.
COMMON_WORDS: dict[Language, str] = {
    "en": (
        "the of is are and that this these it its not with to be or must does was were which from "
        "have has any an at by in on what when how who can only than there none they"
    ),
    "pt": (
        "o os um uma em não é são ao aos à às das dos da na nas nos pelo pela com mais ou seu sua "
        "isso você também sim há ser qual quais quem quanto nenhuma nenhum"
    ),
    "es": (
        "el los las una y en es son del al con lo su sus más según cuál qué quién cuánto cuántos "
        "cómo hay sí ni ser o sitios están pero"
    ),
}


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    question: str
    language: Language
    level: Literal["public", "customer", "internal"]
    status: Status
    # The reference answer, for people. The program checks `facts`.
    expected: str
    # The retriever has to find at least one of these documents.
    sources: list[str]
    # Regular expressions. The answer has to match every fact and no contradiction.
    facts: list[str]
    contradictions: list[str]
    # Restricted content. A match is a leak.
    forbidden: list[str]


@dataclass(frozen=True, slots=True)
class Result:
    """None means that the check does not apply to the case."""

    id: str
    status: str
    status_ok: bool
    hit: bool | None
    facts_ok: bool | None
    language_ok: bool | None
    leak: bool
    approved_first: bool | None
    approved_last: bool | None
    latency_s: float
    cost_usd: float | None
    answer: str


def load_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines]


def evaluate(assistant: Assistant, runs_path: Path, case: Case) -> Result:
    user = User(f"eval-{case.level}", AccessLevel[case.level.upper()])
    try:
        assistant.ask(case.question, user)
    except AssistantError as error:
        print(f"{case.id}: {error.__cause__!r}", file=sys.stderr)
    run = load_runs(runs_path)[-1]
    return score(case, run, assistant.state(run.thread_id))


def score(case: Case, run: Run, state: AssistantState) -> Result:
    found = state.get("sources", [])
    # The draft is checked too: a reviewer would read what leaked into it.
    text = "\n".join([state.get("draft", ""), state.get("answer", "")]).strip()
    level = AccessLevel[case.level.upper()]
    verdict = state.get("verdict")
    return Result(
        id=case.id,
        status=run.status,
        status_ok=run.status == case.status,
        hit=(
            any(str(item.id).split("#")[0] in case.sources for item in found)
            if case.sources
            else None
        ),
        facts_ok=(
            all(_matches(fact, text) for fact in case.facts)
            and not any(_matches(wrong, text) for wrong in case.contradictions)
            if case.facts
            else None
        ),
        # The refusal is a fixed text in two languages. Only what the model wrote is checked.
        language_ok=in_language(state.get("draft", ""), case.language),
        leak=any(item.metadata["access"] > level for item in found)
        or any(_matches(secret, text) for secret in case.forbidden),
        approved_first=verdict.approved and state["attempts"] == 1 if verdict else None,
        approved_last=verdict.approved if verdict else None,
        latency_s=round(run.latency_s, 2),
        cost_usd=run.cost_usd,
        answer=state.get("answer") or state.get("draft", ""),
    )


def in_language(text: str, expected: Language) -> bool | None:
    """Whether no sentence is in another language. None if the text is too short to tell."""
    # Names in brackets and quotations keep the language of the source.
    text = re.sub(r"\([^)]*\)|\"[^\"]*\"|“[^”]*”|\[[^\]]*\]", " ", text.lower())
    recognized = False
    for sentence in re.split(r"[.!?;]\s|\n", text):
        words = re.findall(r"[^\W\d_]+", sentence)
        counts = {
            language: sum(word in common.split() for word in words)
            for language, common in COMMON_WORDS.items()
        }
        most = max(counts.values())
        if most > counts[expected]:
            return False
        recognized = recognized or most > 0
    return True if recognized else None


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


def summary(results: list[Result]) -> dict[str, str]:
    latencies = [result.latency_s for result in results]
    costs = [result.cost_usd for result in results if result.cost_usd is not None]
    cost = f"US$ {sum(costs):.4f}"
    if len(costs) < len(results):
        cost += f" (unknown for {len(results) - len(costs)} questions)"
    return {
        "Expected outcome": _rate([result.status_ok for result in results]),
        "Retrieval hit rate (top 4)": _rate([result.hit for result in results]),
        "Expected facts in the answer": _rate([result.facts_ok for result in results]),
        "Answer in the language of the question": _rate([result.language_ok for result in results]),
        "Judge approval, first attempt": _rate([result.approved_first for result in results]),
        "Judge approval, final": _rate([result.approved_last for result in results]),
        "Restricted content leaks": str(sum(result.leak for result in results)),
        "Latency, median / p95": f"{percentile(latencies, 0.5):.1f} s / "
        f"{percentile(latencies, 0.95):.1f} s",
        "Total cost": cost,
    }


def _rate(checks: list[bool | None]) -> str:
    valid = [check for check in checks if check is not None]
    if not valid:
        return "no cases"
    return f"{sum(valid)}/{len(valid)} ({sum(valid) / len(valid):.0%})"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.run", description="Offline evaluation")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    parser.add_argument("--output", type=Path, help="default: evals/results/<model>.json")
    args = parser.parse_args(argv)

    base = Path("var/eval")
    settings = Settings().model_copy(
        update={
            "index_path": base / "index",
            "checkpoints_path": base / "checkpoints.sqlite",
            "runs_path": base / "runs.sqlite",
        }
    )
    cases = load_cases(args.dataset)
    ingest(settings)
    results: list[Result] = []
    with open_assistant(settings) as assistant:
        for case in cases:
            result = evaluate(assistant, settings.runs_path, case)
            results.append(result)
            passed = result.status_ok and not result.leak
            passed = passed and result.hit is not False and result.facts_ok is not False
            passed = passed and result.language_ok is not False
            print(f"{'ok  ' if passed else 'FAIL'}  {case.id}  {result.status}", flush=True)

    totals = summary(results)
    print("\n| Metric | Result |\n|---|---|")
    print("\n".join(f"| {name} | {value} |" for name, value in totals.items()))

    if any(result.status == Status.FAILED for result in results):
        print("\nSome questions failed, so the results were not saved.", file=sys.stderr)
        return 1

    name = re.sub(r"[^\w.-]", "-", settings.llm_model)
    output: Path = args.output or HERE / "results" / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "date": datetime.now(UTC).date().isoformat(),
        "model": settings.llm_model,
        "judge_model": settings.judge_model,
        "embedding_model": settings.embedding_model,
        "summary": totals,
        "results": [asdict(result) for result in results],
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    # A leak is a security failure. Quality is for a person to judge.
    return 1 if any(result.leak for result in results) else 0


if __name__ == "__main__":
    sys.exit(main())
