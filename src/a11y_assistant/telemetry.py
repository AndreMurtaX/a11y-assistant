"""What each run did, how long it took and what it cost, kept in a local SQLite file.

Questions and answers are not stored here: they may contain personal data.
"""

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, fields
from math import ceil
from pathlib import Path
from sqlite3 import Connection, Row, connect
from typing import Any, NamedTuple

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from a11y_assistant.config import Provider

MILLION = 1_000_000


class Price(NamedTuple):
    """US dollars per million tokens."""

    input: float
    output: float


# Anthropic list prices, checked in December 2026. A model that is not here has an
# unknown cost, which is reported as unknown and never as zero.
PRICES = {
    "claude-opus-5-6": Price(4, 20),
    "claude-opus-5-5": Price(4, 20),
    "claude-sonnet-5-6": Price(2, 10),
    "claude-sonnet-5-5": Price(2, 10),
}
LOCAL = Price(0, 0)


class UsageMeter(BaseCallbackHandler):
    """Adds up the tokens of every model call in one run."""

    def __init__(self, provider: Provider) -> None:
        self._local = provider is Provider.OLLAMA
        self._priced_calls = 0
        self._cost = 0.0
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def cost(self) -> float | None:
        """None as soon as one call has no known cost: a partial sum would mislead."""
        return self._cost if self._priced_calls == self.calls else None

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any
    ) -> None:
        self.calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        generation = response.generations[0][0]
        if not isinstance(generation, ChatGeneration):
            return
        message = generation.message
        if not isinstance(message, AIMessage) or message.usage_metadata is None:
            return
        used = message.usage_metadata
        self.input_tokens += used["input_tokens"]
        self.output_tokens += used["output_tokens"]
        name = message.response_metadata.get("model_name", "")
        price = LOCAL if self._local else PRICES.get(name)
        if price is not None:
            self._priced_calls += 1
            self._cost += (
                used["input_tokens"] * price.input + used["output_tokens"] * price.output
            ) / MILLION


@dataclass(frozen=True, slots=True)
class Run:
    started_at: str
    thread_id: str
    # Who asked, or who reviewed.
    user_id: str
    action: str
    status: str
    path: list[str]
    latency_s: float
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


COLUMNS = [field.name for field in fields(Run)]


def record(path: Path, run: Run) -> None:
    values = asdict(run) | {"path": json.dumps(run.path)}
    marks = ", ".join(f":{name}" for name in COLUMNS)
    with _database(path) as database:
        # Only our own column names are formatted in. Values go through parameters.
        database.execute(f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({marks})", values)  # noqa: S608


def load_runs(path: Path) -> list[Run]:
    if not path.exists():
        return []
    with _database(path) as database:
        rows = database.execute(f"SELECT {', '.join(COLUMNS)} FROM runs ORDER BY rowid")  # noqa: S608
        return [Run(**(dict(row) | {"path": json.loads(row["path"])})) for row in rows]


@contextmanager
def _database(path: Path) -> Iterator[Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # The inner `with` commits or rolls back. Only `closing` closes the file.
    with closing(connect(path)) as database, database:
        database.row_factory = Row
        database.execute(
            "CREATE TABLE IF NOT EXISTS runs (started_at TEXT, thread_id TEXT, user_id TEXT, "
            "action TEXT, status TEXT, path TEXT, latency_s REAL, calls INTEGER, "
            "input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL)"
        )
        yield database


def percentile(values: list[float], share: float) -> float:
    """Nearest rank: always one of the measured values."""
    return sorted(values)[max(ceil(share * len(values)), 1) - 1]


def format_report(runs: list[Run]) -> str:
    asked = [run for run in runs if run.action == "ask"]
    if not asked:
        return "No questions recorded yet."
    latencies = [run.latency_s for run in asked]
    costs = [run.cost_usd for run in runs if run.cost_usd is not None]
    unknown = len(runs) - len(costs)
    lines = [
        f"Questions: {len(asked)}    Reviews: {len(runs) - len(asked)}",
        f"Latency:   median {percentile(latencies, 0.5):.1f} s, "
        f"p95 {percentile(latencies, 0.95):.1f} s",
        f"Tokens:    {sum(run.input_tokens for run in runs)} in, "
        f"{sum(run.output_tokens for run in runs)} out, {sum(run.calls for run in runs)} calls",
        f"Cost:      US$ {sum(costs):.4f}"
        + (f", plus {unknown} runs with unknown cost" if unknown else ""),
        "",
        "Outcome of the questions:",
        *_counts(run.status for run in asked),
        "",
        "Graph paths:",
        *_counts(" > ".join(run.path) for run in runs),
    ]
    return "\n".join(lines)


def _counts(values: Iterator[str]) -> list[str]:
    return [f"  {count:>4}  {value}" for value, count in Counter(values).most_common()]
