# a11y-assistant Implementation Plan

> **For agentic workers:** executed inline as pair programming. Tasks 3, 5 and 6
> are written by André: supply signatures, failing tests and hints, then review.

**Goal:** A tested LangGraph assistant for accessibility questions with
identity-aware RAG, a judge, human approval, metrics and offline evaluation.

**Architecture:** Small modules in `src/a11y_assistant`, joined only in
`graph.py`. LLM and embeddings are injected, so unit tests use fakes.

**Spec:** `docs/superpowers/specs/2026-12-28-a11y-assistant-design.md`

## Global constraints

- Python >= 3.12. Settings use the `A11Y_` prefix.
- Each task ends with `ruff check`, `ruff format --check`, `mypy` and `pytest` green, then a commit.
- Dependencies are added in the task that first needs them.
- No network in `tests/unit`. No push until André asks.

## Review focus

1. A user with an unknown API key: 401, never a silent `public` profile (task 8).
2. A document with a missing or misspelt access level: ingestion fails (task 2).
3. The judge returns no parseable verdict: counts as rejected (task 5).
4. A review resolved twice, or for an unknown thread: 409 / 404 (task 8).
5. A question in Portuguese finds the English source (task 3, integration).

## Tasks

### 1. Skeleton
- Files: `pyproject.toml`, `src/a11y_assistant/config.py`, `tests/unit/test_config.py`, `.github/workflows/ci.yml`
- Produces: `Settings` (`llm_provider`, `llm_model`, `judge_model`), `Provider`
- [x] Defaults, override by variable, invalid provider rejected, OpenAI without a model rejected

### 2. Documents and ingestion
- Files: `access.py`, `corpus.py`, `embeddings.py`, `index.py`, `data/**/*.md`
- Produces: `AccessLevel(IntEnum)`; `User(id, level, is_reviewer)`; `load_chunks(root) -> list[Document]`; `build_index(chunks, embeddings, model, path) -> Chroma`; `open_index(embeddings, model, path) -> Chroma`
- [x] Front matter: `title`, `source`, `access`, `licence`; missing or unknown `access` raises `CorpusError`
- [x] Rebuilding the index does not duplicate chunks

### 3. Retriever (André)
- File: `retriever.py`. Consumes: `AccessLevel`, `User`, `Chroma`
- Produces: `retrieve(store, question, user, k=4) -> list[Document]`
- [x] For every level, no chunk above it is returned, even when it is the best match
- [x] Restricted matches do not use up the `k` results

### 4. LLM and prompts
- Files: `llm.py`, `prompts.py`, `steps.py`
- Produces: `make_chat_model(settings, model) -> BaseChatModel`; `classify(model, question) -> Category`; `generate(model, question, sources, feedback) -> str`; `cited_numbers(answer) -> set[int]`; `generation_messages(...)`, `judge_messages(...)`, `classifier_messages(...)`
- [x] Provider keys in `.env` reach the clients: pydantic-settings does not export them to `os.environ`
- [x] Each provider is selected by variable; source text cannot close its own delimiter
- [x] A document containing instructions stays inside the data block
- Measured with qwen3:8b, 6 attacks x 5 runs: obeyed 22/30 before repeating the task after the data, 15/30 after. Takeover attacks went to 0; subtle ones (an added link, a false claim) still pass. Report this in the README
- Same attacks with claude-opus-5-6 on 2026-12-28: obeyed 0/30. Classifier 11/11 (qwen3:8b: 11/11)
- Judge, 7 cases x 3 runs: claude-opus-5-6 21/21; qwen3:8b 18/21, missing a stray word added by an attack. The link case differs: qwen3:8b got a full URL, caught by code; Claude got one without a scheme
- Small samples, written by us: evidence, not proof. The 62-call Claude run cost US$ 0.22 at list price

### 5. Judge (André)
- File: `judge.py`. Produces: `Verdict(faithful, relevant, hallucination, feedback)`, `judge(model, question, answer, sources) -> Verdict`
- [ ] Structured output must not force `tool_choice`: current Claude models return 400. Use `method="json_schema"`
- [ ] An unparseable verdict is a rejection

### 6. Graph (André)
- File: `graph.py`. Produces: `AssistantState(TypedDict)`, `build_graph(deps, checkpointer)`
- [ ] One test per path in the diagram; at most two generations
- [ ] Interrupt lives in its own node, because a node reruns from its start on resume
- [ ] Resume works with a new process and the same SQLite file

### 7. Metrics
- File: `telemetry.py`. Produces: `record(run)`, `report(path) -> Report`
- [ ] Failed runs are recorded; unknown model price is shown as unknown, not zero

### 8. CLI and API
- Files: `cli.py`, `api.py`. Commands: `ingest`, `ask`, `review`, `report`
- [ ] `/ask` returns 200, or 202 with `thread_id` when a review is pending
- [ ] A non-reviewer gets 403 on `/reviews/{thread_id}`

### 9. Offline evaluation
- Files: `evals/dataset.jsonl` (~20 cases), `evals/run.py`
- [ ] Reports hit rate, judge approval rate and total cost; includes out-of-scope and improper-access cases

### 10. README
- [ ] Problem, Mermaid graph, decisions, how to run, measured results, limitations
