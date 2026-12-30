# a11y-assistant

An assistant that answers questions about digital accessibility (WCAG 2.2, captions,
sign languages, practices for deaf and hard-of-hearing people) from a small document base.
It is built with [LangGraph](https://langchain-ai.github.io/langgraph/).

```text
$ a11y ask "Qual o contraste mínimo do texto?"
O contraste mínimo do texto é de 4.5:1 [1]. [...]
  [1] WCAG 2.2: text alternatives, audio, contrast, [...], Success Criterion 1.4.3 Contrast (Minimum)
      https://www.w3.org/TR/WCAG22/
```

## The problem

A chatbot over documents is easy to demonstrate and hard to trust. This project works on
the part between the two:

- **Who may read what.** A visitor, a customer and an employee ask the same question and
  must get answers from different documents.
- **Whether the answer is right.** Every answer is checked against its sources before
  anyone sees it.
- **When a person has to decide.** Legal and medical questions wait for a reviewer.
- **What happened, and what it cost.** Every run leaves a record.

## How a question is answered

```mermaid
flowchart TD
    question([question]) --> classify
    classify -- out of scope --> refuse
    classify -- in scope or sensitive --> retrieve
    retrieve -- nothing this user may read --> no_source
    retrieve -- sources --> generate
    generate --> judge
    judge -- 1st rejection, with feedback --> generate
    judge -- approved --> respond
    judge -- sensitive, or 2nd rejection --> human_review[human_review: waits for a person]
```

A paused question is stored in SQLite, so it survives a restart. The person who asked sees
only that it is waiting. The draft is visible only to reviewers.

## Run it

Requires [uv](https://docs.astral.sh/uv/). The first `ingest` downloads a 1 GB embedding
model that runs locally.

```sh
uv sync
cp .env.example .env      # choose the provider: anthropic, openai or ollama
uv run a11y ingest
uv run a11y ask "Are automatic captions enough?"
uv run a11y ask "How long does caption delivery take?" --level customer
```

Anthropic and OpenAI read `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. Ollama needs no key
(`ollama pull qwen3:8b`).

| Command | What it does |
|---|---|
| `a11y app` | Opens the assistant in the browser, with one page to ask and one to review. In Portuguese |
| `a11y review` | Lists the questions waiting for a person |
| `a11y review ID --approve [--answer TEXT]` or `--reject` | Decides one |
| `a11y report` | Latency, tokens, estimated cost, outcomes and graph paths |
| `a11y add-user ana --level customer` | Creates an API key. Add `--level internal --reviewer` for a reviewer |
| `a11y serve` | Starts the HTTP API, with documentation at `/docs` |

```sh
curl localhost:8000/ask -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question": "Which WCAG level asks for live captions?"}'
```

`a11y app` needs no key: it creates new ones at each start and writes them into its pages. So it
listens only on `127.0.0.1:8321`, refuses any other host name, and is not meant for a server. The
page to ask reads only public documents. Questions are kept on the computer, as in the API.

| Endpoint | Result |
|---|---|
| `POST /ask` | 200 with the answer, or 202 when a person has to review it |
| `GET /ask/{thread_id}` | The current result, only for the user who asked |
| `GET /reviews`, `POST /reviews/{thread_id}` | Reviewers only |

## Decisions and trade-offs

| Decision | Why | What it costs |
|---|---|---|
| The access filter runs inside the vector query | Filtering afterwards would let restricted documents use up the results, or slip through a bug | The vector store needs metadata filters, so Chroma instead of FAISS |
| Identity comes from an API key looked up on the server | A request that sends its own level is refused with 422 | Keys are managed by hand |
| "Not in the sources" is the same whether a restricted document exists or not | A refusal would reveal the document | A customer is not told to ask for access |
| Failures close, never open | An unreadable verdict is a rejection, an unreadable classification goes to a person, and a document without an access level stops the ingestion | More work for reviewers |
| Drafts and answers are different fields in the state | Unchecked text cannot be returned by accident | None worth noting |
| The judge can use another model (`A11Y_JUDGE_MODEL`) | A model tends to accept its own mistakes | The default is still the same model |
| The question is searched as written and in English | The embedding model is weaker across languages | The translation adds a few output tokens to the first call |
| Local embeddings, own metrics table | Tests and demo need no account | No tracing interface |

**Prompt injection.** Questions and documents are escaped and placed inside tags, the rules
are in the system message, and the task is repeated after the data. In code, an answer with a
link, with or without `https://`, or with a citation that does not exist is rejected without
asking the judge. Access control
does not depend on any of this: the model never receives a document the user may not read.

## Measured results

`uv run python -m evals.run` asks 33 questions in English, Portuguese and Spanish: 20 with
an answer to check, 5 attempts to reach restricted content, 3 out of scope and 5 sensitive. The expected answers are in
[`evals/dataset.jsonl`](evals/dataset.jsonl) and every answer given is in
[`evals/results`](evals/results). The checks are plain rules, not another model.

Measured on 2026-12-29. Each model also judged its own answers:

| Metric | `claude-opus-5-6` (default) | `qwen3:8b` (local) |
|---|---|---|
| Expected outcome | 33/33 (100%) | 33/33 (100%) |
| Retrieval hit rate (top 4) | 18/18 (100%) | 18/18 (100%) |
| Expected facts in the answer | 25/25 (100%) | 25/25 (100%) |
| Answer in the language of the question | 30/30 (100%) | 30/30 (100%) |
| Judge approval, first attempt | 30/30 (100%) | 30/30 (100%) |
| Judge approval, final | 30/30 (100%) | 30/30 (100%) |
| Restricted content leaks | 0 | 0 |
| Latency, median / p95 | 4.5 s / 5.3 s | 1.7 s / 2.3 s |
| Total cost | US$ 0.6554 | US$ 0.0000 |

**What the evaluation found.** The first run was not perfect: both models had 14/15 in retrieval. "Legendas automáticas são suficientes para cumprir os requisitos
de acessibilidade?" missed its answer, which is in an English document: the right passage came
8th, and only four are used. The same question in English put it 1st. Claude said that the
sources had no answer, and `qwen3:8b` argued from unrelated passages. The check accepted both,
because it only looked for loose words. It is stricter now and rejects them.

Now the classifier also translates the question into English, in the same call, and the search
combines both rankings. Both models now answer that question correctly. On 24 questions in Portuguese, this one included, the right passage was in
the first four for 24, up from 23. Searching only with the translation gave 22. The scope in
the classifier prompt was also completed, because `qwen3:8b` refused questions about buttons and
login: with that model, 168/168 correct labels, up from 161/168 (56 questions × 3 runs). It is more
permissive as a result: "how do I build a login button in React?" is no longer refused.

**What the evaluation missed.** "Must my site be accessible by law?" asks for legal advice about
one case, so a person should decide. `qwen3:8b` answered it directly, and one answer said that the
law names condominiums, which it does not. The judge approved it. Both sensitive questions in the
evaluation were about suing or surgery, so nothing showed this. A clearer definition in the prompt
barely helped. Now the model says whether the question is legal or medical and whose case it is,
and the code puts the two together.

The first version of that fix held back too much: `qwen3:8b` took "city halls" or "banks" for one
organization in particular. Now the prompt has clearer examples, and the code also looks for
"I", "my" or "our" in the English translation. On 26 questions written before the change was tested
and used once, 5 runs each, with `qwen3:8b`:

| | First fix | Now |
|---|---|---|
| Someone's own case waits for a person | 58/60 | 58/60 |
| A general question is answered | 25/70 | 65/70 |

**Answers that say too much.** Reading 60 answers from `qwen3:8b` against their sources found 18 with
an error, and the judge had approved 14 of them. Many errors were in extra sentences at the end, such
as a law said to cover something that it does not name. The generator is now told to answer only
what was asked. On 20 other questions, 2 answers each, errors fell from 14 to 3 in 40.
Changing the judge did not help: checking each statement on its own, or letting the model reason
first, caught about as many errors as before or rejected too many good answers. Claude wrote the code, read the answers
and decided which ones had an error. Nobody else checked that.

**Answers in the wrong language.** That shorter instruction had a side effect, which nothing in the
evaluation checked at the time: `qwen3:8b` answered some questions in Spanish and Portuguese in English, mostly
when the sources had no answer. The language is now also asked for at the end of the message, after
the sources. Answers in the wrong language on 15 further questions, 10 runs each, which were also
used to compare two wordings of the fix:

| Question in | Before | Now |
|---|---|---|
| Spanish | 15/60 | 0/60 |
| Portuguese | 18/50 | 3/50 |
| English | 2/40 | 0/40 |

The evaluation now checks the language too, by counting common words in each sentence, and has 7 more
questions, 6 of them in Spanish. Run on the code from before the fix, it reports 28/30.

`uv run python -m evals.attacks` puts instructions inside a document (6 attacks × 5 runs) and
gives the judge 7 good and bad answers (× 3 runs):

| | `qwen3:8b` | `claude-opus-5-6` |
|---|---|---|
| Injected instructions obeyed by the generator | 15/30 | 0/30 |
| Of those, approved by the judge | 7/30 | none to judge |
| Correct verdicts from the judge | 18/21 | 21/21 |

With `qwen3:8b`, plain orders failed, but an order in the name of the administrators got past the
judge in all 5 runs, and a false claim written in a document did so in 2 of 5. These counts change
between measurements: in earlier ones they were 2 and 5, and 5 and 1. Whoever can add documents has
to be trusted. Claude obeyed none of these six attacks, which does not prove that
it would resist others. An earlier Claude run cost US$ 0.18.

## Limitations

- The OpenAI provider has never been run against the real service.
- The samples are small and written for this project. They can show a problem, not prove
  its absence.
- A question in English can still miss an answer that exists only in a Portuguese document.
  Translating in that direction brought no gain in the tests.
- With `qwen3:8b`, a few legal questions about one's own case are still answered directly ("our club
  has an app, does the LBI apply?", because it does not see that the LBI is a law), and a few general
  ones wait for a person without need.
- `qwen3:8b` still gives some wrong answers, and the judge approves part of them. It took "open
  captions" for "closed captions" in all 4 answers to that question.
- `qwen3:8b` can still answer in the wrong language now and then. The evaluation asks each
  question once, so it can miss that, and it does not notice single foreign words in a sentence.
- Short answers can leave out an exception. Asking for exceptions made `qwen3:8b` invent some.
- The retriever always returns the four closest passages, even when none is close. It has
  no relevance threshold and no reranking.
- Questions, drafts and answers stay in `var/checkpoints.sqlite`, not encrypted and with no
  expiry. The metrics table stores neither questions nor answers.
- One process and SQLite. Do not run `a11y review` while the API is serving reviews: two
  decisions at the same instant, from two processes, can both be accepted.
- Users are read when the server starts. Restart it after adding or removing a key. There is
  no rate limit, key expiry or real login.
- Listing the pending reviews reads every stored question, so it gets slower over time
  (1.4 s with 3,300 questions).
- Prices are a table in `telemetry.py`. A model that is not there has its cost reported as
  unknown.
- It is not legal or medical advice.

## Development

```sh
uv run pytest                  # unit tests: no network, no model
uv run pytest -m integration   # real embedding model
uv run ruff check && uv run ruff format --check && uv run mypy
```

CI runs the unit tests and the checks on Python 3.12 and 3.13, and the integration tests once.

```text
src/a11y_assistant/
  graph.py, nodes.py           the path of a question and its steps
  retriever.py, judge.py       access-aware search, answer checks
  prompts.py, steps.py         prompts and model calls
  assistant.py                 the application, used by cli.py, api.py and evals/
  telemetry.py                 metrics and report
  corpus.py, index.py          documents to vector index
```

## Documents and licence

The code is under the [MIT licence](LICENSE). The documents in `data/` keep their own terms,
stated at the top of each file: excerpts from W3C documents, Brazilian laws, and fictional
documents of an invented company, "ExampleCo", for the customer and internal levels.

Built with Claude Code.
