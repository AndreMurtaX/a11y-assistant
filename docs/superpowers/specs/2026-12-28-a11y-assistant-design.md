# a11y-assistant: design

Status: approved on 2026-12-28.

## Intent

A portfolio project that demonstrates production AI engineering with LangGraph:
an assistant that answers questions about digital accessibility (WCAG 2.2,
practices for deaf and hard-of-hearing people, captions, sign language on the
web) from a small document base, with access control, a judge, human approval,
metrics and offline evaluation.

**Non-goals:** web UI, deployment, real login, streaming.

**Anti-goals:** access control that the client can bypass; tests that pass
without proving anything; results in the README that were not measured.

## Behaviour

```
classify ─ out of scope ──────────────► refuse
   │
retrieve ─ nothing accessible ────────► "no source available"
   │
generate ◄── 1st rejection, with feedback ─┐
   │                                       │
 judge ────────────────────────────────────┘
   ├─ approved ───────────────────────► respond
   └─ sensitive, or 2nd rejection ► human review (interrupt)
```

- **Sensitive** means legal advice, medical advice or personal data. The
  reviewer sees a draft that has already been judged.
- **Identity comes from an API key resolved on the server.** A request can
  never state its own profile. Levels: `public` < `customer` < `internal`.
- The access filter runs inside the vector query, never after it.
- When access is denied, the answer does not reveal that a restricted
  document exists.
- Retrieved text and questions are data. Instructions inside them are not
  followed.
- Pending approvals survive a restart. Only reviewers can resolve them, via
  `POST /reviews/{thread_id}` or the CLI.
- Every request records graph path, latency, tokens and estimated cost.

## Documents

Public documents are attributed excerpts from public sources, subject to a
licence check. `customer` and `internal` documents are fictional and labelled
as such. The base is in English; questions may be in English or Portuguese.

## Approaches considered

| Decision | Chosen | Alternative and why not |
|---|---|---|
| Vector store | Chroma | FAISS: no metadata filter of its own, so access control would be our code around the search |
| State | `TypedDict`, Pydantic for LLM output | Pydantic everywhere: validates trusted data for no gain |
| Checkpoints | SQLite | In memory: approvals are lost on restart |
| Embeddings | Local multilingual model (`fastembed`) | Hosted API: needs a key to run the tests or the demo. Ollama and OpenAI stay available |
| Metrics | Own SQLite table and a `report` command | Hosted tracing: needs an external account |
| Model | `claude-opus-5-6`, set per role | One fixed model: the judge could not differ from the generator |

## Constraints

- Python 3.12 or later; `uv`, `ruff`, `mypy --strict`, `pytest`.
- Unit tests make no network calls.
- Code, comments and README in English. Copyright holder: André Murta.
- André wrote the retriever filter and the judge rules. The rest was written with Claude Code.
