# a11y-assistant

A LangGraph assistant that answers digital accessibility questions from a small
document base. Work in progress.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest                  # unit tests, no network
uv run pytest -m integration   # downloads a 1 GB embedding model on first use
uv run ruff check
uv run ruff format --check
uv run mypy
```
