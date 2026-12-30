"""Command line. Whoever runs it already has the files, so it acts as an administrator."""

import argparse
import io
import sys
from collections.abc import Sequence

import uvicorn

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.api import create_app
from a11y_assistant.assistant import (
    Assistant,
    AssistantError,
    NotPendingError,
    Outcome,
    UnknownThreadError,
    ingest,
    open_assistant,
)
from a11y_assistant.config import Settings
from a11y_assistant.corpus import CorpusError
from a11y_assistant.index import IndexMismatchError
from a11y_assistant.nodes import Decision, Status
from a11y_assistant.telemetry import format_report, load_runs
from a11y_assistant.users import UserDirectory, add_user, load_users
from a11y_assistant.web import run_app

LEVELS = [level.name.lower() for level in AccessLevel]
# ValueError includes invalid settings and invalid user files.
EXPECTED_ERRORS = (AssistantError, CorpusError, FileNotFoundError, IndexMismatchError, ValueError)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may not have every character of an answer.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except UnknownThreadError as error:
        print(f"error: there is no question {error}", file=sys.stderr)
    except NotPendingError as error:
        print(f"error: {error} is not waiting for a review", file=sys.stderr)
    except EXPECTED_ERRORS as error:
        cause = f" ({error.__cause__})" if error.__cause__ else ""
        print(f"error: {error}{cause}", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="a11y", description="Accessibility assistant")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("ingest", help="build the index from the documents")

    ask = commands.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--level", choices=LEVELS, default="public", help="read as this profile")

    review = commands.add_parser("review", help="list or resolve pending reviews")
    review.add_argument("thread_id", nargs="?")
    decision = review.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    review.add_argument("--answer", help="with --approve: send this text instead of the draft")

    commands.add_parser("report", help="summarise latency, tokens, cost and paths")

    user = commands.add_parser("add-user", help="create an API key")
    user.add_argument("id")
    user.add_argument("--level", choices=LEVELS, required=True)
    user.add_argument("--reviewer", action="store_true")

    commands.add_parser("app", help="open the assistant in the browser, on this computer only")

    serve = commands.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _run(args: argparse.Namespace) -> int:
    settings = Settings()
    match args.command:
        case "ingest":
            print(f"{ingest(settings)} chunks indexed in {settings.index_path}")
        case "report":
            print(format_report(load_runs(settings.runs_path)))
        case "add-user":
            key = add_user(settings.users_path, args.id, args.level, reviewer=args.reviewer)
            print(f"API key for {args.id}, shown only once:\n{key}")
        case "ask":
            user = User(f"cli-{args.level}", AccessLevel[args.level.upper()])
            with open_assistant(settings) as assistant:
                _print_outcome(assistant.ask(args.question, user))
        case "review":
            with open_assistant(settings) as assistant:
                _review(assistant, args)
        case "app":
            run_app(settings)
        case "serve":
            users = load_users(settings.users_path)
            if not users:
                raise ValueError("there are no users: create one with add-user")
            with open_assistant(settings) as assistant:
                app = create_app(assistant, UserDirectory(users))
                uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _review(assistant: Assistant, args: argparse.Namespace) -> None:
    if args.thread_id is None:
        if args.approve or args.reject or args.answer:
            raise ValueError("say which question to resolve")
        _print_pending(assistant)
        return
    if not (args.approve or args.reject) or (args.reject and args.answer):
        raise ValueError("choose --approve, with or without --answer, or --reject")
    decision = Decision(approved=args.approve, answer=args.answer)
    reviewer = User("cli-reviewer", AccessLevel.INTERNAL, is_reviewer=True)
    _print_outcome(assistant.review(args.thread_id, decision, reviewer))


def _print_pending(assistant: Assistant) -> None:
    pending = assistant.pending()
    if not pending:
        print("Nothing is waiting for a review.")
    for item in pending:
        print(f"{item.thread_id}  [{item.category}]\nQuestion: {item.question}")
        print(f"Draft: {item.draft}")
        if item.feedback:
            print(f"Judge: {item.feedback}")
        for source in item.sources:
            print(f"  [{source.number}] {source.title}, {source.section}")
        print()


def _print_outcome(outcome: Outcome) -> None:
    if outcome.status is Status.PENDING_REVIEW:
        print(f"Waiting for a person to review it. Question id: {outcome.thread_id}")
        return
    print(outcome.answer)
    for item in outcome.citations:
        print(f"  [{item.number}] {item.title}, {item.section}\n      {item.source}")


if __name__ == "__main__":
    sys.exit(main())
