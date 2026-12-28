"""HTTP API. The key in the header decides who is asking, never the request body."""

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, StringConstraints

from a11y_assistant.access import User
from a11y_assistant.assistant import (
    Assistant,
    AssistantError,
    NotPendingError,
    Outcome,
    PendingReview,
    UnknownThreadError,
)
from a11y_assistant.nodes import Decision, Status
from a11y_assistant.users import UserDirectory

logger = logging.getLogger(__name__)


class Question(BaseModel):
    # A request that tries to send its own access level is refused, not ignored.
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


def create_app(assistant: Assistant, users: UserDirectory) -> FastAPI:
    app = FastAPI(title="a11y-assistant")
    # auto_error=False: a missing key and an unknown key get the same 401 below.
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def current_user(key: Annotated[str | None, Depends(header)]) -> User:
        user = users.find(key) if key else None
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or unknown API key")
        return user

    def current_reviewer(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.is_reviewer:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "reviewers only")
        return user

    # Plain `def` endpoints: FastAPI runs them in threads, so a slow model blocks nobody.
    @app.post("/ask")
    def ask(
        body: Question, response: Response, user: Annotated[User, Depends(current_user)]
    ) -> Outcome:
        return _with_status(assistant.ask(body.question, user), response)

    @app.get("/ask/{thread_id}")
    def result(
        thread_id: str, response: Response, user: Annotated[User, Depends(current_user)]
    ) -> Outcome:
        return _with_status(assistant.outcome(thread_id, user), response)

    @app.get("/reviews")
    def pending(reviewer: Annotated[User, Depends(current_reviewer)]) -> list[PendingReview]:
        return assistant.pending()

    @app.post("/reviews/{thread_id}")
    def review(
        thread_id: str, decision: Decision, reviewer: Annotated[User, Depends(current_reviewer)]
    ) -> Outcome:
        return assistant.review(thread_id, decision, reviewer)

    @app.exception_handler(UnknownThreadError)
    def unknown_thread(request: Request, error: UnknownThreadError) -> JSONResponse:
        return JSONResponse({"detail": "question not found"}, status.HTTP_404_NOT_FOUND)

    @app.exception_handler(NotPendingError)
    def not_pending(request: Request, error: NotPendingError) -> JSONResponse:
        return JSONResponse({"detail": "not waiting for a review"}, status.HTTP_409_CONFLICT)

    @app.exception_handler(AssistantError)
    def unavailable(request: Request, error: AssistantError) -> JSONResponse:
        # The cause stays in the log: it can contain internal details.
        logger.error("run failed", exc_info=error)
        return JSONResponse(
            {"detail": "the assistant is unavailable"}, status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return app


def _with_status(outcome: Outcome, response: Response) -> Outcome:
    if outcome.status is Status.PENDING_REVIEW:
        response.status_code = status.HTTP_202_ACCEPTED
    return outcome
