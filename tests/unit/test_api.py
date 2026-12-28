from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from a11y_assistant.api import create_app
from a11y_assistant.users import UserDirectory, add_user, load_users
from tests.fakes import GOOD, IN_SCOPE, SENSITIVE
from tests.unit.conftest import MakeAssistant

QUESTION = {"question": "Should I sue?"}


class Api:
    """The API with three users, and the header of each one."""

    def __init__(self, make: MakeAssistant, replies: list[str], file: Path) -> None:
        self.ana = {"X-API-Key": add_user(file, "ana", "public", reviewer=False)}
        self.ivo = {"X-API-Key": add_user(file, "ivo", "internal", reviewer=False)}
        self.rita = {"X-API-Key": add_user(file, "rita", "internal", reviewer=True)}
        app = create_app(make(replies, [GOOD]), UserDirectory(load_users(file)))
        self.client = TestClient(app)


@pytest.fixture
def pending(make_assistant: MakeAssistant, tmp_path: Path) -> Api:
    return Api(make_assistant, [SENSITIVE, "Draft [1]."], tmp_path / "users.json")


def test_an_answer_is_returned_with_its_citations(
    make_assistant: MakeAssistant, tmp_path: Path
) -> None:
    api = Api(make_assistant, [IN_SCOPE, "Yes [1]."], tmp_path / "users.json")
    response = api.client.post("/ask", json={"question": "Captions?"}, headers=api.ana)

    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["answer"]) == ("answered", "Yes [1].")
    assert body["citations"][0]["title"] == "Guide"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}])
@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/ask"), ("GET", "/ask/x"), ("GET", "/reviews"), ("POST", "/reviews/x")],
)
def test_no_endpoint_works_without_a_known_key(
    pending: Api, method: str, path: str, headers: dict[str, str]
) -> None:
    response = pending.client.request(method, path, json=QUESTION, headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {"question": "Hi?", "level": "internal"},
        {"question": "   "},
        {"question": "x" * 2001},
        {},
    ],
)
def test_invalid_questions_are_refused(pending: Api, body: dict[str, str]) -> None:
    assert pending.client.post("/ask", json=body, headers=pending.ana).status_code == 422


def test_the_whole_review_cycle(pending: Api) -> None:
    client = pending.client
    asked = client.post("/ask", json=QUESTION, headers=pending.ana)
    assert asked.status_code == 202
    assert "Draft" not in asked.text
    thread = asked.json()["thread_id"]
    assert client.get(f"/ask/{thread}", headers=pending.ana).status_code == 202

    (waiting,) = client.get("/reviews", headers=pending.rita).json()
    assert (waiting["thread_id"], waiting["draft"]) == (thread, "Draft [1].")

    url, yes = f"/reviews/{thread}", {"approved": True}
    assert client.post(url, json=yes, headers=pending.rita).json()["answer"] == "Draft [1]."
    assert client.post(url, json=yes, headers=pending.rita).status_code == 409

    final = client.get(f"/ask/{thread}", headers=pending.ana)
    assert (final.status_code, final.json()["answer"]) == (200, "Draft [1].")
    assert client.get(f"/ask/{thread}", headers=pending.ivo).status_code == 404


def test_only_reviewers_see_and_resolve_reviews(pending: Api) -> None:
    thread = pending.client.post("/ask", json=QUESTION, headers=pending.ana).json()["thread_id"]

    for user in (pending.ana, pending.ivo):
        assert pending.client.get("/reviews", headers=user).status_code == 403
        response = pending.client.post(f"/reviews/{thread}", json={"approved": True}, headers=user)
        assert response.status_code == 403
    assert len(pending.client.get("/reviews", headers=pending.rita).json()) == 1


@pytest.mark.parametrize(
    "body", [{"approved": True, "anwser": "Fixed."}, {"approved": True, "answer": " "}, {}]
)
def test_a_malformed_decision_does_not_release_the_draft(
    pending: Api, body: dict[str, object]
) -> None:
    thread = pending.client.post("/ask", json=QUESTION, headers=pending.ana).json()["thread_id"]

    url = f"/reviews/{thread}"
    assert pending.client.post(url, json=body, headers=pending.rita).status_code == 422
    assert pending.client.get(f"/ask/{thread}", headers=pending.ana).status_code == 202


def test_reviewing_an_unknown_question_is_not_found(pending: Api) -> None:
    response = pending.client.post("/reviews/x", json={"approved": True}, headers=pending.rita)
    assert response.status_code == 404


def test_a_failure_does_not_show_its_cause(make_assistant: MakeAssistant, tmp_path: Path) -> None:
    api = Api(make_assistant, [], tmp_path / "users.json")
    response = api.client.post("/ask", json=QUESTION, headers=api.ana)

    assert response.status_code == 503
    assert response.json() == {"detail": "the assistant is unavailable"}
