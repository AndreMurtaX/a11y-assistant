"""The local pages: no key to type, and nothing that another website could use."""

import re
import socket
import webbrowser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from a11y_assistant import web
from a11y_assistant.config import Settings
from a11y_assistant.web import create_web_app
from tests.fakes import GOOD, SENSITIVE
from tests.unit.conftest import MakeAssistant


@pytest.fixture
def client(make_assistant: MakeAssistant) -> TestClient:
    app = create_web_app(make_assistant([SENSITIVE, "Draft [1]."], [GOOD]))
    return TestClient(app, base_url="http://127.0.0.1:8321")


def key_in(client: TestClient, page: str) -> dict[str, str]:
    match = re.search(r'<meta name="api-key" content="([^"]{40,})">', client.get(page).text)
    assert match
    return {"X-API-Key": match[1]}


def test_a_question_can_be_asked_and_reviewed_with_the_keys_of_the_pages(
    client: TestClient,
) -> None:
    visitor, reviewer = key_in(client, "/"), key_in(client, "/revisar")
    asked = client.post("/ask", json={"question": "Must I?"}, headers=visitor)
    assert asked.status_code == 202
    thread = asked.json()["thread_id"]

    assert client.get("/reviews", headers=visitor).status_code == 403
    (waiting,) = client.get("/reviews", headers=reviewer).json()
    assert waiting["thread_id"] == thread

    client.post(f"/reviews/{thread}", json={"approved": True}, headers=reviewer)
    assert client.get(f"/ask/{thread}", headers=visitor).json()["answer"] == "Draft [1]."


def test_the_visitor_reads_only_public_documents(make_assistant: MakeAssistant) -> None:
    assistant = make_assistant([SENSITIVE, "Draft [1]."], [GOOD])
    client = TestClient(create_web_app(assistant), base_url="http://localhost")
    asked = client.post("/ask", json={"question": "Must I?"}, headers=key_in(client, "/"))

    assert assistant.state(asked.json()["thread_id"])["user"].level.name == "PUBLIC"


def test_a_page_reached_through_another_host_name_is_refused(client: TestClient) -> None:
    # A website could point its own name at 127.0.0.1 to read the key in the page.
    assert client.get("/", headers={"Host": "example.com"}).status_code == 400


@pytest.mark.parametrize("page", ["/", "/revisar"])
def test_the_pages_run_only_their_own_code_and_are_not_stored(
    client: TestClient, page: str
) -> None:
    response = client.get(page)
    policy = response.headers["Content-Security-Policy"]

    assert "default-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert response.headers["Cache-Control"] == "no-store"
    assert "{{" not in response.text
    for file in re.findall(r'(?:src|href)="(/static/[^"]+)"', response.text):
        assert client.get(file).status_code == 200, file


def test_only_the_files_of_the_pages_are_served(client: TestClient) -> None:
    assert client.get("/static/ask.html").status_code == 404
    assert client.get("/static/..%2Fweb.py").status_code == 404


def test_opening_it_twice_shows_the_one_that_is_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr(web, "open_assistant", lambda settings: pytest.fail("started again"))
    with socket.create_server(("127.0.0.1", 0)) as running:
        port = running.getsockname()[1]
        web.run_app(Settings(llm_provider="ollama"), port)

    assert opened == [f"http://127.0.0.1:{port}/"]
