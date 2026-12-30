"""The pages for people, served together with the API to one computer only.

Nobody types a key: each start creates new ones and writes them into the pages. That is safe
only while the server listens on this computer, so `run_app` offers no choice of address.
"""

import socket
import webbrowser
from importlib.resources import files

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from a11y_assistant.api import create_app
from a11y_assistant.assistant import Assistant, open_assistant
from a11y_assistant.config import Settings
from a11y_assistant.users import UserDirectory, new_user

PORT = 8321
HOST = "127.0.0.1"
PAGES = files("a11y_assistant") / "pages"
STATIC = {
    "style.css": "text/css",
    "common.js": "text/javascript",
    "ask.js": "text/javascript",
    "review.js": "text/javascript",
}
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def create_web_app(assistant: Assistant) -> FastAPI:
    # The ids never change, so a question asked before a restart still belongs to its page.
    visitor, visitor_key = new_user("local-page", "public", reviewer=False)
    reviewer, reviewer_key = new_user("local-reviewer", "internal", reviewer=True)
    app = create_app(assistant, UserDirectory([visitor, reviewer]))
    # Refuses a website that points its own name at this computer to read a key.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])

    @app.get("/", include_in_schema=False)
    def ask_page() -> HTMLResponse:
        return _page("ask.html", visitor_key)

    @app.get("/revisar", include_in_schema=False)
    def review_page() -> HTMLResponse:
        return _page("review.html", reviewer_key)

    @app.get("/static/{name}", include_in_schema=False)
    def static(name: str) -> Response:
        if name not in STATIC:
            return Response(status_code=404)
        content = (PAGES / name).read_bytes()
        return Response(content, media_type=STATIC[name], headers={"Cache-Control": "no-cache"})

    return app


def run_app(settings: Settings, port: int = PORT) -> None:
    """Start the pages and open the browser, or only open it if they are already running."""
    url = f"http://{HOST}:{port}/"
    try:
        # Taken before the slow start: a second click finds the port busy and waits for the first.
        listener = socket.create_server((HOST, port))
    except OSError:
        print(f"O assistente já está aberto em {url}")
        webbrowser.open(url)
        return
    with listener:
        print("Abrindo o assistente. Isso leva alguns segundos.")
        with open_assistant(settings) as assistant:
            app = create_web_app(assistant)
            print(f"Pronto: {url}\nPara encerrar o assistente, feche esta janela.")
            webbrowser.open(url)
            uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])


def _page(name: str, key: str) -> HTMLResponse:
    html = (PAGES / name).read_text(encoding="utf-8").replace("{{key}}", key)
    return HTMLResponse(html, headers=PAGE_HEADERS)
