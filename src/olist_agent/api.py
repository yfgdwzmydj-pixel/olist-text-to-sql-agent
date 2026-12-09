"""HTTP API for the agent.

Run locally with: ``uvicorn olist_agent.api:app``
"""

import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

import duckdb
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from olist_agent.agent.factory import build_clarifying_agent
from olist_agent.agent.graph import ask, pending_clarification, resume
from olist_agent.agent.state import AgentState
from olist_agent.config import PROJECT_ROOT, WAREHOUSE_PATH

AgentBuilder = Callable[[], Any]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    reply: str = Field(min_length=1, max_length=1000)


class AgentResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "needs_clarification"]
    clarifying_question: str | None = None
    answer: str | None = None
    sql: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []
    error: str | None = None


def build_default_agent() -> Any:
    load_dotenv(PROJECT_ROOT / ".env")  # no-op when variables are already set (e.g. Docker)
    connection = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    return build_clarifying_agent(connection)


def create_app(build_agent: AgentBuilder = build_default_agent) -> FastAPI:
    """Create the API. ``build_agent`` is injectable so tests can use a fake agent."""
    agent: dict[str, Any] = {}
    # DuckDB connections are not thread-safe and FastAPI runs sync endpoints in a thread
    # pool, so agent runs are serialized. Fine for a demo; a production setup would use
    # one connection (cursor) per request.
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        agent["graph"] = build_agent()
        yield
        agent.clear()

    app = FastAPI(title="Olist Text-to-SQL Agent", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask_question(request: AskRequest) -> AgentResponse:
        thread_id = uuid.uuid4().hex
        with lock:
            state = ask(agent["graph"], request.question, thread_id=thread_id)
        return _to_response(thread_id, state)

    @app.post("/resume")
    def resume_question(request: ResumeRequest) -> AgentResponse:
        with lock:
            state = resume(agent["graph"], request.reply, thread_id=request.thread_id)
        return _to_response(request.thread_id, state)

    return app


def _to_response(thread_id: str, state: AgentState) -> AgentResponse:
    clarifying_question = pending_clarification(state)
    if clarifying_question:
        return AgentResponse(
            thread_id=thread_id,
            status="needs_clarification",
            clarifying_question=clarifying_question,
        )
    return AgentResponse(
        thread_id=thread_id,
        status="answered",
        answer=state.get("answer"),
        sql=state.get("sql"),
        columns=state.get("columns", []),
        # Decimal, date and datetime values become JSON numbers and ISO strings.
        rows=jsonable_encoder([list(row) for row in state.get("rows", [])]),
        error=state.get("error"),
    )


app = create_app()
