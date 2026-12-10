"""Clients the Streamlit UI uses: over HTTP to the API, or in-process."""

import threading
import uuid
from typing import Any, Literal, Protocol, TypedDict, cast

import httpx

from olist_agent.agent.graph import ask, resume
from olist_agent.responses import to_response

DEFAULT_TIMEOUT_S = 120.0  # a run with retries can take several LLM calls


class AgentReply(TypedDict):
    thread_id: str
    status: Literal["answered", "needs_clarification"]
    clarifying_question: str | None
    answer: str | None
    sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    error: str | None


class Client(Protocol):
    def ask(self, question: str) -> AgentReply: ...

    def resume(self, thread_id: str, reply: str) -> AgentReply: ...


class AgentClient:
    """Talks to the FastAPI service."""

    def __init__(self, base_url: str, http: httpx.Client | None = None) -> None:
        self._http = http or httpx.Client(base_url=base_url, timeout=DEFAULT_TIMEOUT_S)

    def ask(self, question: str) -> AgentReply:
        return self._post("/ask", {"question": question})

    def resume(self, thread_id: str, reply: str) -> AgentReply:
        return self._post("/resume", {"thread_id": thread_id, "reply": reply})

    def _post(self, path: str, payload: dict[str, str]) -> AgentReply:
        response = self._http.post(path, json=payload)
        response.raise_for_status()
        return cast(AgentReply, response.json())


class LocalAgentClient:
    """Runs the agent inside the UI process (single-process hosts like Streamlit Cloud)."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph
        # Streamlit serves each browser session on its own thread; DuckDB connections are
        # not thread-safe, so agent runs are serialized.
        self._lock = threading.Lock()

    def ask(self, question: str) -> AgentReply:
        thread_id = uuid.uuid4().hex
        with self._lock:
            state = ask(self._graph, question, thread_id=thread_id)
        return self._reply(thread_id, state)

    def resume(self, thread_id: str, reply: str) -> AgentReply:
        with self._lock:
            state = resume(self._graph, reply, thread_id=thread_id)
        return self._reply(thread_id, state)

    @staticmethod
    def _reply(thread_id: str, state: Any) -> AgentReply:
        return cast(AgentReply, to_response(thread_id, state).model_dump(mode="json"))
