"""HTTP client for the agent API, used by the Streamlit UI."""

from typing import Any, Literal, TypedDict, cast

import httpx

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


class AgentClient:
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
