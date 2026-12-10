"""The reply shape shared by the HTTP API and the in-process UI client."""

from typing import Any, Literal

from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from olist_agent.agent.graph import pending_clarification
from olist_agent.agent.state import AgentState


class AgentResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "needs_clarification"]
    clarifying_question: str | None = None
    answer: str | None = None
    sql: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []
    error: str | None = None


def to_response(thread_id: str, state: AgentState) -> AgentResponse:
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
