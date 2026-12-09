from collections.abc import Iterator
from decimal import Decimal

import duckdb
import pytest
from fastapi.testclient import TestClient

from olist_agent.agent.graph import build_graph
from olist_agent.agent.llm import LLMResponse
from olist_agent.agent.nodes.schema import make_full_schema
from olist_agent.agent.schema import Column, Table
from olist_agent.api import create_app

ORDERS = Table("orders", "One row per order.", (Column("total", "DECIMAL", "Order total."),))


class FakeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def complete(self, system: str, user: str) -> LLMResponse:
        return LLMResponse(self.replies.pop(0), input_tokens=1, output_tokens=1)


def client_for(*replies: str) -> Iterator[TestClient]:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA marts")
    connection.execute("CREATE TABLE marts.orders AS SELECT 10.50::DECIMAL(4,2) AS total")
    graph = build_graph(
        FakeLLM(*replies),
        connection,
        make_full_schema([ORDERS]),
        allowed_tables={"orders"},
        clarify=True,
    )
    with TestClient(create_app(lambda: graph)) as client:
        yield client


@pytest.fixture
def clear_question_client() -> Iterator[TestClient]:
    yield from client_for(
        '{"ambiguous": false, "clarifying_question": ""}',
        "SELECT sum(total) AS revenue FROM marts.orders",
        "Revenue is 10.50 BRL.",
    )


@pytest.fixture
def ambiguous_question_client() -> Iterator[TestClient]:
    yield from client_for(
        '{"ambiguous": true, "clarifying_question": "Which orders?"}',
        "SELECT sum(total) AS revenue FROM marts.orders",
        "Revenue is 10.50 BRL.",
    )


def test_health(clear_question_client: TestClient) -> None:
    assert clear_question_client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_sql_and_rows(clear_question_client: TestClient) -> None:
    body = clear_question_client.post("/ask", json={"question": "Revenue?"}).json()

    assert body["status"] == "answered"
    assert body["answer"] == "Revenue is 10.50 BRL."
    assert body["sql"].startswith("SELECT SUM(total) AS revenue FROM marts.orders")
    assert body["columns"] == ["revenue"]
    assert Decimal(str(body["rows"][0][0])) == Decimal("10.5")
    assert body["error"] is None


def test_ambiguous_question_needs_clarification_then_resumes(
    ambiguous_question_client: TestClient,
) -> None:
    first = ambiguous_question_client.post("/ask", json={"question": "Revenue?"}).json()
    assert first["status"] == "needs_clarification"
    assert first["clarifying_question"] == "Which orders?"
    assert first["answer"] is None

    second = ambiguous_question_client.post(
        "/resume", json={"thread_id": first["thread_id"], "reply": "All orders"}
    ).json()
    assert second["status"] == "answered"
    assert second["thread_id"] == first["thread_id"]
    assert second["answer"] == "Revenue is 10.50 BRL."


def test_rejects_empty_question(clear_question_client: TestClient) -> None:
    assert clear_question_client.post("/ask", json={"question": ""}).status_code == 422
