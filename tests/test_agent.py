from pathlib import Path

import duckdb
import pytest

from olist_agent.agent.graph import ask, build_graph, pending_clarification, resume
from olist_agent.agent.llm import LLMResponse
from olist_agent.agent.nodes.clarify import parse_decision
from olist_agent.agent.nodes.generate_sql import extract_sql
from olist_agent.agent.nodes.schema import make_full_schema
from olist_agent.agent.schema import Column, Table, load_tables


class FakeLLM:
    """Returns scripted replies in order and records the prompts it saw."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> LLMResponse:
        self.prompts.append((system, user))
        return LLMResponse(self.replies.pop(0), input_tokens=100, output_tokens=10)


ORDERS = Table("orders", "One row per order.", (Column("total", "DOUBLE", "Order total."),))


@pytest.fixture
def connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE SCHEMA marts")
    con.execute(
        "CREATE TABLE marts.orders AS SELECT * FROM (VALUES (1, 10.5), (2, 20.0)) t(id, total)"
    )
    return con


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("Here you go:\n```\nSELECT 2\n```", "SELECT 2"),
        ("SELECT 3", "SELECT 3"),
        ("", None),
    ],
)
def test_extract_sql(text: str, expected: str | None) -> None:
    assert extract_sql(text) == expected


def test_graph_generates_executes_and_answers(connection: duckdb.DuckDBPyConnection) -> None:
    llm = FakeLLM(
        "```sql\nSELECT sum(total) AS revenue FROM marts.orders\n```", "Revenue is 30.5 BRL."
    )
    graph = build_graph(llm, connection, make_full_schema([ORDERS]))

    state = ask(graph, "What is total revenue?")

    assert state["rows"] == [(30.5,)]
    assert state["columns"] == ["revenue"]
    assert state["answer"] == "Revenue is 30.5 BRL."
    assert state["input_tokens"] == 200 and state["output_tokens"] == 20
    assert "Table marts.orders" in llm.prompts[0][0]


def test_graph_reports_sql_errors_without_calling_llm_again(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    llm = FakeLLM("SELECT missing FROM marts.orders")
    graph = build_graph(llm, connection, make_full_schema([ORDERS]))

    state = ask(graph, "q")

    assert state["error"] is not None
    assert state["answer"].startswith("Sorry, I couldn't answer that")
    assert len(llm.prompts) == 1


def test_load_tables_merges_docs_with_column_types(
    connection: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    docs = tmp_path / "marts.yml"
    docs.write_text(
        "models:\n"
        "  - name: orders\n"
        "    description: One row per order.\n"
        "    columns:\n"
        "      - {name: id, description: Order key.}\n"
        "      - {name: total, description: Order total.}\n"
    )

    [table] = load_tables(docs, connection)

    assert table.to_prompt() == (
        "Table marts.orders: One row per order.\n"
        "  - id (INTEGER): Order key.\n"
        "  - total (DECIMAL(3,1)): Order total."
    )


def test_retry_fixes_invalid_sql_using_error_feedback(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    llm = FakeLLM(
        "SELECT missing FROM marts.orders",  # database error
        "SELECT sum(total) FROM marts.orders",  # fixed
        "Revenue is 30.5 BRL.",
    )
    graph = build_graph(
        llm, connection, make_full_schema([ORDERS]), allowed_tables={"orders"}, max_retries=2
    )

    state = ask(graph, "What is total revenue?")

    assert state["attempts"] == 2
    assert state["rows"] == [(30.5,)]
    retry_prompt = llm.prompts[1][1]
    assert "SELECT missing FROM marts.orders" in retry_prompt
    assert retry_prompt.count("missing") >= 2  # in the failed SQL and in the DB error


def test_unsafe_sql_is_blocked_and_retried(connection: duckdb.DuckDBPyConnection) -> None:
    llm = FakeLLM("DROP TABLE marts.orders", "SELECT count(*) FROM marts.orders", "There are 2.")
    graph = build_graph(
        llm, connection, make_full_schema([ORDERS]), allowed_tables={"orders"}, max_retries=1
    )

    state = ask(graph, "How many orders?")

    assert state["rows"] == [(2,)]
    assert "Validation failed" in llm.prompts[1][1]
    assert connection.execute("SELECT count(*) FROM marts.orders").fetchone() == (2,)


def test_gives_up_after_max_retries(connection: duckdb.DuckDBPyConnection) -> None:
    llm = FakeLLM("SELECT nope FROM marts.orders", "SELECT nope2 FROM marts.orders")
    graph = build_graph(
        llm, connection, make_full_schema([ORDERS]), allowed_tables={"orders"}, max_retries=1
    )

    state = ask(graph, "q")

    assert state["attempts"] == 2
    assert state["answer"].startswith("Sorry, I couldn't answer that")
    assert len(llm.prompts) == 2  # no answer-LLM call when giving up


def test_parse_decision() -> None:
    assert (
        parse_decision('{"ambiguous": true, "clarifying_question": "Which year?"}') == "Which year?"
    )
    assert parse_decision('```json\n{"ambiguous": false, "clarifying_question": ""}\n```') is None
    assert parse_decision("not json") is None  # a broken check never blocks the user


def test_ambiguous_question_pauses_then_resumes_with_reply(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    llm = FakeLLM(
        '{"ambiguous": true, "clarifying_question": "Delivered orders only, or all orders?"}',
        "SELECT sum(total) FROM marts.orders",
        "Revenue across all orders is 30.5 BRL.",
    )
    graph = build_graph(llm, connection, make_full_schema([ORDERS]), clarify=True)

    paused = ask(graph, "What is revenue?", thread_id="t1")
    assert pending_clarification(paused) == "Delivered orders only, or all orders?"
    assert len(llm.prompts) == 1  # nothing ran past the pause

    finished = resume(graph, "All orders", thread_id="t1")

    assert pending_clarification(finished) is None
    assert finished["rows"] == [(30.5,)]
    sql_prompt = llm.prompts[1][1]
    assert "User's answer: All orders" in sql_prompt
    assert len(llm.prompts) == 3  # the ambiguity check was not repeated on resume


def test_clear_question_runs_without_pausing(connection: duckdb.DuckDBPyConnection) -> None:
    llm = FakeLLM(
        '{"ambiguous": false, "clarifying_question": ""}',
        "SELECT count(*) FROM marts.orders",
        "There are 2 orders.",
    )
    graph = build_graph(llm, connection, make_full_schema([ORDERS]), clarify=True)

    state = ask(graph, "How many orders are there?", thread_id="t2")

    assert pending_clarification(state) is None
    assert state["answer"] == "There are 2 orders."
