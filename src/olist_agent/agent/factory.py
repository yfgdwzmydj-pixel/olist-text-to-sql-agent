"""Build ready-to-use agent variants from environment configuration."""

import os
from typing import Any

import duckdb

from olist_agent.agent.graph import ask, build_graph
from olist_agent.agent.llm import OpenAIChat
from olist_agent.agent.nodes.clarify import make_check_ambiguity
from olist_agent.agent.nodes.schema import make_full_schema, make_retrieve_tables
from olist_agent.agent.retrieval import OpenAIEmbedder, TableRetriever
from olist_agent.agent.schema import load_tables
from olist_agent.config import MARTS_DOCS_PATH
from olist_agent.evaluation import Agent, AgentAnswer, AmbiguityCheck

DEFAULT_MODEL = "gpt-4.1-mini"
RETRIEVAL_TOP_K = 4
MAX_RETRIES = 2


def model_name() -> str:
    return os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def build_baseline_agent(connection: duckdb.DuckDBPyConnection) -> Any:
    """Every table's documentation goes into the prompt."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    return build_graph(OpenAIChat(model_name()), connection, make_full_schema(tables))


def build_retrieval_agent(connection: duckdb.DuckDBPyConnection) -> Any:
    """Only the tables most relevant to the question go into the prompt."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    retriever = TableRetriever(tables, OpenAIEmbedder())
    schema_node = make_retrieve_tables(retriever, RETRIEVAL_TOP_K)
    return build_graph(OpenAIChat(model_name()), connection, schema_node)


def build_validated_agent(connection: duckdb.DuckDBPyConnection) -> Any:
    """Full schema plus SQL validation and up to ``MAX_RETRIES`` error-driven retries."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    return build_graph(
        OpenAIChat(model_name()),
        connection,
        make_full_schema(tables),
        allowed_tables={table.name for table in tables},
        max_retries=MAX_RETRIES,
    )


def build_clarifying_agent(connection: duckdb.DuckDBPyConnection) -> Any:
    """Validated agent that first asks the user about ambiguous questions."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    return build_graph(
        OpenAIChat(model_name()),
        connection,
        make_full_schema(tables),
        allowed_tables={table.name for table in tables},
        max_retries=MAX_RETRIES,
        clarify=True,
    )


def build_ambiguity_check(connection: duckdb.DuckDBPyConnection) -> AmbiguityCheck:
    """Just the clarification step, for measuring it on its own."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    schema_prompt = "\n\n".join(table.to_prompt() for table in tables)
    node = make_check_ambiguity(OpenAIChat(model_name()))

    def check(question: str) -> tuple[str | None, int, int]:
        update = node({"question": question, "schema_prompt": schema_prompt})
        return update["clarifying_question"], update["input_tokens"], update["output_tokens"]

    return check


def as_eval_agent(graph: Any) -> Agent:
    """Adapt the graph to the evaluation ``Agent`` interface."""

    def answer(question: str) -> AgentAnswer:
        state = ask(graph, question)
        return AgentAnswer(
            sql=state.get("sql"),
            input_tokens=state.get("input_tokens", 0),
            output_tokens=state.get("output_tokens", 0),
            embedding_tokens=state.get("embedding_tokens", 0),
            attempts=state.get("attempts", 1),
        )

    return answer
