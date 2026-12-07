"""Nodes that decide which table documentation the SQL generator sees."""

from collections.abc import Sequence
from typing import Any

from olist_agent.agent.nodes import Node
from olist_agent.agent.retrieval import TableRetriever
from olist_agent.agent.schema import Table
from olist_agent.agent.state import AgentState


def _schema_update(tables: Sequence[Table]) -> dict[str, Any]:
    return {
        "tables": [table.name for table in tables],
        "schema_prompt": "\n\n".join(table.to_prompt() for table in tables),
    }


def make_full_schema(tables: Sequence[Table]) -> Node:
    """Baseline: always give the LLM every table."""
    update = _schema_update(tables)

    def full_schema(state: AgentState) -> dict[str, Any]:
        return update

    return full_schema


def make_retrieve_tables(retriever: TableRetriever, k: int) -> Node:
    """Give the LLM only the ``k`` tables most similar to the question."""

    def retrieve_tables(state: AgentState) -> dict[str, Any]:
        tables, tokens = retriever.retrieve(state["question"], k)
        return {**_schema_update(tables), "embedding_tokens": tokens}

    return retrieve_tables
