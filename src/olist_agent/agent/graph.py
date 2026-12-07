"""Assemble the agent's LangGraph."""

from collections.abc import Callable, Collection
from typing import Any

import duckdb
from langgraph.graph import END, START, StateGraph

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes import Node
from olist_agent.agent.nodes.answer import make_answer
from olist_agent.agent.nodes.execute_sql import make_execute_sql
from olist_agent.agent.nodes.generate_sql import make_generate_sql
from olist_agent.agent.nodes.validate_sql import make_validate_sql
from olist_agent.agent.state import AgentState


def build_graph(
    llm: LLM,
    connection: duckdb.DuckDBPyConnection,
    schema_node: Node,
    *,
    allowed_tables: Collection[str] | None = None,
    max_retries: int = 0,
) -> Any:
    """schema -> generate_sql -> [validate_sql] -> execute_sql -> answer.

    ``schema_node`` decides which tables the LLM sees. Passing ``allowed_tables`` adds the
    validation step; ``max_retries`` lets failed SQL go back to ``generate_sql`` with the error.
    """
    graph = StateGraph(AgentState)
    graph.add_node("schema", schema_node)
    graph.add_node("generate_sql", make_generate_sql(llm))
    graph.add_node("execute_sql", make_execute_sql(connection))
    graph.add_node("answer", make_answer(llm))

    retry_or_answer = _retry_router(max_retries)
    graph.add_edge(START, "schema")
    graph.add_edge("schema", "generate_sql")
    if allowed_tables is None:
        graph.add_edge("generate_sql", "execute_sql")
    else:
        graph.add_node("validate_sql", make_validate_sql(allowed_tables))
        graph.add_edge("generate_sql", "validate_sql")
        graph.add_conditional_edges("validate_sql", retry_or_answer("execute_sql"))
    graph.add_conditional_edges("execute_sql", retry_or_answer("answer"))
    graph.add_edge("answer", END)
    return graph.compile()


def _retry_router(max_retries: int) -> Callable[[str], Callable[[AgentState], str]]:
    """Build routers that go to ``on_success``, retry generation, or give up and answer."""

    def router(on_success: str) -> Callable[[AgentState], str]:
        def route(state: AgentState) -> str:
            if not state.get("error"):
                return on_success
            if state.get("attempts", 0) <= max_retries:
                return "generate_sql"
            return "answer"

        return route

    return router


def ask(graph: Any, question: str) -> AgentState:
    result: AgentState = graph.invoke(
        {
            "question": question,
            "attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "embedding_tokens": 0,
        }
    )
    return result
