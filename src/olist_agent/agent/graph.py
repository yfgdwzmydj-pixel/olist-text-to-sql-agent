"""Assemble the agent's LangGraph."""

from collections.abc import Callable, Collection
from typing import Any, cast

import duckdb
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Interrupt

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes import Node
from olist_agent.agent.nodes.answer import make_answer
from olist_agent.agent.nodes.clarify import ask_user, make_check_ambiguity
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
    clarify: bool = False,
) -> Any:
    """schema -> [check_ambiguity -> ask_user] -> generate_sql -> [validate_sql] -> execute_sql
    -> answer.

    ``schema_node`` decides which tables the LLM sees. Passing ``allowed_tables`` adds the
    validation step; ``max_retries`` lets failed SQL go back to ``generate_sql`` with the error;
    ``clarify`` pauses on ambiguous questions until :func:`resume` is called with the reply.
    """
    graph = StateGraph(AgentState)
    graph.add_node("schema", schema_node)
    graph.add_node("generate_sql", make_generate_sql(llm))
    graph.add_node("execute_sql", make_execute_sql(connection))
    graph.add_node("answer", make_answer(llm))

    retry_or_answer = _retry_router(max_retries)
    graph.add_edge(START, "schema")
    if clarify:
        graph.add_node("check_ambiguity", make_check_ambiguity(llm))
        graph.add_node("ask_user", ask_user)
        graph.add_edge("schema", "check_ambiguity")
        graph.add_conditional_edges("check_ambiguity", _clarification_router)
        graph.add_edge("ask_user", "generate_sql")
    else:
        graph.add_edge("schema", "generate_sql")
    if allowed_tables is None:
        graph.add_edge("generate_sql", "execute_sql")
    else:
        graph.add_node("validate_sql", make_validate_sql(allowed_tables))
        graph.add_edge("generate_sql", "validate_sql")
        graph.add_conditional_edges("validate_sql", retry_or_answer("execute_sql"))
    graph.add_conditional_edges("execute_sql", retry_or_answer("answer"))
    graph.add_edge("answer", END)
    # A checkpointer saves state between steps, which is what lets the graph pause and resume.
    return graph.compile(checkpointer=InMemorySaver() if clarify else None)


def _clarification_router(state: AgentState) -> str:
    return "ask_user" if state.get("clarifying_question") else "generate_sql"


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


def ask(graph: Any, question: str, *, thread_id: str = "default") -> AgentState:
    """Run the agent. Check :func:`pending_clarification` to see if it paused."""
    initial: AgentState = {
        "question": question,
        "attempts": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "embedding_tokens": 0,
    }
    result: AgentState = graph.invoke(initial, _config(thread_id))
    return result


def resume(graph: Any, reply: str, *, thread_id: str) -> AgentState:
    """Continue a paused run with the user's answer to the clarifying question."""
    result: AgentState = graph.invoke(Command(resume=reply), _config(thread_id))
    return result


def pending_clarification(state: AgentState) -> str | None:
    """The clarifying question if the run is paused waiting for the user, else None."""
    # LangGraph adds "__interrupt__" to the returned state when a node called interrupt().
    interrupts = cast(list[Interrupt], state.get("__interrupt__", []))
    return str(interrupts[0].value) if interrupts else None


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}
