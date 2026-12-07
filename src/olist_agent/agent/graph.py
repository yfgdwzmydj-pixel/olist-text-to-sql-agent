"""Assemble the agent's LangGraph."""

from typing import Any

import duckdb
from langgraph.graph import END, START, StateGraph

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes.answer import make_answer
from olist_agent.agent.nodes.execute_sql import make_execute_sql
from olist_agent.agent.nodes.generate_sql import make_generate_sql
from olist_agent.agent.state import AgentState


def build_graph(llm: LLM, connection: duckdb.DuckDBPyConnection, schema_prompt: str) -> Any:
    """Baseline graph: generate_sql -> execute_sql -> answer."""
    graph = StateGraph(AgentState)
    graph.add_node("generate_sql", make_generate_sql(llm, schema_prompt))
    graph.add_node("execute_sql", make_execute_sql(connection))
    graph.add_node("answer", make_answer(llm))
    graph.add_edge(START, "generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_edge("execute_sql", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def ask(graph: Any, question: str) -> AgentState:
    result: AgentState = graph.invoke({"question": question, "input_tokens": 0, "output_tokens": 0})
    return result
