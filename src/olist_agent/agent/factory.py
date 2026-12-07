"""Build a ready-to-use agent from environment configuration."""

import os
from typing import Any

import duckdb

from olist_agent.agent.graph import ask, build_graph
from olist_agent.agent.llm import OpenAIChat
from olist_agent.agent.schema import load_tables
from olist_agent.config import MARTS_DOCS_PATH
from olist_agent.evaluation import Agent, AgentAnswer

DEFAULT_MODEL = "gpt-4.1-mini"


def model_name() -> str:
    return os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def build_baseline_agent(connection: duckdb.DuckDBPyConnection) -> Any:
    """Baseline graph with the full marts schema in the prompt."""
    tables = load_tables(MARTS_DOCS_PATH, connection)
    schema_prompt = "\n\n".join(table.to_prompt() for table in tables)
    return build_graph(OpenAIChat(model_name()), connection, schema_prompt)


def as_eval_agent(graph: Any) -> Agent:
    """Adapt the graph to the evaluation ``Agent`` interface."""

    def answer(question: str) -> AgentAnswer:
        state = ask(graph, question)
        return AgentAnswer(
            sql=state.get("sql"),
            input_tokens=state.get("input_tokens", 0),
            output_tokens=state.get("output_tokens", 0),
        )

    return answer
