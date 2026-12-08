"""Detect ambiguous questions and pause the graph to ask the user (human-in-the-loop)."""

import json
from typing import Any

from langgraph.types import interrupt

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes import Node
from olist_agent.agent.state import AgentState

SYSTEM_PROMPT = """You review business questions about an e-commerce marketplace
before any SQL is written.
Available data:

{schema}

Decide whether the question can be answered with one SQL query without guessing.
A question is AMBIGUOUS only when reasonable analysts would produce materially different answers:
- an undefined measure (e.g. "sales" or "best" without saying by count, item price or order total)
- a missing scope that changes the result (e.g. "recently", "last year" with no date)
- a concept the data cannot measure directly (e.g. profit, returns, satisfaction without a score)
If the question already states its measure and scope, it is NOT ambiguous.

Respond with JSON only:
{{"ambiguous": true or false,
 "clarifying_question": "one short question for the user, or empty"}}"""


def parse_decision(text: str) -> str | None:
    """Return the clarifying question if the model judged the question ambiguous."""
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None  # if the check itself fails, do not block the user
    if not isinstance(data, dict) or data.get("ambiguous") is not True:
        return None
    question = str(data.get("clarifying_question") or "").strip()
    return question or None


def make_check_ambiguity(llm: LLM) -> Node:
    def check_ambiguity(state: AgentState) -> dict[str, Any]:
        system = SYSTEM_PROMPT.format(schema=state["schema_prompt"])
        response = llm.complete(system, state["question"])
        return {
            "clarifying_question": parse_decision(response.text),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }

    return check_ambiguity


def ask_user(state: AgentState) -> dict[str, Any]:
    """Pause until the caller resumes the graph with the user's reply."""
    reply = interrupt(state["clarifying_question"])
    return {"clarification": str(reply)}
