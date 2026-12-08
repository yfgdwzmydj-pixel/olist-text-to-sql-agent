import re
from typing import Any

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes import Node
from olist_agent.agent.state import AgentState

SYSTEM_PROMPT = """You are an expert analytics engineer writing DuckDB SQL.
Answer the user's question with a single read-only SELECT query over these tables:

{schema}

Rules:
- Always qualify tables with the marts schema, e.g. marts.fct_orders.
- Use customer_unique_id when counting customers.
- Filter on order_status only when the question names a status (e.g. delivered, canceled).
- Round decimal results to 2 places.
- Return only the SQL inside a ```sql code block, with no explanation."""

RETRY_PROMPT = """{question}

Your previous query failed.
Query:
{sql}
Error:
{error}

Write a corrected query."""

_CODE_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Pull the SQL out of a fenced code block, falling back to the raw text."""
    match = _CODE_BLOCK.search(text)
    sql = (match.group(1) if match else text).strip().rstrip(";").strip()
    return sql or None


def question_with_clarification(state: AgentState) -> str:
    """The user's question, plus the clarification exchange if there was one."""
    if not state.get("clarification"):
        return state["question"]
    return (
        f"{state['question']}\n\n"
        f"Clarifying question: {state.get('clarifying_question')}\n"
        f"User's answer: {state['clarification']}"
    )


def make_generate_sql(llm: LLM) -> Node:
    def generate_sql(state: AgentState) -> dict[str, Any]:
        system = SYSTEM_PROMPT.format(schema=state["schema_prompt"])
        user = question_with_clarification(state)
        if state.get("error"):
            user = RETRY_PROMPT.format(question=user, sql=state.get("sql"), error=state["error"])
        response = llm.complete(system, user)
        return {
            "sql": extract_sql(response.text),
            "error": None,
            "attempts": state.get("attempts", 0) + 1,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }

    return generate_sql
