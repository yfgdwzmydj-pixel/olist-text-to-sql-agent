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
- Round decimal results to 2 places.
- Return only the SQL inside a ```sql code block, with no explanation."""

_CODE_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Pull the SQL out of a fenced code block, falling back to the raw text."""
    match = _CODE_BLOCK.search(text)
    sql = (match.group(1) if match else text).strip().rstrip(";").strip()
    return sql or None


def make_generate_sql(llm: LLM, schema_prompt: str) -> Node:
    system = SYSTEM_PROMPT.format(schema=schema_prompt)

    def generate_sql(state: AgentState) -> dict[str, Any]:
        response = llm.complete(system, state["question"])
        return {
            "sql": extract_sql(response.text),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }

    return generate_sql
