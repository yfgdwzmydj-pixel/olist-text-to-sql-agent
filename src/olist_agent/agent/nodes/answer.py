from typing import Any

from olist_agent.agent.llm import LLM
from olist_agent.agent.nodes import Node
from olist_agent.agent.state import AgentState

SYSTEM_PROMPT = """You explain SQL query results to a business user.
Answer the question in one to three sentences using only the result rows provided.
Amounts are in Brazilian reais (BRL). Do not invent numbers."""

PREVIEW_ROWS = 20


def make_answer(llm: LLM) -> Node:
    def answer(state: AgentState) -> dict[str, Any]:
        if state.get("error"):
            return {"answer": f"Sorry, I couldn't answer that: {state['error']}"}
        rows = state.get("rows", [])
        preview = "\n".join(str(row) for row in rows[:PREVIEW_ROWS])
        user = (
            f"Question: {state['question']}\n"
            f"Columns: {state.get('columns', [])}\n"
            f"Rows ({len(rows)} total, first {min(len(rows), PREVIEW_ROWS)} shown):\n{preview}"
        )
        response = llm.complete(SYSTEM_PROMPT, user)
        return {
            "answer": response.text.strip(),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }

    return answer
