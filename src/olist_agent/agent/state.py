"""State passed between the agent's graph nodes."""

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    sql: str | None
    columns: list[str]
    rows: list[tuple[Any, ...]]
    error: str | None
    answer: str
    # Token usage is summed across every LLM call in the graph.
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
