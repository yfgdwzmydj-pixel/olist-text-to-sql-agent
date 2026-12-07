"""State passed between the agent's graph nodes."""

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    tables: list[str]  # tables given to the LLM
    schema_prompt: str
    sql: str | None
    attempts: int  # SQL generation attempts so far
    columns: list[str]
    rows: list[tuple[Any, ...]]
    error: str | None
    answer: str
    # Token usage is summed across every model call in the graph.
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    embedding_tokens: Annotated[int, operator.add]
