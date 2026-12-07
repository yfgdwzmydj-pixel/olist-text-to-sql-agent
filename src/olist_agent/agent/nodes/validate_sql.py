from collections.abc import Collection
from typing import Any

from olist_agent.agent.nodes import Node
from olist_agent.agent.sql_guard import UnsafeSQLError, validate_sql
from olist_agent.agent.state import AgentState


def make_validate_sql(allowed_tables: Collection[str]) -> Node:
    """Reject unsafe or unparseable SQL before it reaches the database."""

    def validate(state: AgentState) -> dict[str, Any]:
        sql = state.get("sql")
        if not sql:
            return {"error": "No SQL was generated."}
        try:
            return {"sql": validate_sql(sql, allowed_tables), "error": None}
        except UnsafeSQLError as error:
            return {"error": f"Validation failed: {error}"}

    return validate
