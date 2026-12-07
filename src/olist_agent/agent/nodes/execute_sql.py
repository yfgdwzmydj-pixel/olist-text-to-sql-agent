from typing import Any

import duckdb

from olist_agent.agent.nodes import Node
from olist_agent.agent.state import AgentState

MAX_ROWS = 1000


def make_execute_sql(
    connection: duckdb.DuckDBPyConnection,
) -> Node:
    def execute_sql(state: AgentState) -> dict[str, Any]:
        sql = state.get("sql")
        if not sql:
            return {"error": "No SQL was generated.", "columns": [], "rows": []}
        try:
            cursor = connection.execute(sql)
            columns = [column[0] for column in cursor.description or []]
            rows = [tuple(row) for row in cursor.fetchmany(MAX_ROWS)]
        except duckdb.Error as error:
            return {"error": str(error), "columns": [], "rows": []}
        return {"error": None, "columns": columns, "rows": rows}

    return execute_sql
