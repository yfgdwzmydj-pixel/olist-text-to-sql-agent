"""Static safety checks for LLM-generated SQL, run before anything touches the database."""

from collections.abc import Collection

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

DIALECT = "duckdb"
MARTS_SCHEMA = "marts"
MAX_ROWS = 1000

_WRITE_OR_ADMIN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Copy,
    exp.Attach,
    exp.Pragma,
    exp.Into,
    exp.Lock,
)


class UnsafeSQLError(ValueError):
    """The SQL is not a single, read-only query over the allowed tables."""


def validate_sql(sql: str, allowed_tables: Collection[str], *, max_rows: int = MAX_ROWS) -> str:
    """Return the query with a row limit applied, or raise :class:`UnsafeSQLError`."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except ParseError as error:
        raise UnsafeSQLError(f"SQL could not be parsed: {error}") from error

    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError("Only SELECT queries are allowed.")

    for node in tree.walk():
        if isinstance(node, _WRITE_OR_ADMIN_NODES):
            raise UnsafeSQLError(f"{type(node).__name__} statements are not allowed.")

    _check_tables(tree, set(allowed_tables))
    return _apply_row_limit(tree, max_rows).sql(dialect=DIALECT)


def _check_tables(tree: exp.Query, allowed_tables: set[str]) -> None:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name, schema = table.name.lower(), table.db.lower()
        if not name:
            raise UnsafeSQLError("Table functions such as read_csv are not allowed.")
        if not schema and name in cte_names:
            continue
        if schema != MARTS_SCHEMA or name not in allowed_tables:
            qualified = f"{schema}.{name}" if schema else name
            raise UnsafeSQLError(
                f"Unknown table {qualified}. Use one of: "
                + ", ".join(f"{MARTS_SCHEMA}.{t}" for t in sorted(allowed_tables))
            )


def _apply_row_limit(tree: exp.Query, max_rows: int) -> exp.Query:
    limit = tree.args.get("limit")
    expression = limit.expression if limit is not None else None
    current = int(expression.this) if isinstance(expression, exp.Literal) else None
    if current is None or current > max_rows:
        return tree.limit(max_rows, copy=False)
    return tree
