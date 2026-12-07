import pytest

from olist_agent.agent.sql_guard import MAX_ROWS, UnsafeSQLError, validate_sql

ALLOWED = {"fct_orders", "dim_customers"}


def test_adds_row_limit_to_plain_select() -> None:
    assert validate_sql("SELECT count(*) FROM marts.fct_orders", ALLOWED).endswith(
        f"LIMIT {MAX_ROWS}"
    )


def test_keeps_smaller_limit_and_caps_larger_one() -> None:
    assert validate_sql("SELECT * FROM marts.fct_orders LIMIT 5", ALLOWED).endswith("LIMIT 5")
    assert validate_sql("SELECT * FROM marts.fct_orders LIMIT 99999", ALLOWED).endswith(
        f"LIMIT {MAX_ROWS}"
    )


def test_allows_joins_ctes_unions_and_qualify() -> None:
    validate_sql(
        """
        WITH ranked AS (
            SELECT c.state, o.order_total FROM marts.fct_orders AS o
            JOIN marts.dim_customers AS c ON o.customer_id = c.customer_id
        )
        SELECT * FROM ranked QUALIFY row_number() OVER (ORDER BY order_total DESC) = 1
        UNION ALL SELECT state, 0 FROM marts.dim_customers
        """,
        ALLOWED,
    )


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DELETE FROM marts.fct_orders", "Only SELECT"),
        ("DROP TABLE marts.fct_orders", "Only SELECT"),
        ("SELECT 1; DROP TABLE marts.fct_orders", "Exactly one"),
        ("COPY marts.fct_orders TO 'out.csv'", "Only SELECT"),
        ("ATTACH 'other.db'", "Only SELECT"),
        ("SELECT * INTO stolen FROM marts.fct_orders", "Into"),
        ("SELECT * FROM read_csv('/etc/passwd')", "Table functions"),
        ("SELECT * FROM raw.orders", "Unknown table raw.orders"),
        ("SELECT * FROM fct_orders", "Unknown table fct_orders"),
        ("SELECT * FROM marts.secret_table", "Unknown table marts.secret_table"),
        ("SELEC broken", "Only SELECT"),
        ("SELECT (1", "could not be parsed"),
    ],
)
def test_rejects_unsafe_or_invalid_sql(sql: str, message: str) -> None:
    with pytest.raises(UnsafeSQLError, match=message):
        validate_sql(sql, ALLOWED)
