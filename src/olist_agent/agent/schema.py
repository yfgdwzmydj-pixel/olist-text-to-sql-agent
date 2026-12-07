"""Describe the warehouse marts for the LLM, using dbt docs plus live column types."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import yaml

MARTS_SCHEMA = "marts"


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    description: str


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]

    def to_prompt(self) -> str:
        lines = [f"Table {MARTS_SCHEMA}.{self.name}: {self.description}"]
        lines += [f"  - {c.name} ({c.data_type}): {c.description}" for c in self.columns]
        return "\n".join(lines)


def load_tables(docs_path: Path, connection: duckdb.DuckDBPyConnection) -> list[Table]:
    """Combine dbt model/column descriptions with the column types in the warehouse."""
    models = yaml.safe_load(docs_path.read_text())["models"]
    types = _column_types(connection)
    tables = []
    for model in models:
        name = model["name"]
        columns = tuple(
            Column(
                name=column["name"],
                data_type=types[name][column["name"]],
                description=column.get("description", "").strip(),
            )
            for column in model.get("columns", [])
        )
        tables.append(Table(name, " ".join(model["description"].split()), columns))
    return tables


def _column_types(connection: duckdb.DuckDBPyConnection) -> dict[str, dict[str, str]]:
    rows = connection.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = ?",
        [MARTS_SCHEMA],
    ).fetchall()
    types: dict[str, dict[str, str]] = {}
    for table, column, data_type in rows:
        types.setdefault(table, {})[column] = data_type
    return types
