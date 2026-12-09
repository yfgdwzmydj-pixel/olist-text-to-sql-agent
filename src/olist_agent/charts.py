"""Pick a simple chart for a query result, or none when a chart would not help."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

TIME_WORDS = ("date", "day", "week", "month", "quarter", "year", "hour")


@dataclass(frozen=True)
class ChartSpec:
    kind: Literal["bar", "line"]
    x: str
    y: str


def choose_chart(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> ChartSpec | None:
    """Bar chart for one label + one number per row; line chart when the label is time-like."""
    if len(rows) < 2 or len(columns) < 2:
        return None

    numeric = [i for i in range(len(columns)) if all(_is_number(row[i]) for row in rows)]
    labels = [i for i in range(len(columns)) if i not in numeric]
    if not numeric:
        return None

    if labels:
        x = labels[0]
    elif _is_time_column(columns[0]) and len(numeric) > 1:
        x = numeric[0]  # e.g. (month, revenue): both numeric, but month is the axis
    else:
        return None
    y_candidates = [i for i in numeric if i != x]
    if not y_candidates or len({row[x] for row in rows}) != len(rows):
        return None  # one bar per row only; repeated labels need a grouped chart

    kind: Literal["bar", "line"] = "line" if _is_time_column(columns[x]) else "bar"
    return ChartSpec(kind=kind, x=columns[x], y=columns[y_candidates[0]])


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_time_column(name: str) -> bool:
    return any(word in name.lower() for word in TIME_WORDS)
