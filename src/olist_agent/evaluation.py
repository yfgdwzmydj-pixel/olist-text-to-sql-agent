"""Execution-accuracy evaluation for text-to-SQL agents.

An answer counts as correct when running the agent's SQL returns the same rows as running the
gold SQL. Column names and column order are ignored, numbers are rounded to 2 decimals, and
row order only matters for questions marked ``ordered``.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import duckdb
import yaml

DIFFICULTIES = ("easy", "medium", "hard")

Row = tuple[Any, ...]


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    difficulty: str
    sql: str
    ordered: bool = False


@dataclass(frozen=True)
class AgentAnswer:
    """What an agent returns for one question."""

    sql: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    attempts: int = 1


class Agent(Protocol):
    def __call__(self, question: str) -> AgentAnswer: ...


@dataclass(frozen=True)
class QuestionResult:
    id: str
    difficulty: str
    correct: bool
    valid_sql: bool
    latency_s: float
    input_tokens: int
    output_tokens: int
    embedding_tokens: int
    attempts: int
    sql: str | None
    error: str | None = None


@dataclass(frozen=True)
class EvalSummary:
    total: int
    accuracy: float
    invalid_sql_rate: float
    latency_p50_s: float
    latency_p95_s: float
    input_tokens: int
    output_tokens: int
    embedding_tokens: int
    accuracy_by_difficulty: dict[str, float]


def load_questions(path: Path) -> list[EvalQuestion]:
    """Load and validate the eval set from YAML."""
    data = yaml.safe_load(path.read_text())
    questions = [EvalQuestion(**item) for item in data["questions"]]

    duplicates = [qid for qid, n in Counter(q.id for q in questions).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate question ids: {', '.join(sorted(duplicates))}")
    unknown = {q.difficulty for q in questions} - set(DIFFICULTIES)
    if unknown:
        raise ValueError(f"Unknown difficulty values: {', '.join(sorted(unknown))}")
    return questions


def execute(connection: duckdb.DuckDBPyConnection, sql: str) -> list[Row]:
    return [tuple(row) for row in connection.execute(sql).fetchall()]


def results_match(expected: Sequence[Row], actual: Sequence[Row], *, ordered: bool) -> bool:
    """Compare two result sets, ignoring column order and minor numeric differences."""
    expected_rows = [_normalize_row(row) for row in expected]
    actual_rows = [_normalize_row(row) for row in actual]
    if ordered:
        return expected_rows == actual_rows
    return Counter(expected_rows) == Counter(actual_rows)


def check_gold(
    questions: Sequence[EvalQuestion], connection: duckdb.DuckDBPyConnection
) -> dict[str, str]:
    """Run every gold query; return ``{question_id: problem}`` for any that fail or are empty."""
    problems: dict[str, str] = {}
    for question in questions:
        try:
            rows = execute(connection, question.sql)
        except duckdb.Error as error:
            problems[question.id] = f"error: {error}"
            continue
        if not rows or all(value is None for row in rows for value in row):
            problems[question.id] = "returned no data"
    return problems


def evaluate(
    agent: Agent,
    questions: Sequence[EvalQuestion],
    connection: duckdb.DuckDBPyConnection,
) -> list[QuestionResult]:
    """Ask the agent every question and score its SQL against the gold result."""
    results = []
    for question in questions:
        expected = execute(connection, question.sql)

        started = time.perf_counter()
        answer = agent(question.question)
        latency = time.perf_counter() - started

        correct, valid_sql, error = False, False, None
        if answer.sql is None:
            error = "agent returned no SQL"
        else:
            try:
                actual = execute(connection, answer.sql)
            except duckdb.Error as exc:
                error = str(exc)
            else:
                valid_sql = True
                correct = results_match(expected, actual, ordered=question.ordered)

        results.append(
            QuestionResult(
                id=question.id,
                difficulty=question.difficulty,
                correct=correct,
                valid_sql=valid_sql,
                latency_s=latency,
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
                embedding_tokens=answer.embedding_tokens,
                attempts=answer.attempts,
                sql=answer.sql,
                error=error,
            )
        )
    return results


def summarize(results: Sequence[QuestionResult]) -> EvalSummary:
    if not results:
        raise ValueError("No results to summarize")
    latencies = sorted(result.latency_s for result in results)
    by_difficulty = {
        difficulty: _share(r.correct for r in results if r.difficulty == difficulty)
        for difficulty in DIFFICULTIES
        if any(r.difficulty == difficulty for r in results)
    }
    return EvalSummary(
        total=len(results),
        accuracy=_share(r.correct for r in results),
        invalid_sql_rate=_share(not r.valid_sql for r in results),
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        embedding_tokens=sum(r.embedding_tokens for r in results),
        accuracy_by_difficulty=by_difficulty,
    )


def cost_usd(
    summary: EvalSummary, input_price: float, output_price: float, embedding_price: float = 0.0
) -> float:
    """Cost of a run given prices in USD per 1M input, output and embedding tokens."""
    return (
        summary.input_tokens * input_price
        + summary.output_tokens * output_price
        + summary.embedding_tokens * embedding_price
    ) / 1_000_000


def save_results(
    path: Path,
    summary: EvalSummary,
    results: Sequence[QuestionResult],
    metadata: dict[str, Any],
) -> None:
    """Write a run's metadata, summary and per-question results as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "summary": asdict(summary),
        "results": [asdict(result) for result in results],
    }
    path.write_text(json.dumps(payload, indent=2, default=str))


def _share(flags: Any) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def _percentile(sorted_values: Sequence[float], percent: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty sequence."""
    rank = math.ceil(percent / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def _normalize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float | Decimal):
        return round(float(value), 2)
    if isinstance(value, datetime):
        return (
            value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat()
        )
    if isinstance(value, date):
        return value.isoformat()
    return value


def _normalize_row(row: Row) -> Row:
    # Sort values so that column order does not affect the comparison.
    return tuple(sorted((_normalize_value(v) for v in row), key=repr))
