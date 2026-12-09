from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from olist_agent.evaluation import (
    AgentAnswer,
    EvalQuestion,
    check_gold,
    evaluate,
    evaluate_router,
    evenly_spaced,
    load_questions,
    results_match,
    summarize,
)

EVAL_SET = Path(__file__).parents[1] / "evals" / "questions.yaml"


@pytest.fixture
def connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE TABLE sales AS SELECT * FROM (VALUES ('a', 10), ('b', 20)) t(name, amount)")
    return con


def question(
    qid: str, sql: str, *, ordered: bool = False, difficulty: str = "easy"
) -> EvalQuestion:
    return EvalQuestion(
        id=qid, question=f"q {qid}", difficulty=difficulty, sql=sql, ordered=ordered
    )


# ----------------------------------------------------------------- results_match
def test_match_ignores_row_order_unless_ordered() -> None:
    expected = [("a", 1), ("b", 2)]
    actual = [("b", 2), ("a", 1)]
    assert results_match(expected, actual, ordered=False)
    assert not results_match(expected, actual, ordered=True)


def test_match_ignores_column_order_and_numeric_types() -> None:
    assert results_match([("a", Decimal("1.004"))], [(1.0, "a")], ordered=True)


def test_match_treats_midnight_timestamp_as_date() -> None:
    assert results_match([(date(2018, 1, 1),)], [(datetime(2018, 1, 1),)], ordered=False)


def test_match_detects_different_values_and_duplicates() -> None:
    assert not results_match([("a", 1)], [("a", 2)], ordered=False)
    assert not results_match([("a", 1)], [("a", 1), ("a", 1)], ordered=False)


# ------------------------------------------------------------------- evaluation
def test_evaluate_scores_correct_wrong_and_invalid_sql(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    questions = [
        question("q1", "SELECT sum(amount) FROM sales"),
        question("q2", "SELECT count(*) FROM sales", difficulty="hard"),
        question("q3", "SELECT max(amount) FROM sales", difficulty="hard"),
    ]
    answers = {
        "q q1": AgentAnswer("SELECT 30", input_tokens=10, output_tokens=2),
        "q q2": AgentAnswer("SELECT 3"),
        "q q3": AgentAnswer("SELECT nope FROM sales"),
    }

    results = evaluate(lambda text: answers[text], questions, connection)
    summary = summarize(results)

    assert [(r.correct, r.valid_sql) for r in results] == [
        (True, True),
        (False, True),
        (False, False),
    ]
    assert results[2].error is not None
    assert summary.accuracy == pytest.approx(1 / 3)
    assert summary.invalid_sql_rate == pytest.approx(1 / 3)
    assert summary.accuracy_by_difficulty == {"easy": 1.0, "hard": 0.0}
    assert summary.input_tokens == 10


def test_evaluate_handles_agent_without_sql(connection: duckdb.DuckDBPyConnection) -> None:
    results = evaluate(lambda _: AgentAnswer(None), [question("q1", "SELECT 1")], connection)
    assert not results[0].valid_sql
    assert results[0].error == "agent returned no SQL"


def test_check_gold_reports_failing_and_empty_queries(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    problems = check_gold(
        [
            question("ok", "SELECT * FROM sales"),
            question("broken", "SELECT * FROM missing_table"),
            question("empty", "SELECT * FROM sales WHERE amount > 100"),
        ],
        connection,
    )
    assert set(problems) == {"broken", "empty"}


# ---------------------------------------------------------------------- eval set
def test_eval_set_is_large_and_balanced() -> None:
    questions = load_questions(EVAL_SET)
    assert len(questions) >= 100
    assert {q.difficulty for q in questions} == {"easy", "medium", "hard"}


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "q.yaml"
    path.write_text(
        "questions:\n"
        "  - {id: a, question: x, difficulty: easy, sql: SELECT 1}\n"
        "  - {id: a, question: y, difficulty: easy, sql: SELECT 2}\n"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_questions(path)


def test_evaluate_router_counts_misses_and_false_alarms() -> None:
    def check(question: str) -> tuple[str | None, int, int]:
        return ("Which one?" if "best" in question else None), 5, 1

    summary = evaluate_router(
        check,
        ambiguous=["best sellers?", "top products?"],
        clear=["How many orders?", "best-rated category by average score?"],
    )

    assert summary.detection_rate == 0.5
    assert summary.missed == ["top products?"]
    assert summary.false_alarm_rate == 0.5
    assert summary.false_alarms == ["best-rated category by average score?"]
    assert summary.input_tokens == 20


def test_evenly_spaced_sample_covers_all_difficulties() -> None:
    questions = load_questions(EVAL_SET)
    sample = evenly_spaced(questions, 15)
    assert len(sample) == 15
    assert len({q.id for q in sample}) == 15
    assert {q.difficulty for q in sample} == {"easy", "medium", "hard"}
    assert evenly_spaced(questions[:3], 10) == questions[:3]
