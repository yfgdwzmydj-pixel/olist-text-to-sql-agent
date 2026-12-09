"""Command-line entry point for the eval suite.

Usage:
    python evals/run.py --check-gold            # verify every gold query runs and returns data
    python evals/run.py --agent baseline        # score the baseline agent on all questions
    python evals/run.py --agent baseline --limit 5
    python evals/run.py --agent validated --sample 15 --min-accuracy 0.6   # CI smoke test
    python evals/run.py --router                # score the clarification step
"""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import yaml
from dotenv import load_dotenv

from olist_agent.agent.factory import (
    as_eval_agent,
    build_ambiguity_check,
    build_baseline_agent,
    build_retrieval_agent,
    build_validated_agent,
    model_name,
)
from olist_agent.config import PROJECT_ROOT, WAREHOUSE_PATH
from olist_agent.evaluation import (
    EvalQuestion,
    check_gold,
    cost_usd,
    evaluate,
    evaluate_router,
    evenly_spaced,
    load_questions,
    save_results,
    summarize,
)

EVALS_DIR = Path(__file__).parent
QUESTIONS_PATH = EVALS_DIR / "questions.yaml"
AMBIGUOUS_PATH = EVALS_DIR / "ambiguous.yaml"
RESULTS_DIR = EVALS_DIR / "results"

# USD per 1M tokens, standard tier: gpt-4.1-mini and text-embedding-3-small.
# Source: https://developers.openai.com/api/docs/pricing (checked 2026-12-07).
DEFAULT_INPUT_PRICE = 0.40
DEFAULT_OUTPUT_PRICE = 1.60
DEFAULT_EMBEDDING_PRICE = 0.02

AGENTS = {
    "baseline": build_baseline_agent,
    "retrieval": build_retrieval_agent,
    "validated": build_validated_agent,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-gold", action="store_true", help="validate the gold SQL")
    mode.add_argument("--agent", choices=sorted(AGENTS), help="agent variant to evaluate")
    mode.add_argument("--router", action="store_true", help="evaluate the clarification step")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="only run the first N questions")
    subset.add_argument("--sample", type=int, help="run N evenly spaced questions")
    parser.add_argument(
        "--output-dir", type=Path, default=RESULTS_DIR, help="where to save results"
    )
    parser.add_argument(
        "--min-accuracy", type=float, help="exit with an error if accuracy is below this (0-1)"
    )
    parser.add_argument("--input-price", type=float, default=DEFAULT_INPUT_PRICE)
    parser.add_argument("--output-price", type=float, default=DEFAULT_OUTPUT_PRICE)
    parser.add_argument("--embedding-price", type=float, default=DEFAULT_EMBEDDING_PRICE)
    args = parser.parse_args()

    questions = load_questions(QUESTIONS_PATH)[: args.limit]
    if args.sample:
        questions = evenly_spaced(questions, args.sample)
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        if args.check_gold:
            return _check_gold(questions, connection)

        load_dotenv(PROJECT_ROOT / ".env")
        if args.router:
            return _evaluate_router(questions, connection, args.input_price, args.output_price)
        agent = as_eval_agent(AGENTS[args.agent](connection))
        results = evaluate(agent, questions, connection)

    summary = summarize(results)
    cost = cost_usd(summary, args.input_price, args.output_price, args.embedding_price)
    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir.resolve() / f"{args.agent}_{started}.json"
    save_results(
        output,
        summary,
        results,
        {"agent": args.agent, "model": model_name(), "run_at": started, "cost_usd": cost},
    )

    print(f"Agent {args.agent} ({model_name()}) on {summary.total} questions")
    print(f"  execution accuracy : {summary.accuracy:.1%}")
    for difficulty, accuracy in summary.accuracy_by_difficulty.items():
        print(f"    {difficulty:<7}: {accuracy:.1%}")
    print(f"  invalid SQL rate   : {summary.invalid_sql_rate:.1%}")
    retried = sum(result.attempts > 1 for result in results)
    print(f"  questions retried  : {retried}")
    print(f"  latency p50 / p95  : {summary.latency_p50_s:.2f}s / {summary.latency_p95_s:.2f}s")
    print(f"  tokens in / out    : {summary.input_tokens:,} / {summary.output_tokens:,}")
    print(f"  embedding tokens   : {summary.embedding_tokens:,}")
    print(f"  cost               : ${cost:.4f}")
    print(f"  saved to           : {output}")
    if args.min_accuracy is not None and summary.accuracy < args.min_accuracy:
        print(f"FAIL: accuracy {summary.accuracy:.1%} is below {args.min_accuracy:.0%}")
        return 1
    return 0


def _evaluate_router(
    questions: list[EvalQuestion],
    connection: duckdb.DuckDBPyConnection,
    input_price: float,
    output_price: float,
) -> int:
    ambiguous = yaml.safe_load(AMBIGUOUS_PATH.read_text())["questions"]
    summary = evaluate_router(
        build_ambiguity_check(connection), ambiguous, [q.question for q in questions]
    )
    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = RESULTS_DIR / f"router_{started}.json"
    output.write_text(json.dumps({"model": model_name(), **asdict(summary)}, indent=2))
    cost = (summary.input_tokens * input_price + summary.output_tokens * output_price) / 1e6

    print(f"Clarification step ({model_name()})")
    print(f"  ambiguous questions caught : {summary.detection_rate:.1%} of {len(ambiguous)}")
    print(f"  clear questions flagged    : {summary.false_alarm_rate:.1%} of {len(questions)}")
    for question in summary.missed:
        print(f"    missed      : {question}")
    for question in summary.false_alarms:
        print(f"    false alarm : {question}")
    print(f"  cost                       : ${cost:.4f}")
    print(f"  saved to                   : {output.relative_to(PROJECT_ROOT)}")
    return 0


def _check_gold(questions: list[EvalQuestion], connection: duckdb.DuckDBPyConnection) -> int:
    problems = check_gold(questions, connection)
    for question_id, problem in problems.items():
        print(f"FAIL {question_id}: {problem}")
    print(f"{len(questions) - len(problems)}/{len(questions)} gold queries OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
