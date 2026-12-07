"""Command-line entry point for the eval suite.

Usage:
    python evals/run.py --check-gold            # verify every gold query runs and returns data
    python evals/run.py --agent baseline        # score the baseline agent on all questions
    python evals/run.py --agent baseline --limit 5
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import duckdb
from dotenv import load_dotenv

from olist_agent.agent.factory import (
    as_eval_agent,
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
    load_questions,
    save_results,
    summarize,
)

EVALS_DIR = Path(__file__).parent
QUESTIONS_PATH = EVALS_DIR / "questions.yaml"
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
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--input-price", type=float, default=DEFAULT_INPUT_PRICE)
    parser.add_argument("--output-price", type=float, default=DEFAULT_OUTPUT_PRICE)
    parser.add_argument("--embedding-price", type=float, default=DEFAULT_EMBEDDING_PRICE)
    args = parser.parse_args()

    questions = load_questions(QUESTIONS_PATH)[: args.limit]
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        if args.check_gold:
            return _check_gold(questions, connection)

        load_dotenv(PROJECT_ROOT / ".env")
        agent = as_eval_agent(AGENTS[args.agent](connection))
        results = evaluate(agent, questions, connection)

    summary = summarize(results)
    cost = cost_usd(summary, args.input_price, args.output_price, args.embedding_price)
    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = RESULTS_DIR / f"{args.agent}_{started}.json"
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
    print(f"  saved to           : {output.relative_to(PROJECT_ROOT)}")
    return 0


def _check_gold(questions: list[EvalQuestion], connection: duckdb.DuckDBPyConnection) -> int:
    problems = check_gold(questions, connection)
    for question_id, problem in problems.items():
        print(f"FAIL {question_id}: {problem}")
    print(f"{len(questions) - len(problems)}/{len(questions)} gold queries OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
