"""Command-line entry point for the eval suite.

Usage:
    python evals/run.py --check-gold    # verify every gold query runs and returns data
"""

import argparse
import sys
from pathlib import Path

import duckdb

from olist_agent.config import WAREHOUSE_PATH
from olist_agent.evaluation import check_gold, load_questions

QUESTIONS_PATH = Path(__file__).parent / "questions.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-gold", action="store_true", help="validate the gold SQL")
    args = parser.parse_args()
    if not args.check_gold:
        parser.error("nothing to do; pass --check-gold")

    questions = load_questions(QUESTIONS_PATH)
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        problems = check_gold(questions, connection)

    for question_id, problem in problems.items():
        print(f"FAIL {question_id}: {problem}")
    print(f"{len(questions) - len(problems)}/{len(questions)} gold queries OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
