"""Summarize saved eval runs as a Markdown table (mean over repeated runs).

Usage:
    python evals/report.py --since 20261208T0115     # runs after the doc fix
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).parent / "results"


def load_runs(since: str | None) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group run files by (agent, model), keeping runs at or after ``since``."""
    runs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        metadata = data.get("metadata")
        if metadata is None or (since and metadata["run_at"] < since):
            continue  # router runs have no metadata; older runs are filtered out
        runs[(metadata["agent"], metadata["model"])].append(data)
    return runs


def markdown_table(runs: dict[tuple[str, str], list[dict[str, Any]]]) -> str:
    header = (
        "| Agent | Model | Runs | Accuracy (mean) | Range | Easy | Medium | Hard "
        "| Invalid SQL | p50 latency | Cost / 105 questions |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for (agent, model), group in sorted(runs.items()):
        summaries = [run["summary"] for run in group]
        accuracy = [s["accuracy"] * 100 for s in summaries]

        def mean(key: str, items: list[dict[str, Any]] = summaries) -> float:
            return statistics.mean(float(item[key]) for item in items)

        by_difficulty = {
            level: statistics.mean(s["accuracy_by_difficulty"][level] for s in summaries) * 100
            for level in ("easy", "medium", "hard")
        }
        cost = statistics.mean(run["metadata"]["cost_usd"] for run in group)
        lines.append(
            f"| {agent} | {model} | {len(group)} | **{statistics.mean(accuracy):.1f}%** "
            f"| {min(accuracy):.1f}–{max(accuracy):.1f}% "
            f"| {by_difficulty['easy']:.1f}% | {by_difficulty['medium']:.1f}% "
            f"| {by_difficulty['hard']:.1f}% | {mean('invalid_sql_rate') * 100:.1f}% "
            f"| {mean('latency_p50_s'):.2f}s | ${cost:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", help="only include runs at or after this run_at timestamp")
    args = parser.parse_args()
    print(markdown_table(load_runs(args.since)))


if __name__ == "__main__":
    main()
