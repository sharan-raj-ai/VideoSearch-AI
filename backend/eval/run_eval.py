"""
Compare search modes on a labelled query set.

Usage (from backend/, with Qdrant running and the videos already indexed):
    python -m eval.run_eval eval/queries.json

queries.json format (see eval/queries.example.json):
    [{"video_id": "...", "query": "...", "relevant": [[start_s, end_s], ...]}
    (use "relevant": [] for a negative case: the event never happens), ...]

Prints a Markdown table you can paste into the README.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from src.ai_service import AIService
from src.config import get_settings
from src.evaluation import (
    EvalCase,
    EvalRow,
    false_alarm_rate,
    first_relevant_rank,
    format_table,
    found_precision_if_answered,
    is_relevant,
    jump_error,
    median_jump_error,
    mrr,
    positive_ranks,
    recall_at_k,
)
from src.search import MODES, search_video
from src.vector_db import get_vector_db

# Only these modes make a found / not-found decision.
FOUND_MODES = ("rerank", "verify")


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text())
    return [EvalCase(c["video_id"], c["query"], [tuple(w) for w in c["relevant"]]) for c in raw]


def build_ai(settings) -> AIService:
    """Not fast_retry: the limiter waits for a Groq slot, so no mode is measured in a degraded state."""
    return AIService(settings, groq_rpm=settings.groq_search_rpm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--tolerance", type=float, default=2.0, help="seconds of slack around each window")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--pause", type=float, default=0.7, help="seconds between queries (free-tier rate limits)")
    args = parser.parse_args()

    cases = load_cases(args.queries)
    settings = get_settings()
    db, ai = get_vector_db(), build_ai(settings)

    rows = []
    for mode in args.modes:
        ranks, latencies, jump_errors = [], [], []
        outcomes, negative_found = [], []
        degraded = 0
        for case in cases:
            started = time.perf_counter()
            outcome = search_video(case.query, case.video_id, 10, db, ai, settings, mode=mode)
            latencies.append(time.perf_counter() - started)
            degraded += outcome.degraded
            hits = outcome.hits
            ranks.append(first_relevant_rank([h.timestamp for h in hits], case.relevant, args.tolerance))
            top_relevant = bool(hits) and is_relevant(hits[0].timestamp, case.relevant, args.tolerance)
            if case.relevant:
                outcomes.append((outcome.found, top_relevant))
                if top_relevant:
                    jump_errors.append(jump_error(hits[0].timestamp, case.relevant))
            else:
                negative_found.append(outcome.found)
            time.sleep(args.pause)
        pos = positive_ranks(cases, ranks)
        has_found = mode in FOUND_MODES
        rows.append(
            EvalRow(
                mode,
                recall_at_k(pos, 1) if pos else None,
                recall_at_k(pos, 5) if pos else None,
                mrr(pos) if pos else None,
                median_jump_error(jump_errors),
                found_precision_if_answered(outcomes) if has_found else None,
                false_alarm_rate(negative_found) if has_found and negative_found else None,
                statistics.median(latencies) if latencies else None,
                degraded,
            )
        )

    print(f"\n{len(cases)} queries, ±{args.tolerance:g} s tolerance\n")
    print(format_table(rows))


if __name__ == "__main__":
    main()
