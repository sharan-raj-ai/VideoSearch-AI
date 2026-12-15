"""
Compare search modes on a labelled query set.

Usage (from backend/, with Qdrant running and the videos already indexed):
    python -m eval.run_eval eval/queries.json

queries.json format (see eval/queries.example.json):
    [{"video_id": "...", "query": "...", "relevant": [[start_s, end_s], ...]}, ...]

Prints a Markdown table you can paste into the README.
"""

import argparse
import json
import time
from pathlib import Path

from src.ai_service import get_ai_service
from src.config import get_settings
from src.evaluation import EvalCase, first_relevant_rank, mrr, recall_at_k
from src.search import search_video
from src.vector_db import get_vector_db

MODES = ("dense", "hybrid", "rerank")


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text())
    return [EvalCase(c["video_id"], c["query"], [tuple(w) for w in c["relevant"]]) for c in raw]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--tolerance", type=float, default=2.0, help="seconds of slack around each window")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--pause", type=float, default=0.7, help="seconds between queries (free-tier rate limits)")
    args = parser.parse_args()

    cases = load_cases(args.queries)
    db, ai, settings = get_vector_db(), get_ai_service(), get_settings()

    rows = []
    for mode in args.modes:
        ranks, latencies = [], []
        for case in cases:
            started = time.perf_counter()
            hits = search_video(case.query, case.video_id, 10, db, ai, settings, mode=mode).hits
            latencies.append(time.perf_counter() - started)
            ranks.append(first_relevant_rank([h.timestamp for h in hits], case.relevant, args.tolerance))
            time.sleep(args.pause)
        latencies.sort()
        rows.append((mode, recall_at_k(ranks, 1), recall_at_k(ranks, 5), mrr(ranks), latencies[len(latencies) // 2]))

    print(f"\n{len(cases)} queries, ±{args.tolerance:g} s tolerance\n")
    print("| Mode | Recall@1 | Recall@5 | MRR | Median latency |")
    print("| --- | --- | --- | --- | --- |")
    for mode, r1, r5, m, lat in rows:
        print(f"| {mode} | {r1:.2f} | {r5:.2f} | {m:.2f} | {lat * 1000:.0f} ms |")


if __name__ == "__main__":
    main()
