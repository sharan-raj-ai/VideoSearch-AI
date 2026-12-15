"""
Retrieval metrics for timestamped search.

A hit counts as relevant if its timestamp falls inside a labelled [start, end]
window, widened by `tolerance` seconds on each side.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class EvalCase:
    video_id: str
    query: str
    relevant: list[tuple[float, float]]  # [start, end] windows in seconds


def is_relevant(timestamp: float, windows: Sequence[tuple[float, float]], tolerance: float) -> bool:
    return any(start - tolerance <= timestamp <= end + tolerance for start, end in windows)


def first_relevant_rank(timestamps: Sequence[float], windows, tolerance: float) -> int | None:
    for rank, ts in enumerate(timestamps, start=1):
        if is_relevant(ts, windows, tolerance):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Share of queries with at least one relevant hit in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    """Mean reciprocal rank of the first relevant hit (0 when none is found)."""
    return sum(1.0 / r for r in ranks if r) / len(ranks) if ranks else 0.0
