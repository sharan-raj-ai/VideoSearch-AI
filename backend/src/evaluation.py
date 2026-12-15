"""
Retrieval metrics for timestamped search.

A hit counts as relevant if its timestamp falls inside a labelled [start, end]
window, widened by `tolerance` seconds on each side.
"""

import statistics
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


def positive_ranks(cases: Sequence[EvalCase], ranks: Sequence[int | None]) -> list[int | None]:
    """Ranks of the positive cases only; negative cases (no labelled window) are excluded."""
    return [r for c, r in zip(cases, ranks, strict=True) if c.relevant]


def jump_error(timestamp: float, windows: Sequence[tuple[float, float]]) -> float:
    """Seconds between a hit's timestamp and the nearest labelled window start."""
    return min(abs(timestamp - start) for start, _ in windows)


def found_precision(outcomes: Sequence[tuple[bool, bool]]) -> float:
    """Share of found=True answers whose top hit is relevant; pairs are (found, has_relevant)."""
    claimed = [relevant for found, relevant in outcomes if found]
    return sum(claimed) / len(claimed) if claimed else 0.0


def false_alarm_rate(found_on_negatives: Sequence[bool]) -> float:
    """Share of negative queries that still answered found=True."""
    return sum(found_on_negatives) / len(found_on_negatives) if found_on_negatives else 0.0


def found_precision_if_answered(outcomes: Sequence[tuple[bool, bool]]) -> float | None:
    """`found_precision`, or None when the mode never answered found=true (nothing to measure)."""
    if not any(found for found, _ in outcomes):
        return None
    return found_precision(outcomes)


def median_jump_error(errors: Sequence[float]) -> float | None:
    return statistics.median(errors) if errors else None


@dataclass
class EvalRow:
    mode: str
    recall1: float | None
    recall5: float | None
    mrr: float | None
    jump_error: float | None  # seconds
    found_precision: float | None
    false_alarms: float | None
    latency: float | None  # seconds
    degraded: int = 0  # searches where an AI step failed and the answer fell back


def format_table(rows: Sequence[EvalRow]) -> str:
    """Markdown table; None values print as an en dash."""

    def fmt(value, template: str) -> str:
        return "–" if value is None else template.format(value)

    lines = [
        "| Mode | Recall@1 | Recall@5 | MRR | Jump error | Found precision | False alarms | Median latency "
        "| Degraded |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        cells = [
            r.mode,
            fmt(r.recall1, "{:.2f}"),
            fmt(r.recall5, "{:.2f}"),
            fmt(r.mrr, "{:.2f}"),
            fmt(r.jump_error, "{:.1f} s"),
            fmt(r.found_precision, "{:.2f}"),
            fmt(r.false_alarms, "{:.2f}"),
            fmt(None if r.latency is None else r.latency * 1000, "{:.0f} ms"),
            str(r.degraded),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
