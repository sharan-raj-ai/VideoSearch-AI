"""Reciprocal Rank Fusion (RRF) for combining ranked lists."""

from collections.abc import Hashable, Sequence

RRF_K = 60


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = RRF_K) -> dict[Hashable, float]:
    """
    Fuse ranked lists of ids. Each list contributes 1 / (k + rank) for every id it
    contains (rank starts at 1). Ids missing from a list get nothing from it.
    """
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def order_by_score(scores: dict[Hashable, float]) -> list[Hashable]:
    return sorted(scores, key=lambda item: scores[item], reverse=True)
