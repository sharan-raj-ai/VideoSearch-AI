"""
Search pipeline: query embedding -> hybrid retrieval -> optional rerank -> dedup.

Modes (also used by the evaluation script):
- "dense":   vector similarity only
- "hybrid":  vector + BM25, fused with RRF in Qdrant
- "rerank":  hybrid, then a cross-encoder reorders text-bearing candidates
"""

from dataclasses import dataclass

from loguru import logger
from qdrant_client.http import models

from .ai_service import AIProvider, AIServiceError
from .fusion import RRF_K
from .sparse import encode_query
from .vector_db import VectorDB

CANDIDATE_POOL = 30
DEDUP_WINDOW_SECONDS = 2.0


@dataclass
class Hit:
    timestamp: float
    score: float  # relative relevance in [0, 1]; the best hit is 1.0
    type: str
    text: str | None
    thumbnail: str | None
    end: float | None


def _dedupe(candidates: list[dict], window: float = DEDUP_WINDOW_SECONDS) -> list[dict]:
    """Keep the best candidate per time window and modality."""
    kept: list[dict] = []
    for cand in candidates:
        clash = any(k["type"] == cand["type"] and abs(k["timestamp"] - cand["timestamp"]) < window for k in kept)
        if not clash:
            kept.append(cand)
    return kept


def _rerank_text_slots(query: str, order: list[str], by_id: dict[str, dict], ai: AIProvider) -> list[str]:
    """
    Reorder the text-bearing candidates by reranker score, in the slots they already
    occupy. Purely visual moments (nothing to rerank) keep their positions.
    """
    text_ids = [i for i in order if by_id[i].get("text")]
    if not text_ids:
        return order
    try:
        scores = ai.rerank(query, [by_id[i]["text"] for i in text_ids])
    except AIServiceError as exc:
        logger.warning("Rerank skipped: {}", exc)
        return order
    reranked = iter(i for _, i in sorted(zip(scores, text_ids), key=lambda p: p[0], reverse=True))
    return [next(reranked) if by_id[i].get("text") else i for i in order]


def search_video(
    query: str,
    video_id: str,
    top_k: int,
    vector_db: VectorDB,
    ai: AIProvider,
    mode: str = "rerank",
) -> list[Hit]:
    if mode not in {"dense", "hybrid", "rerank"}:
        raise ValueError(f"Unknown search mode: {mode}")

    dense_q = ai.embed_texts([query], is_query=True)[0]
    indices, values = encode_query(query)
    sparse_q = models.SparseVector(indices=indices, values=values)

    candidates = vector_db.candidates(video_id, dense_q, sparse_q, CANDIDATE_POOL, use_sparse=(mode != "dense"))
    if not candidates:
        return []
    # Interim mapping onto the legacy Hit shape (replaced by the search rewrite).
    for c in candidates:
        c["type"] = "visual" if c["kind"] == "event" else "audio"
        c["timestamp"] = c["peak"] if c.get("peak") is not None else c["start"]

    by_id = {c["id"]: c for c in candidates}
    order = [c["id"] for c in candidates]  # first-stage (retrieval) order

    if mode == "rerank":
        order = _rerank_text_slots(query, order, by_id, ai)

    top = _dedupe([by_id[i] for i in order])[:top_k]
    if not top:
        return []

    # Rank-based relevance relative to the best hit (RRF-style decay), so scores
    # mean the same thing in every mode.
    def relevance(rank: int) -> float:
        return round((RRF_K + 1) / (RRF_K + rank), 4)

    return [
        Hit(
            timestamp=float(c["timestamp"]),
            score=relevance(rank),
            type=c["type"],
            text=c.get("text"),
            thumbnail=c.get("thumbnail"),
            end=c.get("end"),
        )
        for rank, c in enumerate(top, start=1)
    ]
