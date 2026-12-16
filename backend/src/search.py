"""
Search pipeline: rewrite -> hybrid retrieval per query -> RRF -> rerank -> dedupe ->
double-check -> assemble.

Modes (also used by the evaluation script):
- "dense":   vector similarity only (text + image vectors)
- "hybrid":  dense + BM25, fused with RRF in Qdrant
- "rerank":  query rewrites, hybrid per query fused with RRF, then the Jina reranker
             reorders text-bearing candidates; `found` from absolute rerank scores
- "verify":  "rerank", then one vision call double-checks the top event candidates
"""

from dataclasses import dataclass
from typing import Literal

from loguru import logger
from qdrant_client.http import models

from .ai_service import AIProvider, AIServiceError
from .config import Settings
from .fusion import RRF_K, order_by_score, rrf
from .sparse import encode_query
from .vector_db import VectorDB
from .verify import Verdict, verify_candidates

CANDIDATE_POOL = 30
DEDUP_WINDOW_SECONDS = 2.0
MODES = ("dense", "hybrid", "rerank", "verify")

Verification = Literal["confirmed", "possible", "unverified"]


@dataclass
class Hit:
    kind: str  # "event" | "speech"
    start: float
    end: float | None
    timestamp: float  # the jump point
    text: str | None
    thumbnail: str | None
    verification: Verification
    explanation: str | None
    score: float  # relative relevance in [0, 1]; the best hit is 1.0
    supports_found: bool = False  # may be listed as a match when `found` is true


@dataclass
class SearchOutcome:
    hits: list[Hit]
    found: bool
    indexed_until: float | None
    degraded: bool  # an AI step failed and the answer fell back


def _dedupe(candidates: list[dict], window: float = DEDUP_WINDOW_SECONDS) -> list[dict]:
    """Keep the best candidate per time window and kind."""
    kept: list[dict] = []
    for cand in candidates:
        clash = any(k["kind"] == cand["kind"] and abs(k["timestamp"] - cand["timestamp"]) < window for k in kept)
        if not clash:
            kept.append(cand)
    return kept


def _rerank_text_slots(
    query: str, order: list[str], by_id: dict[str, dict], ai: AIProvider
) -> tuple[list[str], dict[str, float]]:
    """
    Reorder the text-bearing candidates by reranker score, in the slots they already
    occupy. Purely visual moments (nothing to rerank) keep their positions and get no
    score. Raises AIServiceError if the reranker fails.
    """
    text_ids = [i for i in order if by_id[i].get("text")]
    if not text_ids:
        return order, {}
    scores = dict(zip(text_ids, ai.rerank(query, [by_id[i]["text"] for i in text_ids]), strict=True))
    reranked = iter(sorted(text_ids, key=lambda i: scores[i], reverse=True))
    return [next(reranked) if by_id[i].get("text") else i for i in order], scores


def _queries(query: str, ai: AIProvider) -> tuple[list[str], bool]:
    """`[query, *rewrites]` and whether the rewrite step failed."""
    try:
        rewrites = ai.rewrite_query(query)
    except AIServiceError as exc:
        logger.warning("Query rewrite failed, using the original query only: {}", exc)
        return [query], True
    queries = [query]
    for text in rewrites:
        text = text.strip() if isinstance(text, str) else ""
        if text and text not in queries:
            queries.append(text)
    return queries, False


def _retrieve(queries: list[str], video_id: str, db: VectorDB, ai: AIProvider, use_sparse: bool) -> dict[str, dict]:
    """Candidates for every query, fused with RRF; returned in fused order."""
    vectors = ai.embed_texts(queries, is_query=True)  # one call; quota errors propagate
    rankings: list[list[str]] = []
    by_id: dict[str, dict] = {}
    for text, vector in zip(queries, vectors, strict=True):
        indices, values = encode_query(text)
        sparse = models.SparseVector(indices=indices, values=values)
        found = db.candidates(video_id, vector, sparse, CANDIDATE_POOL, use_sparse=use_sparse)
        for cand in found:
            by_id.setdefault(cand["id"], cand)
        rankings.append([c["id"] for c in found])
    fused = order_by_score(rrf(rankings))[:CANDIDATE_POOL]  # several queries must not inflate the rerank pool
    return {i: by_id[i] for i in fused}


def _passes(cand: dict, scores: dict[str, float], settings: Settings) -> bool:
    """The absolute rerank-score test; image-only events have no score and never pass."""
    score = scores.get(cand["id"])
    if score is None:
        return False
    threshold = settings.speech_min_score if cand["kind"] == "speech" else settings.unverified_min_score
    return score >= threshold


def _usage(ai: AIProvider) -> dict[str, int]:
    usage = getattr(ai, "usage", None)
    return dict(usage()) if callable(usage) else {}


def _log_spend(mode: str, query: str, before: dict[str, int], after: dict[str, int]) -> None:
    """One info line with this question's provider usage (Groq/Jina calls, Jina tokens); no keys, no query text."""
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] - before.get(k, 0)}
    logger.info("Search spend: mode={} query_chars={} usage={}", mode, len(query), delta)


def search_video(
    query: str,
    video_id: str,
    top_k: int,
    db: VectorDB,
    ai: AIProvider,
    settings: Settings,
    mode: str = "verify",
    indexed_until: float | None = None,
) -> SearchOutcome:
    if mode not in MODES:
        raise ValueError(f"Unknown search mode: {mode}")
    usage_before = _usage(ai)
    smart = mode in ("rerank", "verify")
    degraded = False

    queries = [query]
    if smart and settings.enable_query_rewrite:
        queries, failed = _queries(query, ai)
        degraded |= failed

    by_id = _retrieve(queries, video_id, db, ai, use_sparse=(mode != "dense"))
    for c in by_id.values():
        c["timestamp"] = float(c["peak"] if c.get("peak") is not None else c["start"])
    order = list(by_id)

    scores: dict[str, float] = {}
    if smart and order:
        try:
            order, scores = _rerank_text_slots(query, order, by_id, ai)
        except AIServiceError as exc:
            logger.warning("Rerank skipped: {}", exc)
            degraded = True

    pool = _dedupe([by_id[i] for i in order])

    verdicts: dict[str, Verdict] | None = None
    if mode == "verify" and settings.enable_verification:
        events = [c for c in pool if c["kind"] == "event"][: settings.verify_top_n]
        verdicts = verify_candidates(query, events, ai, settings, video_id) if events else {}
        if verdicts is None:
            degraded = True
    verified = bool(verdicts)  # at least one candidate was actually double-checked

    def status(cand: dict) -> Verification:
        verdict = (verdicts or {}).get(cand["id"])
        if verdict is None:
            return "unverified"
        return "confirmed" if verdict.match else "possible"

    if verified:
        confirmed = [c for c in pool if status(c) == "confirmed"]
        speech = [c for c in pool if c["kind"] == "speech" and _passes(c, scores, settings)]
        chosen = {c["id"] for c in confirmed + speech}
        pool = confirmed + speech + [c for c in pool if c["id"] not in chosen]
    top = pool[:top_k]

    def supports(cand: dict) -> bool:
        """Whether this row can be listed as a match when the answer is "found"."""
        if not smart:
            return True  # dense / hybrid make no found decision; every returned row is a candidate match
        if verified:
            return status(cand) == "confirmed" or (cand["kind"] == "speech" and _passes(cand, scores, settings))
        return _passes(cand, scores, settings)

    found = any(supports(c) for c in top)

    # Rank-based relevance relative to the best hit (RRF-style decay), so scores
    # mean the same thing in every mode.
    def relevance(rank: int) -> float:
        return round((RRF_K + 1) / (RRF_K + rank), 4)

    hits = []
    for rank, c in enumerate(top, start=1):
        verdict = (verdicts or {}).get(c["id"])
        state = status(c)
        hits.append(
            Hit(
                kind=c["kind"],
                start=float(c["start"]),
                end=c.get("end"),
                timestamp=verdict.timestamp if state == "confirmed" else c["timestamp"],
                text=c.get("text"),
                thumbnail=c.get("thumbnail"),
                verification=state,
                explanation=(verdict.explanation or None) if verdict else None,
                score=relevance(rank),
                supports_found=supports(c),
            )
        )
    _log_spend(mode, query, usage_before, _usage(ai))
    return SearchOutcome(hits=hits, found=found, indexed_until=indexed_until, degraded=degraded)
