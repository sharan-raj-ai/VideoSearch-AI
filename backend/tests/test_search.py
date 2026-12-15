import pytest

from src.search import search_video
from src.vector_db import Moment

VIDEO = "11111111-1111-1111-1111-111111111111"
OTHER = "22222222-2222-2222-2222-222222222222"


def audio(video_id, t, text, vec):
    return Moment(video_id=video_id, type="audio", timestamp=t, end=t + 3, text=text, embedding=vec(text))


def visual(video_id, t, label, vec, caption=None):
    return Moment(
        video_id=video_id,
        type="visual",
        timestamp=t,
        text=caption,
        embedding=vec(label),
        thumbnail=f"{video_id}_{t:.2f}.jpg",
    )


@pytest.fixture
def indexed(db, vec):
    db.upsert(
        [
            audio(VIDEO, 10, "Quarterly revenue grew twenty percent", vec),
            audio(VIDEO, 40, "The weather in Bengaluru was pleasant", vec),
            audio(VIDEO, 70, "Next we cover the Zorblax integration", vec),
            visual(VIDEO, 5, "drone shot of a forest", vec),
            visual(VIDEO, 6, "drone shot of a forest, one second later", vec),
            audio(OTHER, 12, "Quarterly revenue grew twenty percent", vec),
        ]
    )
    return db


def test_dense_finds_semantically_matching_frame(indexed, ai):
    ai.aliases["aerial view of trees"] = "drone shot of a forest"
    hits = search_video("aerial view of trees", VIDEO, 3, indexed, ai, mode="dense")
    assert hits[0].type == "visual"
    assert hits[0].timestamp == 5
    assert hits[0].score == 1.0


def test_hybrid_finds_exact_keyword_by_bm25(indexed, ai):
    # The fake dense vectors carry no meaning for this query, so only BM25 can find it.
    hybrid = search_video("zorblax", VIDEO, 3, indexed, ai, mode="hybrid")
    assert hybrid[0].timestamp == 70
    assert "Zorblax" in hybrid[0].text


def test_results_are_scoped_to_one_video(indexed, ai):
    hits = search_video("revenue", VIDEO, 10, indexed, ai, mode="hybrid")
    assert hits
    assert all(h.timestamp != 12 for h in hits)


def test_near_duplicate_moments_are_collapsed(indexed, ai):
    ai.aliases["forest"] = "drone shot of a forest"
    hits = search_video("forest", VIDEO, 10, indexed, ai, mode="dense")
    visual_times = [h.timestamp for h in hits if h.type == "visual"]
    assert visual_times.count(5) + visual_times.count(6) == 1


def test_rerank_promotes_the_passage_the_reranker_prefers(indexed, ai):
    ai.rerank_scores = {"The weather in Bengaluru was pleasant": 0.99}
    hits = search_video("how was the climate", VIDEO, 3, indexed, ai, mode="rerank")
    assert hits[0].timestamp == 40


def test_rerank_failure_falls_back_to_hybrid(indexed, ai):
    ai.fail_rerank = True
    hits = search_video("revenue", VIDEO, 3, indexed, ai, mode="rerank")
    assert hits[0].timestamp == 10


def test_scores_are_relative_and_bounded(indexed, ai):
    hits = search_video("revenue percent", VIDEO, 5, indexed, ai, mode="hybrid")
    assert hits[0].score == 1.0
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_unknown_mode_is_rejected(indexed, ai):
    with pytest.raises(ValueError):
        search_video("x", VIDEO, 3, indexed, ai, mode="magic")


def test_delete_removes_only_that_video(indexed):
    assert indexed.delete_video(VIDEO) == 5
    assert indexed.count(VIDEO) == 0
    assert indexed.count(OTHER) == 1


def test_rerank_keeps_visual_moments_in_place(indexed, ai):
    ai.aliases["forest"] = "drone shot of a forest"
    before = search_video("forest", VIDEO, 5, indexed, ai, mode="hybrid")
    ai.rerank_scores = {"Next we cover the Zorblax integration": 0.9}
    after = search_video("forest", VIDEO, 5, indexed, ai, mode="rerank")
    visual_rank = lambda hits: [i for i, h in enumerate(hits) if h.type == "visual"]  # noqa: E731
    assert visual_rank(before) == visual_rank(after)
    first_audio = next(h for h in after if h.type == "audio")
    assert "Zorblax" in first_audio.text


def test_sparse_prefetch_ignores_zero_score_points(db, vec):
    """Regression: Qdrant server returns score-0 sparse hits under a filter; they must not reach fusion."""
    captured = {}
    real_query = db.client.query_points

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_query(*args, **kwargs)

    db.client.query_points = spy
    from qdrant_client.http import models

    db.candidates(VIDEO, vec("q"), models.SparseVector(indices=[1], values=[1.0]), limit=5)
    sparse = [p for p in captured["prefetch"] if p.using == "bm25"][0]
    assert sparse.score_threshold and sparse.score_threshold > 0
