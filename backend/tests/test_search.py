import pytest

from src.search import search_video
from src.vector_db import Moment

VIDEO = "11111111-1111-1111-1111-111111111111"
OTHER = "22222222-2222-2222-2222-222222222222"


def audio(video_id, t, text, vec):
    return Moment(
        video_id=video_id,
        kind="speech",
        start=t,
        end=t + 3,
        peak=t,
        text=text,
        text_vector=vec(text),
        image_vector=None,
        thumbnail=None,
        camera=None,
    )


def visual(video_id, t, label, vec, caption=None):
    return Moment(
        video_id=video_id,
        kind="event",
        start=t,
        end=t,
        peak=t,
        text=caption,
        text_vector=None,
        image_vector=vec(label),
        thumbnail=f"{video_id}_{t:.2f}.jpg",
        camera=None,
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


def test_dense_finds_semantically_matching_frame(indexed, ai, settings):
    ai.aliases["aerial view of trees"] = "drone shot of a forest"
    hits = search_video("aerial view of trees", VIDEO, 3, indexed, ai, settings, mode="dense").hits
    # Dense mode now fuses the text and image lists, so the frame (rank 1 of the image
    # list only) can tie with a speech segment (rank 1 of the text list).
    frame = [h for h in hits[:2] if h.kind == "event"]
    assert frame and frame[0].timestamp == 5
    assert hits[0].score == 1.0


def test_hybrid_finds_exact_keyword_by_bm25(indexed, ai, settings):
    # The fake dense vectors carry no meaning for this query, so only BM25 can find it.
    hybrid = search_video("zorblax", VIDEO, 3, indexed, ai, settings, mode="hybrid").hits
    assert hybrid[0].timestamp == 70
    assert "Zorblax" in hybrid[0].text


def test_results_are_scoped_to_one_video(indexed, ai, settings):
    hits = search_video("revenue", VIDEO, 10, indexed, ai, settings, mode="hybrid").hits
    assert hits
    assert all(h.timestamp != 12 for h in hits)


def test_near_duplicate_moments_are_collapsed(indexed, ai, settings):
    ai.aliases["forest"] = "drone shot of a forest"
    hits = search_video("forest", VIDEO, 10, indexed, ai, settings, mode="dense").hits
    visual_times = [h.timestamp for h in hits if h.kind == "event"]
    assert visual_times.count(5) + visual_times.count(6) == 1


def test_rerank_promotes_the_passage_the_reranker_prefers(indexed, ai, settings):
    ai.rerank_scores = {"The weather in Bengaluru was pleasant": 0.99}
    hits = search_video("how was the climate", VIDEO, 3, indexed, ai, settings, mode="rerank").hits
    assert hits[0].timestamp == 40


def test_rerank_failure_falls_back_to_hybrid(indexed, ai, settings):
    ai.fail_rerank = True
    hits = search_video("revenue", VIDEO, 3, indexed, ai, settings, mode="rerank").hits
    assert hits[0].timestamp == 10


def test_scores_are_relative_and_bounded(indexed, ai, settings):
    hits = search_video("revenue percent", VIDEO, 5, indexed, ai, settings, mode="hybrid").hits
    assert hits[0].score == 1.0
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_unknown_mode_is_rejected(indexed, ai, settings):
    with pytest.raises(ValueError):
        search_video("x", VIDEO, 3, indexed, ai, settings, mode="magic")


def test_delete_removes_only_that_video(indexed):
    assert indexed.delete_video(VIDEO) == 5
    assert indexed.count(VIDEO) == 0
    assert indexed.count(OTHER) == 1


def test_rerank_keeps_visual_moments_in_place(indexed, ai, settings):
    ai.aliases["forest"] = "drone shot of a forest"
    before = search_video("forest", VIDEO, 5, indexed, ai, settings, mode="hybrid").hits
    ai.rerank_scores = {"Next we cover the Zorblax integration": 0.9}
    after = search_video("forest", VIDEO, 5, indexed, ai, settings, mode="rerank").hits
    visual_rank = lambda hits: [i for i, h in enumerate(hits) if h.kind == "event"]  # noqa: E731
    assert visual_rank(before) == visual_rank(after)
    first_audio = next(h for h in after if h.kind == "speech")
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

    db.candidates(VIDEO, vec("q"), models.SparseVector(indices=[1], values=[1.0]), limit=5, use_sparse=True)
    sparse = [p for p in captured["prefetch"] if p.using == "bm25"][0]
    assert sparse.score_threshold and sparse.score_threshold > 0


def event(video_id, t, text=None, image=None, text_vec=None):
    return Moment(
        video_id=video_id,
        kind="event",
        start=t,
        end=t + 2,
        peak=t + 1,
        text=text,
        text_vector=text_vec,
        image_vector=image,
        thumbnail=None,
        camera="cam1",
    )


def _sparse(text):
    from qdrant_client.http import models

    from src.sparse import encode_query

    i, v = encode_query(text)
    return models.SparseVector(indices=i, values=v)


def test_event_found_by_image_vector_only(db, vec):
    db.upsert([event(VIDEO, 20, image=vec("red car")), event(VIDEO, 50, image=vec("blue boat"))])
    got = db.candidates(VIDEO, vec("red car"), None, limit=5, use_sparse=False)
    assert got[0]["peak"] == 21
    assert got[0]["kind"] == "event" and got[0]["camera"] == "cam1"


def test_event_found_by_bm25_on_description(db, vec):
    db.upsert(
        [
            event(VIDEO, 20, text="a forklift crosses the loading dock", text_vec=vec("same"), image=vec("same")),
            event(VIDEO, 50, text="someone walks a dog", text_vec=vec("same"), image=vec("same")),
        ]
    )
    got = db.candidates(VIDEO, vec("same"), _sparse("forklift"), limit=2, use_sparse=True)
    assert got[0]["start"] == 20


def test_other_video_never_returned(db, vec):
    db.upsert([event(OTHER, 20, text="forklift", text_vec=vec("x"), image=vec("red car"))])
    assert db.candidates(VIDEO, vec("red car"), _sparse("forklift"), limit=5, use_sparse=True) == []


def test_delete_video_removes_all_kinds(db, vec):
    db.upsert([event(VIDEO, 20, image=vec("a")), audio(VIDEO, 10, "hello there", vec), audio(OTHER, 1, "hi", vec)])
    assert db.delete_video(VIDEO) == 2
    assert db.count(VIDEO) == 0
    assert db.count(OTHER) == 1


# --- Event search: rewrite, fuse, rerank, double-check, assemble ---------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from PIL import Image  # noqa: E402

from src.ai_service import AIServiceError, QuotaExceededError  # noqa: E402

DOOR = "a person opens the front door"
CAR = "a car drives past the gate"
DOG = "a dog crosses the yard"
SPEECH = "please close the door behind you"


def write_frames(settings, video_id, until: float) -> Path:
    """Synthetic frames at ANALYSIS_FPS from 0 to `until`, named like ffmpeg's output."""
    frames = settings.frames_dir(video_id)
    frames.mkdir(parents=True, exist_ok=True)
    for i in range(int(until * settings.analysis_fps) + 1):
        Image.new("RGB", (32, 18), (i * 3 % 255, 40, 90)).save(frames / f"frame_{i + 1:06d}.jpg")
    return frames


def window(video_id, start, end, peak, text, vec):
    return Moment(
        video_id=video_id,
        kind="event",
        start=start,
        end=end,
        peak=peak,
        text=text,
        text_vector=vec(text),
        image_vector=vec(text),
        thumbnail=None,
        camera=None,
    )


@pytest.fixture
def scene(db, ai, vec, settings):
    """Three described events with frames on disk, one speech segment; rerank order DOOR, CAR, DOG."""
    db.upsert(
        [
            window(VIDEO, 10, 14, 12, DOOR, vec),
            window(VIDEO, 30, 34, 32, CAR, vec),
            window(VIDEO, 50, 54, 52, DOG, vec),
            audio(VIDEO, 70, SPEECH, vec),
        ]
    )
    write_frames(settings, VIDEO, 60)
    ai.rerank_scores = {DOOR: 0.9, CAR: 0.5, DOG: 0.1, SPEECH: 0.0}
    return db


def capture_verify(ai):
    """Record the sheets of every verify call and whether they existed at call time."""
    seen: list[list[str]] = []
    real = ai.verify

    def spy(question, sheets):
        seen.append(list(sheets))
        assert all(Path(s).is_file() for s in sheets)
        return real(question, sheets)

    ai.verify = spy
    return seen


def verdicts(*items):
    return json.dumps(
        {"verdicts": [{"candidate": c, "match": m, "timestamp": t, "explanation": f"c{c}"} for c, m, t in items]}
    )


def test_rewrite_recovers_abstract_query(db, ai, vec, settings):
    db.upsert(
        [
            window(VIDEO, 10, 14, 12, "person forces door", vec),
            window(VIDEO, 30, 34, 32, "a bird lands on the fence", vec),
            window(VIDEO, 50, 54, 52, "rain falls on the street", vec),
        ]
    )
    ai.rewrites = {"intruder": ["person forces door", "someone breaks in through a door"]}
    ai.aliases["someone breaks in through a door"] = "person forces door"
    outcome = search_video("intruder", VIDEO, 3, db, ai, settings, mode="rerank")
    assert ai.calls["rewrite_query"] == 1
    assert outcome.hits[0].text == "person forces door"
    assert outcome.hits[0].kind == "event"


def test_all_queries_embedded_in_one_call(scene, ai, settings):
    ai.rewrites = {"door": ["a door opens", "someone at the door"]}
    before = ai.calls["embed_texts"]
    search_video("door", VIDEO, 3, scene, ai, settings, mode="rerank")
    assert ai.calls["embed_texts"] - before == 1


def test_verify_confirms_and_sets_timestamp(scene, ai, settings):
    seen = capture_verify(ai)
    ai.verify_reply = verdicts((1, True, 12.5), (2, False, None), (3, False, None))
    outcome = search_video("when was the door opened", VIDEO, 5, scene, ai, settings)
    top = outcome.hits[0]
    assert (top.kind, top.text, top.verification) == ("event", DOOR, "confirmed")
    assert top.timestamp == 12.5
    assert top.explanation == "c1"
    assert outcome.found is True and outcome.degraded is False
    assert top.score == 1.0
    assert len(seen) == 1 and len(seen[0]) == 3
    assert not any(Path(s).exists() for s in seen[0])  # temp sheets cleaned up


def test_confirmed_events_come_first(scene, ai, settings):
    ai.verify_reply = verdicts((1, False, None), (2, False, None), (3, True, None))
    outcome = search_video("dog", VIDEO, 5, scene, ai, settings)
    assert outcome.hits[0].text == DOG and outcome.hits[0].verification == "confirmed"
    assert outcome.hits[0].timestamp == 52  # null timestamp -> window peak
    assert [h.text for h in outcome.hits[1:3]] == [DOOR, CAR]
    assert [h.verification for h in outcome.hits[1:3]] == ["possible", "possible"]


def test_verify_rejects_all_not_found(scene, ai, settings):
    ai.verify_reply = verdicts((1, False, None), (2, False, None), (3, False, None))
    outcome = search_video("when was the door opened", VIDEO, 5, scene, ai, settings)
    events = [h for h in outcome.hits if h.kind == "event"]
    assert len(events) == 3 and all(h.verification == "possible" for h in events)
    assert outcome.found is False
    assert outcome.degraded is False


def test_verify_timestamp_outside_window_clamped(scene, ai, settings):
    ai.verify_reply = verdicts((1, True, 99.0), (2, True, -4))
    hits = search_video("door", VIDEO, 5, scene, ai, settings).hits
    by_text = {h.text: h for h in hits}
    assert by_text[DOOR].timestamp == 14  # window [10, 14]
    assert by_text[CAR].timestamp == 30  # window [30, 34]


def test_verify_timestamp_snaps_to_sheet_frame(scene, ai, settings):
    ai.verify_reply = verdicts((1, True, 12.4))
    hits = search_video("door", VIDEO, 5, scene, ai, settings).hits
    # Sheet for [9, 15] s keeps 9, 10, 10.5, 11.5, 12.5, 13.5, 14, 15 (no 12.0), so 12.4 -> 12.5
    assert hits[0].timestamp == 12.5


def test_verify_malformed_twice_degrades(scene, ai, settings):
    ai.verify_reply = "I think candidate one, maybe"
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert ai.calls["verify"] == 2
    assert outcome.degraded is True
    assert all(h.verification == "unverified" for h in outcome.hits)
    assert outcome.found is True  # rerank rule: DOOR scored 0.9 >= UNVERIFIED_MIN_SCORE
    assert outcome.hits[0].text == DOOR


def test_verify_malformed_once_then_valid(scene, ai, settings):
    replies = iter(["garbage", verdicts((1, True, 12.0))])
    ai.verify = lambda q, sheets: next(replies)
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert outcome.hits[0].verification == "confirmed" and outcome.degraded is False


def test_verify_error_degrades_without_retry(scene, ai, settings):
    ai.verify_reply = AIServiceError("vision model unavailable")
    ai.rerank_scores = {DOOR: 0.1, CAR: 0.1, DOG: 0.1, SPEECH: 0.1}
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert ai.calls["verify"] == 1
    assert outcome.degraded is True
    assert outcome.found is False  # rerank rule, nothing above the thresholds


def test_verify_quota_degrades(scene, ai, settings):
    ai.verify_reply = QuotaExceededError("Groq daily limit reached, try again tomorrow or use another key")
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert outcome.degraded is True and outcome.found is True


def test_verify_disabled_uses_rerank_threshold(scene, ai, settings):
    settings.enable_verification = False
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert ai.calls["verify"] == 0
    assert outcome.found is True and outcome.degraded is False
    assert all(h.verification == "unverified" for h in outcome.hits)

    ai.rerank_scores = {DOOR: 0.29, CAR: 0.2, DOG: 0.1, SPEECH: 0.29}
    assert search_video("door", VIDEO, 5, scene, ai, settings).found is False


def test_rerank_mode_found_rule(scene, ai, settings):
    outcome = search_video("door", VIDEO, 5, scene, ai, settings, mode="rerank")
    assert ai.calls["verify"] == 0 and ai.calls["rewrite_query"] == 1
    assert outcome.found is True
    ai.rerank_scores = {}
    assert search_video("door", VIDEO, 5, scene, ai, settings, mode="rerank").found is False


def test_image_only_event_never_found_by_rerank_rule(db, ai, vec, settings):
    db.upsert([visual(VIDEO, 5, "a red car", vec)])
    ai.aliases["red car"] = "a red car"
    outcome = search_video("red car", VIDEO, 3, db, ai, settings, mode="rerank")
    assert outcome.hits and outcome.found is False


def test_speech_not_sent_to_verify_and_passes_threshold(scene, ai, settings):
    seen = capture_verify(ai)
    ai.rerank_scores[SPEECH] = 0.8
    ai.verify_reply = verdicts((1, False, None), (2, False, None), (3, False, None))
    outcome = search_video("close the door", VIDEO, 5, scene, ai, settings)
    assert len(seen) == 1 and len(seen[0]) == 3  # the three events, not the speech
    assert outcome.found is True
    speech = outcome.hits[0]
    assert (speech.kind, speech.verification) == ("speech", "unverified")
    assert [h.verification for h in outcome.hits[1:]] == ["possible"] * 3


def test_verify_top_n_counts_events_only(scene, ai, settings):
    seen = capture_verify(ai)
    settings.verify_top_n = 2
    ai.rerank_scores[SPEECH] = 0.95  # first in rerank order; must not take an event's slot
    ai.verify_reply = verdicts((1, False, None), (2, False, None))
    hits = search_video("door", VIDEO, 5, scene, ai, settings).hits
    assert len(seen[0]) == 2
    assert {h.text: h.verification for h in hits}[DOG] == "unverified"


def test_candidate_without_frames_is_not_verified(scene, ai, settings):
    seen = capture_verify(ai)
    for frame in settings.frames_dir(VIDEO).glob("frame_*.jpg"):
        t = (int(frame.stem.split("_")[-1]) - 1) / settings.analysis_fps
        if 28 <= t <= 36:
            frame.unlink()
    ai.verify_reply = verdicts((1, False, None), (2, True, 52))
    hits = search_video("door", VIDEO, 5, scene, ai, settings).hits
    assert len(seen[0]) == 2
    status = {h.text: h.verification for h in hits}
    assert status == {DOG: "confirmed", DOOR: "possible", CAR: "unverified", SPEECH: "unverified"}


def test_rewrite_failure_degrades(scene, ai, settings):
    def boom(query):
        raise AIServiceError("rewrite failed")

    ai.rewrite_query = boom
    ai.verify_reply = verdicts((1, True, 12.0))
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    assert outcome.degraded is True and outcome.found is True
    assert outcome.hits[0].text == DOOR


def test_rewrite_disabled_by_setting(scene, ai, settings):
    settings.enable_query_rewrite = False
    search_video("door", VIDEO, 5, scene, ai, settings, mode="rerank")
    assert ai.calls["rewrite_query"] == 0


def test_rerank_failure_degrades(scene, ai, settings):
    ai.fail_rerank = True
    outcome = search_video("door", VIDEO, 5, scene, ai, settings, mode="rerank")
    assert outcome.degraded is True and outcome.found is False


def test_embedding_quota_propagates(scene, ai, settings):
    def boom(texts, *, is_query=False):
        raise QuotaExceededError("Jina free token balance used up, create a new free key at https://jina.ai")

    ai.embed_texts = boom
    with pytest.raises(QuotaExceededError):
        search_video("door", VIDEO, 5, scene, ai, settings)


def test_dense_mode_found_iff_hits(scene, db, ai, settings):
    outcome = search_video("anything", VIDEO, 2, scene, ai, settings, mode="dense")
    assert len(outcome.hits) == 2 and outcome.found is True
    assert ai.calls["rewrite_query"] == 0 and ai.calls["verify"] == 0
    assert all(h.verification == "unverified" for h in outcome.hits)
    empty = search_video("anything", OTHER, 2, db, ai, settings, mode="dense")
    assert empty.hits == [] and empty.found is False


def test_hybrid_mode_found_iff_hits(scene, ai, settings):
    outcome = search_video("door", VIDEO, 3, scene, ai, settings, mode="hybrid")
    assert outcome.hits and outcome.found is True
    assert ai.calls["rewrite_query"] == 0


def test_indexed_until_passed_through(scene, ai, settings):
    ai.verify_reply = verdicts((1, False, None))
    outcome = search_video("door", VIDEO, 5, scene, ai, settings, indexed_until=750.0)
    assert outcome.indexed_until == 750.0
    assert search_video("door", VIDEO, 5, scene, ai, settings).indexed_until is None


def test_scores_rank_relative_over_final_order(scene, ai, settings):
    ai.verify_reply = verdicts((3, True, 52))
    hits = search_video("dog", VIDEO, 5, scene, ai, settings).hits
    assert hits[0].text == DOG and hits[0].score == 1.0
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len({h.score for h in hits}) == len(hits)


def test_static_no_motion_clip_not_found(db, ai, vec, settings):
    """An empty room: only context windows (start == end == peak). Verify rejects them."""
    db.upsert(
        [
            window(VIDEO, 0, 0, 0, "an empty room with a closed door", vec),
            window(VIDEO, 60, 60, 60, "an empty room, nothing moves", vec),
        ]
    )
    write_frames(settings, VIDEO, 61)
    seen = capture_verify(ai)
    ai.rerank_scores = {"an empty room with a closed door": 0.6}
    ai.verify_reply = verdicts((1, False, None), (2, False, None))
    outcome = search_video("when was the door opened", VIDEO, 5, db, ai, settings)
    assert len(seen[0]) == 2
    assert outcome.found is False
    assert [h.verification for h in outcome.hits] == ["possible", "possible"]


# --- supports_found, pool cap, spend logging ----------------------------------------------


def test_confirmed_and_unverified_mix_marks_only_confirmed(scene, ai, settings):
    settings.verify_top_n = 1
    ai.verify_reply = verdicts((1, True, 12.0))
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    by_text = {h.text: h for h in outcome.hits}
    assert by_text[DOOR].verification == "confirmed" and by_text[DOOR].supports_found is True
    assert by_text[CAR].verification == "unverified" and by_text[CAR].supports_found is False  # scored 0.5, unchecked
    assert by_text[SPEECH].supports_found is False  # scored 0.0, below SPEECH_MIN_SCORE


def test_speech_passing_threshold_supports_found_when_verified(scene, ai, settings):
    ai.rerank_scores = {DOOR: 0.9, CAR: 0.5, DOG: 0.1, SPEECH: 0.8}
    ai.verify_reply = verdicts((1, False, None), (2, False, None), (3, False, None))
    outcome = search_video("door", VIDEO, 5, scene, ai, settings)
    by_text = {h.text: h for h in outcome.hits}
    assert by_text[SPEECH].supports_found is True and outcome.found is True
    assert not any(h.supports_found for h in outcome.hits if h.kind == "event")  # all "possible"


def test_unverified_path_supports_found_by_threshold(scene, ai, settings):
    settings.enable_verification = False
    by_text = {h.text: h for h in search_video("door", VIDEO, 5, scene, ai, settings).hits}
    assert by_text[DOOR].supports_found is True
    assert by_text[CAR].supports_found is True  # 0.5 >= UNVERIFIED_MIN_SCORE
    assert by_text[DOG].supports_found is False  # 0.1


def test_dense_and_hybrid_hits_all_support_found(indexed, ai, settings):
    hits = search_video("revenue", VIDEO, 3, indexed, ai, settings, mode="hybrid").hits
    assert hits and all(h.supports_found for h in hits)


class _PoolDB:
    """Returns a disjoint 30-candidate list per query."""

    def __init__(self):
        self.calls = 0

    def candidates(self, video_id, vector, sparse, limit, use_sparse=True):
        self.calls += 1
        n = self.calls
        return [
            {
                "id": f"q{n}-{i}",
                "kind": "event",
                "start": n * 1000.0 + i * 10,
                "end": n * 1000.0 + i * 10 + 2,
                "peak": n * 1000.0 + i * 10 + 1,
                "text": f"event {n}-{i}",
                "thumbnail": None,
            }
            for i in range(limit)
        ]


def test_rerank_pool_is_capped_after_fusion(ai, settings):
    from src.search import CANDIDATE_POOL

    ai.rewrites = {"q": ["r1", "r2", "r3"]}
    docs = []
    real = ai.rerank
    ai.rerank = lambda query, documents: (docs.append(len(documents)), real(query, documents))[1]
    outcome = search_video("q", VIDEO, 5, _PoolDB(), ai, settings, mode="rerank")
    assert outcome.hits
    assert docs and docs[0] <= CANDIDATE_POOL


def test_search_logs_usage_delta_without_query_text(scene, ai, settings):
    from loguru import logger

    ai.verify_reply = verdicts((1, True, 12.0))
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="INFO")
    try:
        search_video("hidden door words", VIDEO, 5, scene, ai, settings)
    finally:
        logger.remove(sink)
    line = next(m for m in messages if "Search spend" in m)
    assert "'verify': 1" in line and "query_chars=17" in line
    assert "hidden" not in line


def test_supports_found_defaults_to_false():
    from dataclasses import fields

    from src.models import SearchResult
    from src.search import Hit

    assert next(f for f in fields(Hit) if f.name == "supports_found").default is False
    assert SearchResult.model_fields["supports_found"].default is False
