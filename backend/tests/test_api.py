import json

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

from src import main
from src.cache import AnswerCache
from src.config import get_settings
from src.job_queue import JobQueueError
from src.vector_db import Moment

VIDEO = "55555555-5555-5555-5555-555555555555"


class FakeQueue:
    def __init__(self):
        self.jobs = {}
        self.cancelled = []

    def cancel(self, video_id):
        self.cancelled.append(video_id)
        return video_id in self.jobs

    def enqueue_video_processing(self, video_id, path):
        self.jobs[video_id] = {
            "job_id": f"video_{video_id}",
            "status": "pending",
            "progress": 0.0,
            "stage": "queued",
            "path": path,
        }
        return f"video_{video_id}"

    def get_job_status(self, video_id):
        return self.jobs.get(video_id)

    def health_check(self):
        return True


@pytest.fixture
def client(settings, db, ai, vec):
    queue = FakeQueue()
    cache = AnswerCache(fakeredis.FakeRedis())
    db.upsert(
        [
            Moment(
                video_id=VIDEO,
                kind="speech",
                start=8.0,
                end=11.0,
                peak=8.0,
                text="the launch date is in March",
                text_vector=vec("the launch date is in March"),
                image_vector=None,
                thumbnail=None,
                camera=None,
            )
        ]
    )
    main.app.dependency_overrides = {
        get_settings: lambda: settings,
        main.vector_db_dep: lambda: db,
        main.ai_dep: lambda: ai,
        main.job_queue_dep: lambda: queue,
        main.answer_cache_dep: lambda: cache,
    }
    with TestClient(main.app) as test_client:
        test_client.queue = queue
        test_client.cache = cache
        yield test_client
    main.app.dependency_overrides = {}


def test_upload_rejects_unsupported_format(client):
    response = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_upload_saves_file_and_queues_job(client, settings):
    response = client.post("/upload", files={"file": ("clip.mp4", b"\x00" * 2048, "video/mp4")})
    assert response.status_code == 200
    video_id = response.json()["video_id"]
    assert video_id in client.queue.jobs
    assert list(settings.upload_dir.glob(f"{video_id}_clip.mp4"))


def test_upload_enforces_size_limit(client, settings):
    settings.max_video_size_mb = 1
    response = client.post("/upload", files={"file": ("big.mp4", b"\x00" * (2 * 1024 * 1024), "video/mp4")})
    assert response.status_code == 413
    assert not list(settings.upload_dir.glob("*big.mp4"))


def test_status_rejects_malformed_id(client):
    assert client.get("/status/../../etc").status_code == 404
    assert client.get("/status/not-a-uuid").status_code == 404


def test_search_returns_hybrid_results(client):
    response = client.post("/search", json={"video_id": VIDEO, "query": "launch March", "mode": "hybrid"})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert body["results"][0]["timestamp"] == 8.0
    assert body["results"][0]["text"] == "the launch date is in March"


def test_search_validates_input(client):
    assert client.post("/search", json={"video_id": VIDEO, "query": ""}).status_code == 422
    assert client.post("/search", json={"video_id": VIDEO, "query": "x", "mode": "magic"}).status_code == 422


def test_health_reports_missing_keys(client, settings):
    settings.jina_api_key = ""
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["missing_api_keys"] == ["JINA_API_KEY"]


def test_health_reports_max_upload_mb(client, settings):
    assert client.get("/health").json()["max_upload_mb"] == settings.max_video_size_mb


def test_search_blank_query_is_422(client):
    assert client.post("/search", json={"video_id": VIDEO, "query": "   "}).status_code == 422


def test_search_unknown_video_is_404(client):
    r = client.post("/search", json={"video_id": "11111111-1111-1111-1111-111111111111", "query": "launch"})
    assert r.status_code == 404
    assert r.json()["detail"] == "Video not found or not indexed yet"


def test_upload_when_redis_down_is_503(client):
    def boom():
        raise JobQueueError("down")

    main.app.dependency_overrides[main.job_queue_dep] = boom
    r = client.post("/upload", files={"file": ("clip.mp4", b"\x00" * 10, "video/mp4")})
    assert r.status_code == 503 and r.json()["detail"] == "Job queue unavailable"


def test_status_when_redis_errors_midway_is_503(client):
    def boom(video_id):
        raise redis.ConnectionError()

    client.queue.get_job_status = boom
    r = client.get(f"/status/{VIDEO}")
    assert r.status_code == 503 and r.json()["detail"] == "Job queue unavailable"


def test_delete_cancels_job(client):
    client.queue.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    body = client.delete(f"/video/{VIDEO}").json()
    assert client.queue.cancelled == [VIDEO]
    assert body["job_cancelled"] is True


SEARCH = {"video_id": VIDEO, "query": "launch March"}


def test_search_response_shape(client):
    client.queue.jobs[VIDEO] = {"stats": {"indexed_until": 20.0, "duration": 60.0}}
    body = client.post("/search", json=SEARCH).json()
    assert set(body) == {"query", "video_id", "mode", "found", "indexed_until", "duration", "results", "total_results"}
    assert body["mode"] == "verify" and body["indexed_until"] == 20.0 and body["duration"] == 60.0
    assert body["total_results"] == 1
    result = body["results"][0]
    assert set(result) == {
        "kind",
        "start",
        "end",
        "timestamp",
        "score",
        "verification",
        "explanation",
        "thumbnail_url",
        "text",
        "supports_found",
    }
    assert result["kind"] == "speech" and result["text"] == "the launch date is in March"
    assert isinstance(result["supports_found"], bool)


def test_indexed_until_null_unless_truncated(client):
    client.queue.jobs[VIDEO] = {"stats": {"indexed_until": 60.0, "duration": 60.0}}
    body = client.post("/search", json=SEARCH).json()
    assert body["indexed_until"] is None and body["duration"] == 60.0
    client.queue.jobs.clear()
    body = client.post("/search", json={**SEARCH, "query": "other"}).json()
    assert body["indexed_until"] is None and body["duration"] is None


def test_repeat_query_served_from_cache(client, ai):
    client.queue.jobs[VIDEO] = {"status": "completed"}
    client.post("/search", json=SEARCH)
    first = ai.calls["embed_texts"]
    assert first > 0
    r = client.post("/search", json={**SEARCH, "query": "  LAUNCH   march "})
    assert r.status_code == 200 and r.json()["total_results"] == 1
    assert ai.calls["embed_texts"] == first


def test_degraded_not_cached(client, ai):
    client.queue.jobs[VIDEO] = {"status": "completed"}
    ai.fail_rerank = True
    client.post("/search", json=SEARCH)
    first = ai.calls["embed_texts"]
    client.post("/search", json=SEARCH)
    assert ai.calls["embed_texts"] > first


def test_delete_drops_cache(client):
    client.queue.jobs[VIDEO] = {"status": "completed"}
    client.post("/search", json=SEARCH)
    assert client.cache.get(VIDEO, "verify", 5, "launch march") is not None
    client.delete(f"/video/{VIDEO}")
    assert client.cache.get(VIDEO, "verify", 5, "launch march") is None


def test_cache_unavailable_still_searches(client):
    class Broken:
        def get(self, *a, **k):
            raise redis.ConnectionError()

        set = scan_iter = get

    main.app.dependency_overrides[main.answer_cache_dep] = lambda: AnswerCache(Broken())
    assert client.post("/search", json=SEARCH).status_code == 200


def test_quota_error_is_429_with_copy(client, ai):
    from src.ai_service import JINA_QUOTA_MESSAGE, QuotaExceededError

    def boom(*a, **k):
        raise QuotaExceededError(JINA_QUOTA_MESSAGE)

    ai.embed_texts = boom
    r = client.post("/search", json=SEARCH)
    assert r.status_code == 429 and r.json()["detail"] == JINA_QUOTA_MESSAGE


def test_status_exposes_camera_events_indexed_until(client):
    stats = {"camera": "static", "events_found": 3, "indexed_until": 30.0, "duration": 60.0, "api_calls": {"x": 1}}
    client.queue.jobs[VIDEO] = {"job_id": "j", "status": "completed", "stats": stats}
    body = client.get(f"/status/{VIDEO}").json()
    assert body["stats"] == stats


def test_not_cached_while_indexing(client, ai):
    client.queue.jobs[VIDEO] = {"status": "processing"}
    client.post("/search", json=SEARCH)
    first = ai.calls["embed_texts"]
    client.post("/search", json=SEARCH)
    assert ai.calls["embed_texts"] > first
    assert client.cache.get(VIDEO, "verify", 5, "launch march") is None
    client.queue.jobs[VIDEO] = {"status": "completed"}
    client.post("/search", json=SEARCH)
    mid = ai.calls["embed_texts"]
    client.post("/search", json=SEARCH)
    assert ai.calls["embed_texts"] == mid


def test_not_cached_when_queue_errors(client):
    def boom(video_id):
        raise redis.ConnectionError()

    client.queue.get_job_status = boom
    assert client.post("/search", json=SEARCH).status_code == 200
    assert client.cache.get(VIDEO, "verify", 5, "launch march") is None


def test_verify_called_once_for_repeat_event_query(client, ai, db, vec, settings):
    from PIL import Image

    text = "a person opens the door"
    db.upsert(
        [
            Moment(
                video_id=VIDEO,
                kind="event",
                start=10.0,
                end=14.0,
                peak=12.0,
                text=text,
                text_vector=vec(text),
                image_vector=vec(text),
                thumbnail=None,
                camera="static",
            )
        ]
    )
    frames = settings.frames_dir(VIDEO)
    frames.mkdir(parents=True, exist_ok=True)
    for i in range(int(30 * settings.analysis_fps) + 1):
        Image.new("RGB", (32, 18), (i * 3 % 255, 40, 90)).save(frames / f"frame_{i + 1:06d}.jpg")
    ai.rerank_scores = {text: 0.9}
    ai.verify_reply = json.dumps(
        {"verdicts": [{"candidate": 1, "match": True, "timestamp": 12.0, "explanation": "door opens"}]}
    )
    client.queue.jobs[VIDEO] = {"status": "completed"}
    query = {"video_id": VIDEO, "query": "when was the door opened"}
    first = client.post("/search", json=query).json()
    assert ai.calls["verify"] == 1
    second = client.post("/search", json={**query, "query": "  WHEN was   the door opened "}).json()
    assert ai.calls["verify"] == 1
    for body in (first, second):
        top = body["results"][0]
        assert body["found"] is True
        assert (top["kind"], top["verification"], top["explanation"]) == ("event", "confirmed", "door opens")
    assert first["results"] == second["results"]
