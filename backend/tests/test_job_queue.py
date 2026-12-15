from unittest.mock import MagicMock

import fakeredis
import pytest
import redis
from rq.job import Job

from src import job_queue
from src.job_queue import JobCancelled, JobQueue

VIDEO = "66666666-6666-6666-6666-666666666666"


@pytest.fixture
def jq():
    return JobQueue(conn=fakeredis.FakeRedis())


def test_enqueue_creates_pending_metadata(jq):
    assert jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4") == f"video_{VIDEO}"
    status = jq.get_job_status(VIDEO)
    assert status["status"] == "pending"
    assert status["stage"] == "queued"
    assert status["job_id"] == f"video_{VIDEO}"


def test_progress_then_complete(jq):
    jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    jq.update_job_progress(VIDEO, 0.5, "x")
    status = jq.get_job_status(VIDEO)
    assert status["status"] == "processing"
    assert status["progress"] == 0.5
    jq.mark_job_complete(VIDEO, {"frames_indexed": 3})
    status = jq.get_job_status(VIDEO)
    assert status["status"] == "completed"
    assert status["progress"] == 1.0
    assert status["stats"] == {"frames_indexed": 3}


def test_failed_message_truncated_to_500(jq):
    jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    jq.mark_job_failed(VIDEO, "e" * 900)
    status = jq.get_job_status(VIDEO)
    assert status["status"] == "failed"
    assert len(status["error"]) == 500


def test_health_check_false_when_ping_raises(jq):
    jq.redis = MagicMock()
    jq.redis.ping.side_effect = redis.ConnectionError("down")
    assert jq.health_check() is False


def test_cancel_removes_job_and_metadata(jq):
    jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    assert Job.exists(f"video_{VIDEO}", connection=jq.redis)
    assert jq.cancel(VIDEO) is True
    assert jq.get_job_status(VIDEO) is None
    assert not Job.exists(f"video_{VIDEO}", connection=jq.redis)
    assert jq.cancel(VIDEO) is False  # idempotent


def test_metadata_written_before_job_is_enqueued(jq, monkeypatch):
    seen = {}
    real = jq.queue.enqueue

    def spy(*args, **kwargs):
        seen["status"] = jq.get_job_status(VIDEO)
        return real(*args, **kwargs)

    monkeypatch.setattr(jq.queue, "enqueue", spy)
    jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    assert seen["status"]["status"] == "pending"
    assert seen["status"]["job_id"] == f"video_{VIDEO}"


def test_enqueue_failure_removes_metadata(jq, monkeypatch):
    monkeypatch.setattr(jq.queue, "enqueue", MagicMock(side_effect=redis.ConnectionError("down")))
    with pytest.raises(redis.ConnectionError):
        jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    assert jq.get_job_status(VIDEO) is None


def test_writes_do_not_recreate_metadata_inside_rq_job(jq, monkeypatch):
    monkeypatch.setattr(job_queue, "get_current_job", lambda: MagicMock())
    with pytest.raises(JobCancelled):
        jq.update_job_progress(VIDEO, 0.5, "x")
    jq.mark_job_complete(VIDEO, {})
    jq.mark_job_failed(VIDEO, "boom")
    assert jq.get_job_status(VIDEO) is None


def test_writes_recreate_metadata_outside_rq_job(jq):
    jq.update_job_progress(VIDEO, 0.5, "x")
    assert jq.get_job_status(VIDEO)["status"] == "processing"


@pytest.mark.parametrize("writer", ["progress", "complete", "failed"])
def test_delete_between_read_and_write_does_not_resurrect_metadata(jq, monkeypatch, writer):
    monkeypatch.setattr(job_queue, "get_current_job", lambda: MagicMock())
    jq.enqueue_video_processing(VIDEO, "/tmp/x.mp4")
    real_get = jq._get

    def get_then_delete(video_id):
        data = real_get(video_id)
        jq.redis.delete(jq._key(video_id))  # DELETE lands between the worker's read and write
        return data

    monkeypatch.setattr(jq, "_get", get_then_delete)
    if writer == "progress":
        with pytest.raises(JobCancelled):
            jq.update_job_progress(VIDEO, 0.5, "x")
    elif writer == "complete":
        jq.mark_job_complete(VIDEO, {})
    else:
        jq.mark_job_failed(VIDEO, "boom")
    assert jq.redis.get(jq._key(VIDEO)) is None
