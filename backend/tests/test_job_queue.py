from unittest.mock import MagicMock

import fakeredis
import pytest
import redis
from rq.job import Job

from src.job_queue import JobQueue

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
