"""Background jobs on Redis + RQ, with progress stored per video."""

import json
from datetime import UTC, datetime
from typing import Any

import redis
from loguru import logger
from rq import Queue, get_current_job
from rq.exceptions import NoSuchJobError
from rq.job import Job

from .config import Settings, get_settings

METADATA_TTL_SECONDS = 7 * 24 * 3600


class JobQueueError(Exception):
    """Raised when Redis is unavailable."""


class JobCancelled(Exception):
    """Raised inside a running job when its video was deleted (metadata is gone)."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class JobQueue:
    def __init__(self, settings: Settings | None = None, conn: redis.Redis | None = None):
        self.settings = settings or get_settings()
        try:
            self.redis = conn or redis.Redis.from_url(self.settings.redis_url)
            self.redis.ping()
        except redis.RedisError as exc:
            raise JobQueueError(f"Redis unavailable at {self.settings.redis_url}: {exc}") from exc
        self.queue = Queue("videos", connection=self.redis)

    @staticmethod
    def _key(video_id: str) -> str:
        return f"job_metadata:{video_id}"

    def _get(self, video_id: str) -> dict[str, Any] | None:
        raw = self.redis.get(self._key(video_id))
        return json.loads(raw) if raw else None

    def _set(self, video_id: str, data: dict[str, Any]) -> None:
        data["updated_at"] = _now()
        self.redis.set(self._key(video_id), json.dumps(data), ex=METADATA_TTL_SECONDS)

    def enqueue_video_processing(self, video_id: str, video_path: str) -> str:
        job_id = f"video_{video_id}"
        # Metadata first: a worker that picks the job up immediately must find it.
        self._set(
            video_id,
            {
                "job_id": job_id,
                "video_id": video_id,
                "status": "pending",
                "stage": "queued",
                "progress": 0.0,
                "created_at": _now(),
                "error": None,
                "stats": None,
            },
        )
        try:
            job = self.queue.enqueue(
                "src.worker.process_video",
                video_id,
                video_path,
                job_id=job_id,
                job_timeout="2h",
                result_ttl=86400,
            )
        except Exception:
            self.redis.delete(self._key(video_id))
            raise
        logger.info("Queued video {}", video_id)
        return job.id

    def _existing_or_new(self, video_id: str) -> dict[str, Any] | None:
        """Current metadata; None if inside an RQ job and it was deleted (video removed)."""
        data = self._get(video_id)
        if data is None and get_current_job() is not None:
            return None
        return data or {"video_id": video_id, "created_at": _now()}

    def _write(self, video_id: str, data: dict[str, Any]) -> bool:
        """Persist worker-side metadata. Inside an RQ job use SET XX so a concurrent DELETE
        cannot be undone; returns False if the key vanished (video deleted)."""
        if get_current_job() is None:
            self._set(video_id, data)
            return True
        data["updated_at"] = _now()
        return bool(self.redis.set(self._key(video_id), json.dumps(data), ex=METADATA_TTL_SECONDS, xx=True))

    def update_job_progress(self, video_id: str, progress: float, stage: str = "") -> None:
        data = self._existing_or_new(video_id)
        if data is None:
            raise JobCancelled(video_id)
        data.update({"status": "processing", "progress": round(progress, 3), "stage": stage})
        if not self._write(video_id, data):
            raise JobCancelled(video_id)

    def mark_job_complete(self, video_id: str, stats: dict[str, Any] | None = None) -> None:
        data = self._existing_or_new(video_id)
        if data is None:
            return
        data.update({"status": "completed", "progress": 1.0, "stage": "completed", "stats": stats})
        self._write(video_id, data)

    def mark_job_failed(self, video_id: str, error: str) -> None:
        data = self._existing_or_new(video_id)
        if data is None:
            return
        data.update({"status": "failed", "stage": "failed", "error": error[:500]})
        self._write(video_id, data)

    def get_job_status(self, video_id: str) -> dict[str, Any] | None:
        data = self._get(video_id)
        if not data or data.get("status") in {"completed", "failed"}:
            return data
        # A worker that crashed hard never writes "failed"; trust RQ's view in that case.
        try:
            job = Job.fetch(data["job_id"], connection=self.redis)
            if job.is_failed and data.get("status") != "failed":
                data.update({"status": "failed", "error": "Worker crashed; see worker logs"})
        except Exception:
            pass
        return data

    def cancel(self, video_id: str) -> bool:
        """Cancel and delete the RQ job and its metadata. Safe to repeat. True if a job existed."""
        found = False
        try:
            job = Job.fetch(f"video_{video_id}", connection=self.redis)
            found = True
            try:
                job.cancel()
            except Exception as exc:  # already finished or running: deleting is what matters
                logger.debug("Cancel of {} skipped: {}", video_id, exc)
            job.delete()
        except NoSuchJobError:
            pass
        self.redis.delete(self._key(video_id))
        return found

    def health_check(self) -> bool:
        try:
            return bool(self.redis.ping())
        except redis.RedisError:
            return False


_queue: JobQueue | None = None


def get_job_queue() -> JobQueue:
    global _queue
    if _queue is None:
        _queue = JobQueue()
    return _queue
