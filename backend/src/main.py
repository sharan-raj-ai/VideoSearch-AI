"""
VideoSearch AI: HTTP API.

Upload a video, index it in the background, then search it in natural language.
"""

import mimetypes
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import redis
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from .cache import AnswerCache
from .config import SUPPORTED_VIDEO_FORMATS, Settings, get_settings
from .job_queue import JobQueueError
from .models import (
    HealthResponse,
    JobStatus,
    JobStatusResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    UploadResponse,
)
from .utils import get_safe_filename

CHUNK_BYTES = 1024 * 1024


# ---------- dependency providers (overridden in tests) ----------


def vector_db_dep():
    from .vector_db import get_vector_db

    return get_vector_db()


def ai_dep():
    from .ai_service import get_ai_service

    return get_ai_service()


def job_queue_dep():
    from .job_queue import get_job_queue

    return get_job_queue()


def answer_cache_dep():
    from .job_queue import get_job_queue

    return AnswerCache(get_job_queue().redis)


def _valid_video_id(video_id: str) -> str:
    try:
        return str(uuid.UUID(video_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Video not found") from None


def _find_upload(settings: Settings, video_id: str) -> Path:
    for path in settings.upload_dir.glob(f"{video_id}_*"):
        if path.is_file():
            return path
    raise HTTPException(status_code=404, detail="Video not found")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    missing = settings.missing_keys()
    if missing:
        logger.warning("Missing API keys: {}. Indexing and search will fail until set.", ", ".join(missing))
    logger.info("VideoSearch AI API started")
    yield


settings = get_settings()
app = FastAPI(
    title="VideoSearch AI",
    description="Hybrid multimodal search inside videos (free-tier Jina + Groq, Qdrant).",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(JobQueueError)
@app.exception_handler(redis.RedisError)
def _queue_unavailable(_, exc: Exception):
    logger.warning("Job queue unavailable: {}", exc)
    return JSONResponse(status_code=503, content={"detail": "Job queue unavailable"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.mount("/thumbnails", StaticFiles(directory=str(settings.thumbnails_dir)), name="thumbnails")


@app.get("/", tags=["Root"])
def root():
    return {"name": "VideoSearch AI", "version": app.version, "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(settings: Settings = Depends(get_settings)):
    # Resolve services here (not via Depends) so an unreachable service reports False instead of a 500.
    def resolve(dep):
        return app.dependency_overrides.get(dep, dep)()

    qdrant_ok = redis_ok = False
    try:
        qdrant_ok = resolve(vector_db_dep).health_check()
    except Exception as exc:
        logger.warning("Qdrant health check failed: {}", exc)
    try:
        redis_ok = resolve(job_queue_dep).health_check()
    except Exception as exc:
        logger.warning("Redis health check failed: {}", exc)
    missing = settings.missing_keys()
    status = "healthy" if qdrant_ok and redis_ok and not missing else "degraded"
    return HealthResponse(
        status=status,
        qdrant=qdrant_ok,
        redis=redis_ok,
        missing_api_keys=missing,
        max_upload_mb=settings.max_video_size_mb,
    )


@app.post("/upload", response_model=UploadResponse, tags=["Videos"])
async def upload_video(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    queue=Depends(job_queue_dep),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_FORMATS:
        raise HTTPException(400, f"Unsupported format. Supported: {sorted(SUPPORTED_VIDEO_FORMATS)}")

    video_id = str(uuid.uuid4())
    dest = settings.upload_dir / f"{video_id}_{get_safe_filename(file.filename or 'video' + suffix)}"
    limit = settings.max_video_size_mb * 1024 * 1024
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(CHUNK_BYTES):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(413, f"File too large. Maximum is {settings.max_video_size_mb} MB")
                out.write(chunk)
        job_id = queue.enqueue_video_processing(video_id, str(dest))
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    size_mb = written / (1024 * 1024)
    logger.info("Uploaded {} ({:.1f} MB)", video_id, size_mb)
    return UploadResponse(job_id=job_id, video_id=video_id, message=f"Uploaded {size_mb:.1f} MB. Indexing started.")


@app.get("/status/{video_id}", response_model=JobStatusResponse, tags=["Videos"])
def job_status(video_id: str, queue=Depends(job_queue_dep)):
    video_id = _valid_video_id(video_id)
    data = queue.get_job_status(video_id)
    if not data:
        raise HTTPException(404, "Job not found")
    now = datetime.now(UTC).isoformat()
    stats = data.get("stats") or {}
    return JobStatusResponse(
        job_id=data.get("job_id", ""),
        video_id=video_id,
        status=JobStatus(data.get("status", "pending")),
        stage=data.get("stage", ""),
        progress=data.get("progress", 0.0),
        frames_processed=int(stats.get("events_found", 0)),
        total_frames=int(stats.get("frames_sampled", 0)),
        stats=stats or None,
        created_at=datetime.fromisoformat(data.get("created_at", now)),
        updated_at=datetime.fromisoformat(data.get("updated_at", now)),
        error=data.get("error"),
    )


def _job_info(queue, video_id: str) -> tuple[str | None, dict]:
    """(status, stats) of the indexing job; (None, {}) when missing or Redis is unavailable."""
    try:
        data = queue.get_job_status(video_id) or {}
    except (redis.RedisError, JobQueueError) as exc:
        logger.warning("Could not read job stats: {}", exc)
        return None, {}
    return data.get("status"), data.get("stats") or {}


def _number(value) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


@app.post("/search", response_model=SearchResponse, tags=["Search"])
def search(
    request: SearchRequest,
    settings: Settings = Depends(get_settings),
    db=Depends(vector_db_dep),
    ai=Depends(ai_dep),
    queue=Depends(job_queue_dep),
    cache: AnswerCache = Depends(answer_cache_dep),
):
    from .ai_service import AIServiceError, QuotaExceededError
    from .search import search_video

    video_id = _valid_video_id(request.video_id)
    if db.count(video_id) == 0:
        raise HTTPException(404, "Video not found or not indexed yet")
    mode = request.mode or ("verify" if settings.enable_verification else "rerank")
    job_status, stats = _job_info(queue, video_id)
    duration = _number(stats.get("duration"))
    indexed_until = _number(stats.get("indexed_until"))
    truncated = (
        indexed_until if indexed_until is not None and duration is not None and indexed_until < duration else None
    )

    cached = cache.get(video_id, mode, request.top_k, request.query)
    if cached:
        return SearchResponse(**cached)

    try:
        outcome = search_video(
            request.query, video_id, request.top_k, db, ai, settings, mode=mode, indexed_until=truncated
        )
    except QuotaExceededError as exc:
        raise HTTPException(429, str(exc)) from exc
    except AIServiceError as exc:
        raise HTTPException(502, f"AI provider error: {exc}") from exc
    results = [
        SearchResult(
            kind=h.kind,
            start=h.start,
            end=h.end,
            timestamp=h.timestamp,
            score=h.score,
            verification=h.verification,
            explanation=h.explanation,
            thumbnail_url=f"/thumbnails/{h.thumbnail}" if h.thumbnail else None,
            text=h.text,
            supports_found=h.supports_found,
        )
        for h in outcome.hits
    ]
    response = SearchResponse(
        query=request.query,
        video_id=request.video_id,
        mode=mode,
        found=outcome.found,
        indexed_until=outcome.indexed_until,
        duration=duration,
        results=results,
        total_results=len(results),
    )
    # Only a fully indexed video has a final answer; mid-indexing answers are partial.
    if not outcome.degraded and job_status == "completed":
        cache.put(
            video_id, mode, request.top_k, request.query, response.model_dump(mode="json"), settings.answer_cache_ttl
        )
    return response


@app.get("/video/{video_id}", tags=["Videos"])
def get_video(video_id: str, settings: Settings = Depends(get_settings)):
    path = _find_upload(settings, _valid_video_id(video_id))
    media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    return FileResponse(path, media_type=media_type)


@app.delete("/video/{video_id}", tags=["Videos"])
def delete_video(
    video_id: str,
    settings: Settings = Depends(get_settings),
    db=Depends(vector_db_dep),
    queue=Depends(job_queue_dep),
    cache: AnswerCache = Depends(answer_cache_dep),
):
    video_id = _valid_video_id(video_id)
    job_cancelled = queue.cancel(video_id)  # first, so a worker can't re-index what we delete
    removed = db.delete_video(video_id)
    cache.drop_video(video_id)
    deleted_file = False
    for path in settings.upload_dir.glob(f"{video_id}_*"):
        path.unlink(missing_ok=True)
        deleted_file = True
    for thumb in settings.thumbnails_dir.glob(f"{video_id}_*"):
        thumb.unlink(missing_ok=True)
    shutil.rmtree(settings.frames_dir(video_id), ignore_errors=True)
    return {
        "video_id": video_id,
        "points_deleted": removed,
        "file_deleted": deleted_file,
        "job_cancelled": job_cancelled,
    }
