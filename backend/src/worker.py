"""
Background indexing job (run by an RQ worker).

Pipeline per video:
1. Probe the file.
2. Sample frames, drop near-duplicates, make thumbnails.
3. Embed kept frames in batches (optionally caption them for keyword search).
4. Transcribe audio in chunks, embed the segments.
5. Store everything in Qdrant.
"""

from collections.abc import Callable
from pathlib import Path

from loguru import logger
from rq import get_current_job

from .ai_service import AIProvider, AIServiceError
from .config import Settings, get_settings
from .vector_db import Moment, VectorDB
from .video_processor import VideoProcessor

ProgressFn = Callable[[float, str], None]


def _noop(_: float, __: str) -> None:
    return None


def index_video(
    video_id: str,
    video_path: str,
    *,
    ai: AIProvider,
    db: VectorDB,
    processor: VideoProcessor,
    settings: Settings | None = None,
    progress: ProgressFn = _noop,
) -> dict:
    """Index one video. Returns counts. Raises on fatal errors."""
    settings = settings or get_settings()
    work_dir = settings.temp_dir / video_id
    try:
        progress(0.05, "probing")
        meta = processor.probe(video_path)

        progress(0.10, "sampling frames")
        frames, sampled = processor.distinct_frames(video_path, work_dir / "frames")

        visual: list[Moment] = []
        batch = settings.embedding_batch_size
        for start in range(0, len(frames), batch):
            chunk = frames[start : start + batch]
            vectors = ai.embed_images([path for _, path in chunk])
            for (timestamp, path), vector in zip(chunk, vectors):
                caption = None
                if settings.enable_frame_captions:
                    try:
                        caption = ai.caption_image(path)
                    except AIServiceError as exc:
                        logger.warning("Caption failed at {}s: {}", timestamp, exc)
                thumb = processor.make_thumbnail(path, settings.thumbnails_dir / f"{video_id}_{timestamp:.2f}.jpg")
                visual.append(
                    Moment(
                        video_id=video_id,
                        type="visual",
                        timestamp=timestamp,
                        embedding=vector,
                        text=caption,
                        thumbnail=thumb,
                    )
                )
            db.upsert(visual[-len(chunk) :])
            progress(0.10 + 0.55 * min(1.0, (start + len(chunk)) / max(1, len(frames))), "indexing frames")

        audio: list[Moment] = []
        if meta["has_audio"]:
            progress(0.70, "transcribing audio")
            for offset, chunk_path in processor.extract_audio_chunks(video_path, work_dir / "audio"):
                segments = ai.transcribe(chunk_path)
                if not segments:
                    continue
                vectors = ai.embed_texts([s["text"] for s in segments])
                audio.extend(
                    Moment(
                        video_id=video_id,
                        type="audio",
                        timestamp=round(offset + s["start"], 2),
                        end=round(offset + s["end"], 2),
                        text=s["text"],
                        embedding=v,
                    )
                    for s, v in zip(segments, vectors)
                )
            db.upsert(audio)

        progress(1.0, "completed")
        stats = {
            "frames_sampled": sampled,
            "frames_indexed": len(visual),
            "segments_indexed": len(audio),
            "duration": meta["duration"],
        }
        logger.info("Indexed video {}: {}", video_id, stats)
        return stats
    finally:
        processor.cleanup(work_dir)


def _cleanup_deleted(video_id: str) -> dict:
    """Remove index entries and thumbnails a job wrote after its video was deleted."""
    from .vector_db import get_vector_db

    logger.info("Video {} was deleted during indexing; cleaning up", video_id)
    get_vector_db().delete_video(video_id)
    for thumb in get_settings().thumbnails_dir.glob(f"{video_id}_*"):
        thumb.unlink(missing_ok=True)
    return {}


def process_video(video_id: str, video_path: str) -> dict:
    """RQ entry point: wires real services and reports progress to Redis."""
    from .ai_service import get_ai_service
    from .job_queue import JobCancelled, get_job_queue
    from .vector_db import get_vector_db

    queue = get_job_queue()
    # Inside an RQ job, missing metadata means the video was deleted while queued.
    if get_current_job() is not None and queue.get_job_status(video_id) is None:
        logger.info("Video {} was deleted before indexing; skipping", video_id)
        return {}

    def report(fraction: float, stage: str) -> None:
        queue.update_job_progress(video_id, fraction, stage=stage)

    try:
        stats = index_video(
            video_id,
            video_path,
            ai=get_ai_service(),
            db=get_vector_db(),
            processor=VideoProcessor(),
            progress=report,
        )
        queue.mark_job_complete(video_id, stats)
        return stats
    except JobCancelled:
        return _cleanup_deleted(video_id)
    except Exception as exc:
        # Deleted mid-run, then failed for another reason before the next progress() call.
        if get_current_job() is not None and queue.get_job_status(video_id) is None:
            return _cleanup_deleted(video_id)
        logger.exception("Indexing failed for {}", video_id)
        queue.mark_job_failed(video_id, str(exc))
        raise


if __name__ == "__main__":  # pragma: no cover
    import sys

    if len(sys.argv) != 3:
        print("usage: python -m src.worker VIDEO_ID VIDEO_PATH")
        sys.exit(2)
    print(process_video(sys.argv[1], str(Path(sys.argv[2]).resolve())))
