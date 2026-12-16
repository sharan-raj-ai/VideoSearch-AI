"""
Background indexing job (run by an RQ worker).

Pipeline per video:
1. Probe the file and sample frames (kept on disk).
2. Find activity windows (static or moving camera).
3. Describe each window with the vision model, embed descriptions and peak frames.
4. Transcribe audio in chunks, embed the segments.
5. Store everything in Qdrant.

Cancellation: the progress callback raises JobCancelled when the video was deleted,
so every db.upsert() below is followed by a progress() call.
"""

import shutil
from collections.abc import Callable
from pathlib import Path

from loguru import logger
from rq import get_current_job

from .activity import Window, find_windows
from .ai_service import AIProvider, AIServiceError, QuotaExceededError
from .config import Settings, get_settings
from .vector_db import Moment, VectorDB
from .video_processor import VideoProcessor, frames_between

ProgressFn = Callable[[float, str], None]


def _noop(_: float, __: str) -> None:
    return None


def _nearest(frames: list[tuple[float, str]], t: float) -> tuple[float, str]:
    return min(frames, key=lambda f: abs(f[0] - t))


def _window_frames(window: Window, window_frames: list[tuple[float, str]], all_frames: list[tuple[float, str]]):
    """Frames nearest to start, peak and end, de-duplicated by path (a context window gives 1)."""
    pool = window_frames or [_nearest(all_frames, window.peak)]
    picked: list[tuple[float, str]] = []
    for t in (window.start, window.peak, window.end):
        frame = _nearest(pool, t)
        if frame[1] not in {p for _, p in picked}:
            picked.append(frame)
    return picked, _nearest(pool, window.peak)


def _usage(ai: AIProvider) -> dict[str, int]:
    usage = getattr(ai, "usage", None)
    return dict(usage()) if callable(usage) else {}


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
    """Index one video. Returns stats. Raises on fatal errors."""
    settings = settings or get_settings()
    work_dir = settings.temp_dir / video_id
    usage_before = _usage(ai)
    try:
        progress(0.05, "probing")
        meta = processor.probe(video_path)

        progress(0.10, "sampling frames")
        frames_dir = settings.frames_dir(video_id)
        frames = processor.extract_frames(video_path, frames_dir)

        progress(0.15, "detecting activity")
        camera, windows, indexed_until = find_windows(frames, meta["duration"], settings)

        total = len(windows)
        events_found = sum(1 for w in windows if not w.context)  # quiet-camera placeholders are not events
        events_described = 0
        batch = settings.embedding_batch_size
        for first in range(0, total, batch):
            chunk = windows[first : first + batch]
            peaks: list[tuple[float, str]] = []
            picks: list[list[tuple[float, str]]] = []
            for window in chunk:
                picked, peak_frame = _window_frames(
                    window, frames_between(frames_dir, window.start, window.end, settings.analysis_fps), frames
                )
                peaks.append(peak_frame)
                picks.append(picked)
            descriptions: list[str | None] = []
            group = settings.describe_batch_size
            for g in range(0, len(chunk), group):
                try:
                    texts = ai.describe_windows(picks[g : g + group])
                except QuotaExceededError:
                    raise
                except AIServiceError as exc:
                    logger.warning("Could not describe a batch of {} windows: {}", len(picks[g : g + group]), exc)
                    texts = [None] * len(picks[g : g + group])
                for offset, text in enumerate(texts):
                    window = chunk[g + offset]
                    if not text:
                        logger.warning("No description for window {:.1f}-{:.1f}s", window.start, window.end)
                    descriptions.append(text or None)
                    done = first + g + offset + 1
                    progress(0.15 + 0.60 * done / total, f"describing events {done}/{total}")

            described = [i for i, d in enumerate(descriptions) if d]
            events_described += sum(1 for i in described if not chunk[i].context)
            text_vectors = ai.embed_texts([descriptions[i] for i in described]) if described else []
            by_index = dict(zip(described, text_vectors))
            image_vectors = ai.embed_images([path for _, path in peaks])
            moments = []
            for i, window in enumerate(chunk):
                thumb = processor.make_thumbnail(
                    peaks[i][1], settings.thumbnails_dir / f"{video_id}_{window.peak:.2f}.jpg"
                )
                moments.append(
                    Moment(
                        video_id=video_id,
                        kind="event",
                        start=window.start,
                        end=window.end,
                        peak=window.peak,
                        text=descriptions[i],
                        text_vector=by_index.get(i),
                        image_vector=image_vectors[i],
                        thumbnail=thumb,
                        camera=camera,
                    )
                )
            db.upsert(moments)
            progress(
                0.15 + 0.60 * min(total, first + len(chunk)) / total, f"describing events {first + len(chunk)}/{total}"
            )

        speech: list[Moment] = []
        if meta["has_audio"]:
            progress(0.80, "transcribing audio")
            for offset, chunk_path in processor.extract_audio_chunks(video_path, work_dir / "audio"):
                segments = ai.transcribe(chunk_path)
                if not segments:
                    continue
                vectors = ai.embed_texts([s["text"] for s in segments])
                speech.extend(
                    Moment(
                        video_id=video_id,
                        kind="speech",
                        start=round(offset + s["start"], 2),
                        end=round(offset + s["end"], 2),
                        peak=round(offset + s["start"], 2),
                        text=s["text"],
                        text_vector=v,
                        image_vector=None,
                        thumbnail=None,
                        camera=camera,
                    )
                    for s, v in zip(segments, vectors)
                )
            db.upsert(speech)

        progress(1.0, "completed")  # also the cancellation check for the speech upsert
        after = _usage(ai)
        stats = {
            "camera": camera,
            "events_found": events_found,
            "events_described": events_described,
            "speech_segments": len(speech),
            "indexed_until": indexed_until,
            "duration": meta["duration"],
            "frames_sampled": len(frames),
            "api_calls": {k: after[k] - usage_before.get(k, 0) for k in after},
        }
        logger.info("Indexed video {}: {}", video_id, stats)
        return stats
    finally:
        processor.cleanup(work_dir)


def _cleanup_deleted(video_id: str) -> dict:
    """Remove index entries, thumbnails and frames a job wrote after its video was deleted."""
    from .vector_db import get_vector_db

    logger.info("Video {} was deleted during indexing; cleaning up", video_id)
    get_vector_db().delete_video(video_id)
    for thumb in get_settings().thumbnails_dir.glob(f"{video_id}_*"):
        thumb.unlink(missing_ok=True)
    shutil.rmtree(get_settings().frames_dir(video_id), ignore_errors=True)
    return {}


def process_video(video_id: str, video_path: str) -> dict:
    """RQ entry point: wires real services and reports progress to Redis."""
    from .ai_service import AIService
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
            ai=AIService(groq_rpm=get_settings().groq_index_rpm),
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
