"""End-to-end indexing with real FFmpeg and a fake AI provider."""

import shutil
import subprocess
from unittest.mock import MagicMock

import pytest
from PIL import Image

from src.search import search_video
from src.video_processor import VideoProcessingError, VideoProcessor, frames_between
from src.worker import index_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _solid(path, color, size=(64, 48)):
    Image.new("RGB", size, color).save(path)
    return str(path)


@pytest.fixture
def sample_video(tmp_path):
    """6 s video: 3 s red, 3 s of a test pattern, with a sine-tone audio track."""
    out = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x120:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            "-y",
            str(out),
        ],
        check=True,
    )
    return str(out)


def test_index_video_end_to_end(sample_video, settings, db, ai):
    ai.transcripts = [
        {"start": 0.5, "end": 2.0, "text": "Welcome to the red room"},
        {"start": 3.5, "end": 5.5, "text": "Here is the colour test pattern"},
    ]
    video_id = "33333333-3333-3333-3333-333333333333"
    stages = []

    stats = index_video(
        video_id,
        sample_video,
        ai=ai,
        db=db,
        processor=VideoProcessor(settings),
        settings=settings,
        progress=lambda f, s: stages.append((f, s)),
    )

    assert stats["frames_sampled"] >= 12
    assert stats["frames_indexed"] == stats["frames_sampled"]  # every sampled frame is kept
    assert settings.frames_dir(video_id).is_dir()  # frames stay on disk for later tasks
    assert stats["segments_indexed"] == 2
    assert db.count(video_id) == stats["frames_indexed"] + 2
    assert stages[-1] == (1.0, "completed")
    assert list(settings.thumbnails_dir.glob(f"{video_id}_*.jpg"))
    assert not (settings.temp_dir / video_id).exists()  # temp files cleaned up

    hits = search_video("pattern", video_id, 3, db, ai, mode="hybrid")
    assert hits[0].type == "audio"
    assert hits[0].timestamp == 3.5


def test_extract_frames_2fps_keeps_aspect(tmp_path, settings):
    video = tmp_path / "portrait.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=360x640:d=3:r=10",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(video),
        ],
        check=True,
    )
    out = tmp_path / "frames"
    frames = VideoProcessor(settings).extract_frames(str(video), out)
    assert [t for t, _ in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    for _, path in frames:
        with Image.open(path) as img:
            assert img.width == 640
            assert abs(img.height - 1138) <= 2


def test_frames_between_inclusive(tmp_path):
    for i in range(1, 9):  # 2 fps: t = 0.0 .. 3.5
        _solid(tmp_path / f"frame_{i:06d}.jpg", "red")
    got = frames_between(tmp_path, 1.0, 2.5, 2.0)
    assert [t for t, _ in got] == [1.0, 1.5, 2.0, 2.5]
    assert got[0][1].endswith("frame_000003.jpg")
    assert frames_between(tmp_path, 10.0, 12.0, 2.0) == []


def test_failed_probe_cleans_up_and_raises(tmp_path, settings, db, ai):
    bogus = tmp_path / "not_a_video.mp4"
    bogus.write_bytes(b"not a video")
    with pytest.raises(VideoProcessingError):
        index_video(
            "44444444-4444-4444-4444-444444444444",
            str(bogus),
            ai=ai,
            db=db,
            processor=VideoProcessor(settings),
            settings=settings,
        )
    assert not (settings.temp_dir / "44444444-4444-4444-4444-444444444444").exists()


def _patch_worker(monkeypatch, current_job, redis_conn):
    from src import job_queue, worker

    jq = job_queue.JobQueue(conn=redis_conn)
    monkeypatch.setattr(job_queue, "get_job_queue", lambda: jq)
    monkeypatch.setattr(worker, "get_current_job", lambda: current_job)
    return jq


def test_process_video_skips_when_metadata_missing(monkeypatch):
    import fakeredis

    from src import ai_service, vector_db, worker

    _patch_worker(monkeypatch, MagicMock(), fakeredis.FakeRedis())
    boom = MagicMock(side_effect=AssertionError("must not index"))
    monkeypatch.setattr(worker, "index_video", boom)
    monkeypatch.setattr(ai_service, "get_ai_service", boom)
    monkeypatch.setattr(vector_db, "get_vector_db", boom)
    assert worker.process_video("77777777-7777-7777-7777-777777777777", "/nope.mp4") == {}
    boom.assert_not_called()


def test_process_video_indexes_when_not_in_rq_job(monkeypatch):
    import fakeredis

    from src import ai_service, vector_db, worker

    _patch_worker(monkeypatch, None, fakeredis.FakeRedis())
    monkeypatch.setattr(ai_service, "get_ai_service", lambda: None)
    monkeypatch.setattr(vector_db, "get_vector_db", lambda: None)
    monkeypatch.setattr(worker, "index_video", MagicMock(side_effect=RuntimeError("sentinel")))
    with pytest.raises(RuntimeError, match="sentinel"):
        worker.process_video("77777777-7777-7777-7777-777777777777", "/nope.mp4")


def test_process_video_cleans_up_when_deleted_mid_run(monkeypatch, settings, db, vec):
    import fakeredis

    from src import ai_service, vector_db, worker
    from src.vector_db import Moment

    vid = "88888888-8888-8888-8888-888888888888"
    jq = _patch_worker(monkeypatch, MagicMock(), fakeredis.FakeRedis())
    from src import job_queue

    monkeypatch.setattr(job_queue, "get_current_job", lambda: MagicMock())
    jq.enqueue_video_processing(vid, "/nope.mp4")
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    thumb = settings.thumbnails_dir / f"{vid}_1.00.jpg"
    thumb.write_bytes(b"x")

    def fake_index(video_id, path, *, progress, **_):
        progress(0.1, "sampling")
        db.upsert(
            [
                Moment(
                    video_id=vid,
                    kind="speech",
                    start=1.0,
                    end=2.0,
                    peak=1.0,
                    text="hi",
                    text_vector=vec("hi"),
                    image_vector=None,
                    thumbnail=None,
                    camera=None,
                )
            ]
        )
        jq.cancel(vid)  # user deletes mid-run
        progress(0.5, "indexing frames")
        raise AssertionError("should have been cancelled")

    monkeypatch.setattr(worker, "index_video", fake_index)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service, "get_ai_service", lambda: None)
    monkeypatch.setattr(vector_db, "get_vector_db", lambda: db)
    assert worker.process_video(vid, "/nope.mp4") == {}
    assert db.count(vid) == 0
    assert not thumb.exists()
    assert jq.get_job_status(vid) is None


def test_process_video_cleans_up_when_deleted_then_unrelated_failure(monkeypatch, settings, db, vec):
    import fakeredis

    from src import ai_service, job_queue, vector_db, worker
    from src.vector_db import Moment

    vid = "99999999-9999-9999-9999-999999999999"
    jq = _patch_worker(monkeypatch, MagicMock(), fakeredis.FakeRedis())
    monkeypatch.setattr(job_queue, "get_current_job", lambda: MagicMock())
    jq.enqueue_video_processing(vid, "/nope.mp4")
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    thumb = settings.thumbnails_dir / f"{vid}_1.00.jpg"

    def fake_index(video_id, path, *, progress, **_):
        jq.cancel(vid)  # user deletes mid-run
        thumb.write_bytes(b"x")  # written after DELETE
        db.upsert(
            [
                Moment(
                    video_id=vid,
                    kind="speech",
                    start=1.0,
                    end=2.0,
                    peak=1.0,
                    text="hi",
                    text_vector=vec("hi"),
                    image_vector=None,
                    thumbnail=None,
                    camera=None,
                )
            ]
        )
        raise RuntimeError("unrelated failure before next progress()")

    monkeypatch.setattr(worker, "index_video", fake_index)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service, "get_ai_service", lambda: None)
    monkeypatch.setattr(vector_db, "get_vector_db", lambda: db)
    assert worker.process_video(vid, "/nope.mp4") == {}
    assert db.count(vid) == 0
    assert not thumb.exists()
    assert jq.get_job_status(vid) is None
