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
    assert settings.frames_dir(video_id).is_dir()  # frames stay on disk for later tasks
    assert stats["speech_segments"] == 2
    assert db.count(video_id) == stats["events_found"] + 2
    assert stages[-1] == (1.0, "completed")
    assert list(settings.thumbnails_dir.glob(f"{video_id}_*.jpg"))
    assert not (settings.temp_dir / video_id).exists()  # temp files cleaned up

    hits = search_video("pattern", video_id, 3, db, ai, settings, mode="hybrid").hits
    audio = [h for h in hits if h.kind == "speech"]
    assert audio and audio[0].timestamp == 3.5


EVENT_VIDEO = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def _event_clip(tmp_path):
    from tests import synthetic

    return synthetic.make_video(tmp_path, 40, events=[(8.0, synthetic.ellipse((400, 300, 445, 330)))], noise=2)


def _events(db):
    """Event points of the test video as simple namespaces (payload fields + vector names)."""
    from types import SimpleNamespace

    points, _ = db.client.scroll(
        db.collection, scroll_filter=db._video_filter(EVENT_VIDEO), limit=1000, with_payload=True, with_vectors=True
    )
    return [
        SimpleNamespace(**p.payload, has_text_vector="dense" in p.vector, has_image_vector="image" in p.vector)
        for p in points
        if p.payload["kind"] == "event"
    ]


def _index(clip, settings, db, ai, progress=lambda f, s: None):
    return index_video(
        EVENT_VIDEO, clip, ai=ai, db=db, processor=VideoProcessor(settings), settings=settings, progress=progress
    )


def test_index_static_clip_finds_event(tmp_path, settings, db, ai):
    stages = []
    stats = _index(_event_clip(tmp_path), settings, db, ai, lambda f, s: stages.append((f, s)))
    assert stats["camera"] == "static"
    assert stats["events_found"] >= 1
    assert [s for _, s in stages][:3] == ["probing", "sampling frames", "detecting activity"]
    assert stages[-1] == (1.0, "completed")
    hit = [m for m in _events(db) if m.start <= 8 <= m.end]
    assert hit
    assert hit[0].text == f"a test event at {hit[0].peak:.1f}s"
    assert hit[0].thumbnail and hit[0].has_image_vector and hit[0].has_text_vector and hit[0].camera == "static"


def test_describe_failure_keeps_window(tmp_path, settings, db, ai):
    from src.ai_service import AIServiceError

    def boom(frames):
        raise AIServiceError("vision down")

    ai.describe_window = boom
    stats = _index(_event_clip(tmp_path), settings, db, ai)
    assert stats["events_found"] >= 1
    events = _events(db)
    assert len(events) >= stats["events_found"]
    assert all(m.text is None and not m.has_text_vector and m.has_image_vector for m in events)


def test_quota_error_fails_job_with_message(monkeypatch, tmp_path, settings, db, ai):
    import fakeredis

    from src import ai_service, vector_db, worker
    from src.ai_service import QuotaExceededError

    def boom(frames):
        raise QuotaExceededError("Groq quota exhausted")

    ai.describe_window = boom
    with pytest.raises(QuotaExceededError):
        _index(_event_clip(tmp_path), settings, db, ai)

    jq = _patch_worker(monkeypatch, None, fakeredis.FakeRedis())
    jq.enqueue_video_processing(EVENT_VIDEO, "/x.mp4")
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service, "AIService", lambda **_: ai)
    monkeypatch.setattr(vector_db, "get_vector_db", lambda: db)
    with pytest.raises(QuotaExceededError):
        worker.process_video(EVENT_VIDEO, str(tmp_path / "clip.mp4"))
    status = jq.get_job_status(EVENT_VIDEO)
    assert status["status"] == "failed" and "Groq quota exhausted" in status["error"]


def test_frames_kept_after_indexing(tmp_path, settings, db, ai):
    _index(_event_clip(tmp_path), settings, db, ai)
    assert list(settings.frames_dir(EVENT_VIDEO).glob("frame_*.jpg"))
    assert not (settings.temp_dir / EVENT_VIDEO).exists()


def test_delete_removes_frames_dir(tmp_path, settings, db, ai):
    from fastapi.testclient import TestClient

    from src import main

    frames = settings.frames_dir(EVENT_VIDEO)
    frames.mkdir(parents=True)
    (frames / "frame_000001.jpg").write_bytes(b"x")
    queue = MagicMock()
    queue.cancel.return_value = False
    main.app.dependency_overrides[main.get_settings] = lambda: settings
    main.app.dependency_overrides[main.vector_db_dep] = lambda: db
    main.app.dependency_overrides[main.job_queue_dep] = lambda: queue
    main.app.dependency_overrides[main.answer_cache_dep] = lambda: MagicMock()
    try:
        assert TestClient(main.app).delete(f"/video/{EVENT_VIDEO}").status_code == 200
    finally:
        main.app.dependency_overrides.clear()
    assert not frames.exists()


def test_quiet_clip_context_windows_are_indexed_but_not_counted(tmp_path, settings, db, ai):
    from tests import synthetic

    stats = _index(synthetic.make_video(tmp_path, 10, noise=2), settings, db, ai)
    assert stats["events_found"] == 0
    assert stats["events_described"] == 0
    assert _events(db)  # the quiet-camera placeholder stays searchable


def test_events_described_counts_described_event_windows(tmp_path, settings, db, ai):
    stats = _index(_event_clip(tmp_path), settings, db, ai)
    assert stats["events_found"] >= 1
    assert stats["events_described"] == stats["events_found"]


def test_events_described_drops_when_descriptions_fail(tmp_path, settings, db, ai):
    from src.ai_service import AIServiceError

    def boom(frames):
        raise AIServiceError("vision down")

    ai.describe_window = boom
    stats = _index(_event_clip(tmp_path), settings, db, ai)
    assert stats["events_found"] >= 1 and stats["events_described"] == 0


def test_stats_contains_api_calls(tmp_path, settings, db, ai):
    stats = _index(_event_clip(tmp_path), settings, db, ai)
    assert set(stats) >= {"camera", "events_found", "speech_segments", "indexed_until", "duration", "frames_sampled"}
    assert stats["api_calls"]["describe_window"] == stats["events_found"]
    assert stats["api_calls"]["embed_images"] >= 1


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
    monkeypatch.setattr(ai_service, "AIService", boom)
    monkeypatch.setattr(vector_db, "get_vector_db", boom)
    assert worker.process_video("77777777-7777-7777-7777-777777777777", "/nope.mp4") == {}
    boom.assert_not_called()


def test_process_video_indexes_when_not_in_rq_job(monkeypatch):
    import fakeredis

    from src import ai_service, vector_db, worker

    _patch_worker(monkeypatch, None, fakeredis.FakeRedis())
    monkeypatch.setattr(ai_service, "AIService", lambda **_: None)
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
    monkeypatch.setattr(ai_service, "AIService", lambda **_: None)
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
    monkeypatch.setattr(ai_service, "AIService", lambda **_: None)
    monkeypatch.setattr(vector_db, "get_vector_db", lambda: db)
    assert worker.process_video(vid, "/nope.mp4") == {}
    assert db.count(vid) == 0
    assert not thumb.exists()
    assert jq.get_job_status(vid) is None


def test_worker_describes_six_windows_in_two_calls(monkeypatch, tmp_path, settings, db, ai):
    from src import worker
    from src.activity import Window

    windows = [Window(start=i * 4.0, end=i * 4.0 + 2.0, peak=i * 4.0 + 1.0, activity=1.0) for i in range(6)]
    monkeypatch.setattr(worker, "find_windows", lambda frames, duration, s: ("static", windows, duration))
    settings.describe_batch_size = 4
    sizes = []
    original = ai.describe_windows

    def spy(windows_frames):
        sizes.append(len(windows_frames))
        return original(windows_frames)

    ai.describe_windows = spy
    stats = _index(_event_clip(tmp_path), settings, db, ai)
    assert sizes == [4, 2]
    assert stats["events_described"] == 6
