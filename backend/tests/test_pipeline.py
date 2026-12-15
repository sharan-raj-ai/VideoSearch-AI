"""End-to-end indexing with real FFmpeg and a fake AI provider."""

import shutil
import subprocess

import pytest
from PIL import Image

from src.search import search_video
from src.video_processor import VideoProcessingError, VideoProcessor, dhash, hamming, select_distinct_frames
from src.worker import index_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _solid(path, color):
    Image.new("RGB", (64, 48), color).save(path)
    return str(path)


def test_dhash_identical_vs_different(tmp_path):
    red = _solid(tmp_path / "r.jpg", "red")
    red2 = _solid(tmp_path / "r2.jpg", "red")
    stripes = tmp_path / "s.jpg"
    img = Image.new("RGB", (64, 48), "white")
    for x in range(0, 64, 8):
        img.paste("black", (x, 0, x + 4, 48))
    img.save(stripes)
    assert hamming(dhash(red), dhash(red2)) == 0
    assert hamming(dhash(red), dhash(str(stripes))) > 6


def test_select_distinct_frames_keeps_changes_and_max_gap(tmp_path):
    frames = [(float(t), _solid(tmp_path / f"{t}.jpg", "red")) for t in range(25)]
    kept = select_distinct_frames(frames, threshold=6, max_gap=10)
    assert [t for t, _ in kept] == [0.0, 10.0, 20.0]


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

    assert stats["frames_sampled"] >= 6
    assert stats["frames_indexed"] < stats["frames_sampled"]  # static red frames were collapsed
    assert stats["segments_indexed"] == 2
    assert db.count(video_id) == stats["frames_indexed"] + 2
    assert stages[-1] == (1.0, "completed")
    assert list(settings.thumbnails_dir.glob(f"{video_id}_*.jpg"))
    assert not (settings.temp_dir / video_id).exists()  # temp files cleaned up

    hits = search_video("pattern", video_id, 3, db, ai, mode="hybrid")
    assert hits[0].type == "audio"
    assert hits[0].timestamp == 3.5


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
