"""
FFmpeg and image helpers: probe, frame sampling,
thumbnails, and audio extraction in Whisper-sized chunks.
"""

import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from .config import SUPPORTED_VIDEO_FORMATS, Settings, get_settings


class VideoProcessingError(Exception):
    """Raised when a video cannot be processed."""


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise VideoProcessingError("FFmpeg is not installed (apt install ffmpeg / brew install ffmpeg)") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace")[-500:] if exc.stderr else ""
        raise VideoProcessingError(f"{cmd[0]} failed: {stderr}") from exc


def frames_between(frames_dir: Path, start: float, end: float, fps: float) -> list[tuple[float, str]]:
    """Frames in `frames_dir` with start <= timestamp <= end (inclusive), oldest first."""
    found = []
    for frame in sorted(Path(frames_dir).glob("frame_*.jpg")):
        timestamp = (int(frame.stem.split("_")[-1]) - 1) / fps  # ffmpeg numbers from 1
        if start - 1e-6 <= timestamp <= end + 1e-6:
            found.append((timestamp, str(frame)))
    return found


class VideoProcessor:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def probe(self, video_path: str) -> dict:
        path = Path(video_path)
        if not path.exists():
            raise VideoProcessingError(f"Video file not found: {video_path}")
        if path.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            raise VideoProcessingError(f"Unsupported format: {path.suffix}")

        result = _run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)])
        try:
            info = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise VideoProcessingError("Could not parse ffprobe output") from exc

        streams = info.get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), None)
        if video is None:
            raise VideoProcessingError("No video stream found")
        duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0)
        if duration <= 0:
            raise VideoProcessingError("Could not determine video duration")
        return {
            "duration": duration,
            "width": int(video.get("width", 0)),
            "height": int(video.get("height", 0)),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams),
        }

    def extract_frames(self, video_path: str, out_dir: Path) -> list[tuple[float, str]]:
        """
        Sample frames at ANALYSIS_FPS into `out_dir`, scaled to ANALYSIS_FRAME_WIDTH wide
        (aspect ratio kept). Returns (timestamp_seconds, path).
        """
        fps = self.settings.analysis_fps
        out_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                video_path,
                "-vf",
                f"fps={fps},scale={self.settings.analysis_frame_width}:-2",
                "-q:v",
                "3",
                "-y",
                str(out_dir / "frame_%06d.jpg"),
            ]
        )
        frames = []
        for frame in sorted(out_dir.glob("frame_*.jpg")):
            index = int(frame.stem.split("_")[-1])  # ffmpeg numbers from 1
            frames.append(((index - 1) / fps, str(frame)))
        return frames

    @staticmethod
    def make_thumbnail(frame_path: str, dest: Path, width: int = 320) -> str:
        with Image.open(frame_path) as img:
            ratio = width / img.width
            img.convert("RGB").resize((width, max(1, int(img.height * ratio)))).save(dest, "JPEG", quality=80)
        return dest.name

    def extract_audio_chunks(self, video_path: str, out_dir: Path) -> list[tuple[float, str]]:
        """
        Extract 16 kHz mono MP3 in fixed-length chunks so each stays far below the
        25 MB free-tier upload limit. Returns (offset_seconds, path) per chunk.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        seconds = self.settings.audio_chunk_seconds
        _run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                video_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                "-f",
                "segment",
                "-segment_time",
                str(seconds),
                "-reset_timestamps",
                "1",
                "-y",
                str(out_dir / "audio_%03d.mp3"),
            ]
        )
        chunks = sorted(out_dir.glob("audio_*.mp3"))
        return [(i * seconds, str(p)) for i, p in enumerate(chunks) if p.stat().st_size > 0]

    @staticmethod
    def cleanup(path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)
