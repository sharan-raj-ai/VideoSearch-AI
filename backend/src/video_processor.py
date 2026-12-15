"""
FFmpeg and image helpers: probe, frame sampling with near-duplicate removal,
thumbnails, and audio extraction in Whisper-sized chunks.
"""

import json
import shutil
import subprocess
from pathlib import Path

from loguru import logger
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


def dhash(image_path: str, size: int = 8) -> int:
    """64-bit difference hash: robust to small changes like compression noise."""
    with Image.open(image_path) as img:
        small = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = list(small.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def select_distinct_frames(frames: list[tuple[float, str]], threshold: int, max_gap: float) -> list[tuple[float, str]]:
    """
    Drop frames that look almost the same as the last kept frame, but keep at least
    one frame every `max_gap` seconds so long static shots stay searchable.
    """
    kept: list[tuple[float, str]] = []
    last_hash: int | None = None
    last_time = float("-inf")
    for timestamp, path in frames:
        current = dhash(path)
        if last_hash is None or hamming(current, last_hash) > threshold or timestamp - last_time >= max_gap:
            kept.append((timestamp, path))
            last_hash, last_time = current, timestamp
    return kept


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
        """Sample frames at the configured FPS. Returns (timestamp_seconds, path)."""
        fps = self.settings.frame_extraction_fps
        out_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                video_path,
                "-vf",
                f"fps={fps},scale='min(768,iw)':-2",
                "-q:v",
                "3",
                "-y",
                str(out_dir / "frame_%06d.jpg"),
            ]
        )
        frames = []
        for frame in sorted(out_dir.glob("frame_*.jpg")):
            index = int(frame.stem.split("_")[-1])  # ffmpeg numbers from 1
            frames.append((round((index - 1) / fps, 2), str(frame)))
        return frames

    def distinct_frames(self, video_path: str, out_dir: Path) -> tuple[list[tuple[float, str]], int]:
        """Sample frames, then drop near-duplicates. Returns (kept, total_sampled)."""
        frames = self.extract_frames(video_path, out_dir)
        kept = select_distinct_frames(frames, self.settings.frame_dedup_threshold, self.settings.frame_max_gap_seconds)
        logger.info("Frames: {} sampled, {} kept after near-duplicate removal", len(frames), len(kept))
        return kept, len(frames)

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
