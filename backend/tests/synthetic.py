"""Synthetic frames and videos (Pillow + FFmpeg) for tests."""

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

Event = tuple  # (start, draw_fn) or (start, draw_fn, end); visible while start <= t < end


def textured_background(size: tuple[int, int] = (768, 432), seed: int = 7) -> np.ndarray:
    """A fixed, blocky grey texture (H, W, 3) uint8, so camera shifts are visible."""
    w, h = size
    rng = np.random.default_rng(seed)
    small = rng.integers(60, 200, size=(max(h // 8, 1), max(w // 8, 1)), dtype=np.uint8)
    grey = np.kron(small, np.ones((8, 8), dtype=np.uint8))[:h, :w]
    return np.repeat(grey[:, :, None], 3, axis=2)


def _frame(base: np.ndarray, t: float, events: list[Event], noise: int, rng: np.random.Generator) -> Image.Image:
    img = Image.fromarray(base.copy())
    draw = ImageDraw.Draw(img)
    for ev in events:
        start, fn = ev[0], ev[1]
        end = ev[2] if len(ev) > 2 else float("inf")
        if start <= t < end:
            fn(draw)
    if noise:
        arr = np.asarray(img).astype(np.int16)
        arr += rng.integers(-noise, noise + 1, size=arr.shape[:2], dtype=np.int16)[:, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


def make_frames(
    tmp: Path,
    n: int,
    size: tuple[int, int] = (768, 432),
    events: list[Event] | None = None,
    noise: int = 0,
    fps: float = 2.0,
) -> list[tuple[float, str]]:
    """Write n JPEG frames (no FFmpeg). Events are (start, draw_fn[, end]); returns (t, path)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    base = textured_background(size)
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        t = i / fps
        path = tmp / f"frame_{i + 1:05d}.jpg"
        _frame(base, t, events or [], noise, rng).save(path, quality=95)
        out.append((t, str(path)))
    return out


def make_video(
    tmp: Path,
    n: int,
    size: tuple[int, int] = (768, 432),
    events: list[Event] | None = None,
    noise: int = 0,
    fps: float = 2.0,
    name: str = "clip.mp4",
) -> str:
    """The same frames encoded to an mp4 with FFmpeg. Returns the video path."""
    tmp = Path(tmp)
    frames_dir = tmp / "src_frames"
    make_frames(frames_dir, n, size, events, noise, fps)
    out = tmp / name
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%05d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
        ],
        check=True,
    )  # fmt: skip
    return str(out)


def ellipse(box: tuple[int, int, int, int]) -> Callable[[ImageDraw.ImageDraw], None]:
    return lambda d: d.ellipse(box, fill=(10, 10, 10))


def rect(box: tuple[int, int, int, int]) -> Callable[[ImageDraw.ImageDraw], None]:
    return lambda d: d.rectangle(box, fill=(10, 10, 10))


def make_moving_frames(
    tmp: Path,
    n: int,
    size: tuple[int, int] = (768, 432),
    shift: int = 20,
    cut_at: float | None = None,
    fps: float = 2.0,
) -> list[tuple[float, str]]:
    """Frames of a camera panning `shift` px per frame; dark before `cut_at`, bright from it on."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    base = textured_background(size).astype(np.float32)
    out = []
    for i in range(n):
        t = i / fps
        arr = np.roll(base, shift * i, axis=1)
        arr = arr * 0.4 if cut_at is not None and t < cut_at else arr * 1.2 + 20
        path = tmp / f"frame_{i + 1:05d}.jpg"
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path, quality=95)
        out.append((t, str(path)))
    return out
