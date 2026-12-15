"""Activity detection for static cameras: local numpy + Pillow only."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from src.config import Settings

GRAY_SIZE = (160, 90)
MOVING_PAIR_FRACTION = 0.10  # a pair is "moving" when more than this share of pixels changed
STATIC_PAIR_SHARE = 0.70  # video is static when at least this share of pairs are not moving
BG_HISTORY = 10
EPS = 1e-6


@dataclass
class Window:
    start: float
    end: float
    peak: float
    activity: float
    context: bool = False


def load_gray(path: str) -> np.ndarray:
    """160x90 grayscale float32 with a 3x3 box blur (suppresses sensor noise)."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L").resize(GRAY_SIZE, Image.BILINEAR), dtype=np.float32)
    padded = np.pad(arr, 1, mode="edge")
    h, w = arr.shape
    out = np.zeros_like(arr)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy : dy + h, dx : dx + w]
    return (out / 9.0).astype(np.float32)


def classify_camera(grays: list[np.ndarray], pixel_delta: int) -> Literal["static", "moving"]:
    if len(grays) < 2:
        return "static"
    still = 0
    for a, b in zip(grays, grays[1:]):
        if float(np.mean(np.abs(b - a) > pixel_delta)) <= MOVING_PAIR_FRACTION:
            still += 1
    return "static" if still / (len(grays) - 1) >= STATIC_PAIR_SHARE else "moving"


def _changes(grays: list[np.ndarray], pixel_delta: int) -> list[float]:
    out = []
    for i, g in enumerate(grays):
        if i == 0:
            out.append(0.0)
            continue
        bg = np.median(np.stack(grays[max(0, i - BG_HISTORY) : i]), axis=0)
        out.append(float(np.mean(np.abs(g - bg) > pixel_delta)))
    return out


def static_windows(times: list[float], grays: list[np.ndarray], duration: float, s: Settings) -> list[Window]:
    change = _changes(grays, s.motion_pixel_delta)
    active = [c >= s.motion_area_threshold for c in change]

    # runs of active frames, as (first_time, last_time)
    runs: list[list[float]] = []
    for t, a in zip(times, active):
        if not a:
            continue
        if runs and t - runs[-1][1] < s.window_merge_gap:
            runs[-1][1] = t
        else:
            runs.append([t, t])

    windows: list[Window] = []
    for first, last in runs:
        start = max(0.0, first - s.window_pad)
        end = min(duration, last + s.window_pad)
        end = max(end, start)
        n_pieces = max(1, int(np.ceil((end - start) / s.static_max_window - EPS)))
        step = (end - start) / n_pieces
        for k in range(n_pieces):
            ps = start + k * step
            pe = end if k == n_pieces - 1 else start + (k + 1) * step
            idx = [i for i, t in enumerate(times) if ps - EPS <= t <= pe + EPS]
            best = max(idx, key=lambda i: change[i]) if idx else None
            if best is None:
                windows.append(Window(ps, pe, ps, 0.0))
            else:
                windows.append(Window(ps, pe, times[best], change[best]))

    # context windows over long stretches with no window
    stretches, cursor = [], 0.0
    for w in windows:
        if w.start > cursor:
            stretches.append((cursor, w.start))
        cursor = max(cursor, w.end)
    stretches.append((cursor, duration))
    for a, b in stretches:
        if b - a >= s.context_every - EPS or (not windows and a == 0.0):
            t = a
            while t < b - EPS or t == a:
                windows.append(Window(t, t, t, 0.0, context=True))
                t += s.context_every
    return sorted(windows, key=lambda w: (w.start, w.end))


HIST_BINS = 32


def _hist(gray: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(gray, bins=HIST_BINS, range=(0, 256))
    return h / max(h.sum(), 1)


def _hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    """L1 distance between normalised 32-bin histograms (0..2)."""
    return float(np.abs(_hist(a) - _hist(b)).sum())


def moving_windows(times: list[float], grays: list[np.ndarray], duration: float, s: Settings) -> list[Window]:
    """Cut at shot changes, then split each shot into pieces of moving_max_window or less."""
    starts = [0.0]
    for i in range(1, len(grays)):
        if _hist_distance(grays[i - 1], grays[i]) > s.shot_cut_threshold:
            starts.append(times[i])
    ends = starts[1:] + [duration]
    windows: list[Window] = []
    for a, b in zip(starts, ends):
        a = min(max(a, 0.0), duration)
        b = min(max(b, a), duration)
        n = max(1, int(np.ceil((b - a) / s.moving_max_window - EPS)))
        step = (b - a) / n
        for k in range(n):
            ps = a + k * step
            pe = b if k == n - 1 else a + (k + 1) * step
            windows.append(Window(ps, pe, (ps + pe) / 2, 0.0))
    return windows


def apply_budget(windows: list[Window], max_events: int, duration: float) -> tuple[list[Window], float]:
    """Keep the first max_events windows in time order; report how far the video is covered."""
    ordered = sorted(windows, key=lambda w: (w.start, w.end))
    if len(ordered) <= max_events:
        return ordered, duration
    kept = ordered[:max_events]
    return kept, kept[-1].end


def find_windows(
    frames: list[tuple[float, str]], duration: float, s: Settings
) -> tuple[Literal["static", "moving"], list[Window], float]:
    times = [t for t, _ in frames]
    grays = [load_gray(p) for _, p in frames]
    mode = classify_camera(grays, s.motion_pixel_delta)
    build = static_windows if mode == "static" else moving_windows
    windows, indexed_until = apply_budget(build(times, grays, duration, s), s.max_events_per_video, duration)
    return mode, windows, indexed_until
