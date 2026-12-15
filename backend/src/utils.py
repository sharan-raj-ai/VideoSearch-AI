"""Small helpers."""

import os

_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


def get_safe_filename(filename: str) -> str:
    """Strip directories and unusual characters so an upload name can't escape the upload folder."""
    name = os.path.basename(filename.replace("\\", "/"))
    safe = "".join(c if c in _SAFE_CHARS else "_" for c in name).lstrip(".")
    return safe or "video.mp4"


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
