"""Timestamped contact sheets: a grid of frames sent to the vision model in one image."""

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_WIDTH = 320
COLUMNS = 4
JPEG_QUALITY = 80
MAX_BYTES = 3 * 1024 * 1024  # re-save at lower quality above this
MIN_QUALITY = 40


def format_clock(seconds: float) -> str:
    """`m:ss.s`."""
    tenths = round(max(seconds, 0.0) * 10)
    minutes, rest = divmod(tenths, 600)
    return f"{minutes}:{rest / 10:04.1f}"


def _font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=16)  # Pillow >= 10.1 ships a scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def _pick_evenly(frames: list[tuple[float, str]], count: int) -> list[tuple[float, str]]:
    if len(frames) <= count:
        return list(frames)
    if count == 1:
        return [frames[len(frames) // 2]]
    last = len(frames) - 1
    return [frames[round(i * last / (count - 1))] for i in range(count)]


def _stamp(cell: Image.Image, text: str, font) -> None:
    draw = ImageDraw.Draw(cell)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.rectangle((0, 0, right - left + 8, bottom - top + 8), fill=(0, 0, 0))
    draw.text((4 - left, 4 - top), text, fill=(255, 255, 255), font=font)


def make_contact_sheet(frames: list[tuple[float, str]], dest: Path, max_frames: int) -> Path:
    """Tile `(time, image_path)` frames into one JPEG, stamping each cell with its number and time."""
    if not frames:
        raise ValueError("Cannot make a contact sheet without frames")
    chosen = _pick_evenly(frames, max(1, max_frames))
    font = _font()
    cells: list[Image.Image] = []
    for i, (t, path) in enumerate(chosen):
        with Image.open(path) as src:
            image = src.convert("RGB")
        height = max(1, round(CELL_WIDTH * image.height / image.width))
        cell = image.resize((CELL_WIDTH, height), Image.LANCZOS)
        _stamp(cell, f"{i + 1} \u00b7 {format_clock(t)}", font)
        cells.append(cell)

    cols = min(COLUMNS, len(cells))
    rows = -(-len(cells) // cols)
    cell_h = max(c.height for c in cells)
    sheet = Image.new("RGB", (cols * CELL_WIDTH, rows * cell_h), (0, 0, 0))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * CELL_WIDTH, (i // cols) * cell_h))

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    quality = JPEG_QUALITY
    while True:
        buffer = io.BytesIO()
        sheet.save(buffer, "JPEG", quality=quality)
        if buffer.tell() <= MAX_BYTES or quality <= MIN_QUALITY:
            break
        quality -= 10
    dest.write_bytes(buffer.getvalue())
    return dest
