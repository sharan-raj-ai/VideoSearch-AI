"""Timestamped contact sheets: a grid of frames sent to the vision model in one image."""

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_WIDTH = 320
COLUMNS = 4
JPEG_QUALITY = 80
MAX_BYTES = 3 * 1024 * 1024  # re-save at lower quality above this
MIN_QUALITY = 40


def format_label(seconds: float) -> str:
    """Frame stamp: seconds since the start of the video, one decimal, e.g. `65.5s`."""
    return f"{max(seconds, 0.0):.1f}s"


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
    for t, path in chosen:
        with Image.open(path) as src:
            image = src.convert("RGB")
        height = max(1, round(CELL_WIDTH * image.height / image.width))
        cell = image.resize((CELL_WIDTH, height), Image.LANCZOS)
        _stamp(cell, format_label(t), font)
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


MAX_GRID_WIDTH = 960


def _jpeg_bytes(image: Image.Image) -> bytes:
    quality = JPEG_QUALITY
    while True:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        if buffer.tell() <= MAX_BYTES or quality <= MIN_QUALITY:
            return buffer.getvalue()
        quality -= 10


def make_batch_grid(rows: list[list[tuple[float, str]]], columns: int = 3) -> bytes:
    """One JPEG with a row per window: up to `columns` frames side by side, each stamped with its time."""
    if not rows or not any(rows):
        raise ValueError("Cannot make a grid without frames")
    font = _font()
    built: list[list[Image.Image]] = []
    for frames in rows:
        cells: list[Image.Image] = []
        for t, path in frames[:columns]:
            with Image.open(path) as src:
                image = src.convert("RGB")
            height = max(1, round(CELL_WIDTH * image.height / image.width))
            cell = image.resize((CELL_WIDTH, height), Image.LANCZOS)
            _stamp(cell, format_label(t), font)
            cells.append(cell)
        built.append(cells)
    row_heights = [max((c.height for c in cells), default=CELL_WIDTH * 9 // 16) for cells in built]
    grid = Image.new("RGB", (columns * CELL_WIDTH, sum(row_heights)), (0, 0, 0))
    y = 0
    for cells, height in zip(built, row_heights):
        for i, cell in enumerate(cells):
            grid.paste(cell, (i * CELL_WIDTH, y))
        y += height
    return _jpeg_bytes(grid)


def stack_sheets(paths: list[str], max_width: int = MAX_GRID_WIDTH) -> bytes:
    """Stack contact sheets vertically in one JPEG, each stamped "Candidate N" and at most `max_width` wide."""
    if not paths:
        raise ValueError("Cannot stack zero sheets")
    font = _font()
    parts: list[Image.Image] = []
    for n, path in enumerate(paths, start=1):
        with Image.open(path) as src:
            image = src.convert("RGB")
        if image.width > max_width:
            image = image.resize((max_width, max(1, round(image.height * max_width / image.width))), Image.LANCZOS)
        _stamp(image, f"Candidate {n}", font)
        parts.append(image)
    stacked = Image.new("RGB", (max(i.width for i in parts), sum(i.height for i in parts)), (0, 0, 0))
    y = 0
    for image in parts:
        stacked.paste(image, (0, y))
        y += image.height
    return _jpeg_bytes(stacked)
