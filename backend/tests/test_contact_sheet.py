"""Contact sheets: aspect ratio, even sampling and size limits."""

from PIL import Image

from src.contact_sheet import make_contact_sheet


def _frames(tmp_path, n, size):
    out = []
    for i in range(n):
        path = tmp_path / f"f{i}.jpg"
        # noisy content so JPEG size is realistic
        noise = Image.effect_noise(size, 60).convert("RGB")
        noise.save(path, quality=85)
        out.append((i * 0.5, str(path)))
    return out


def test_sheet_single_frame(tmp_path):
    frames = _frames(tmp_path, 1, (640, 360))
    dest = make_contact_sheet(frames, tmp_path / "sheet.jpg", 8)
    assert dest.exists()
    with Image.open(dest) as img:
        assert img.size == (320, 180)
        assert img.format == "JPEG"


def test_sheet_portrait_under_limit(tmp_path):
    frames = _frames(tmp_path, 8, (640, 1138))
    dest = make_contact_sheet(frames, tmp_path / "sheet.jpg", 8)
    assert dest.stat().st_size < 3 * 1024 * 1024
    with Image.open(dest) as img:
        assert img.width <= 1280
        assert img.width == 1280
        assert img.height == 2 * round(320 * 1138 / 640)


def test_sheet_samples_evenly(tmp_path):
    frames = _frames(tmp_path, 20, (640, 360))
    dest = make_contact_sheet(frames, tmp_path / "sheet.jpg", 8)
    with Image.open(dest) as img:
        assert img.size == (4 * 320, 2 * 180)  # 8 cells, 4 columns


def test_sheet_fewer_frames_than_columns(tmp_path):
    frames = _frames(tmp_path, 3, (640, 360))
    dest = make_contact_sheet(frames, tmp_path / "sheet.jpg", 8)
    with Image.open(dest) as img:
        assert img.size == (3 * 320, 180)


def test_sheet_stamps_label(tmp_path):
    path = tmp_path / "f.jpg"
    Image.new("RGB", (640, 360), (200, 200, 200)).save(path)
    dest = make_contact_sheet([(72.5, str(path))], tmp_path / "s.jpg", 8)
    with Image.open(dest) as img:
        assert img.getpixel((2, 2))[0] < 40  # black label box in the top-left corner
        assert img.getpixel((300, 170))[0] > 150  # frame content elsewhere


def test_sheet_recompresses_when_too_large(tmp_path, monkeypatch):
    import src.contact_sheet as cs

    frames = _frames(tmp_path, 8, (640, 360))
    full = make_contact_sheet(frames, tmp_path / "full.jpg", 8).stat().st_size
    monkeypatch.setattr(cs, "MAX_BYTES", full - 1)
    dest = make_contact_sheet(frames, tmp_path / "sheet.jpg", 8)
    assert dest.stat().st_size < full


def test_format_label_is_plain_seconds():
    from src.contact_sheet import format_label

    assert format_label(65.5) == "65.5s"
    assert format_label(0) == "0.0s"
    assert format_label(12) == "12.0s"
