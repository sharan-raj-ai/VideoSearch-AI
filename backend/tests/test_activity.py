import numpy as np
from PIL import Image

from src.activity import (
    Window,
    _hist_distance,
    apply_budget,
    classify_camera,
    find_windows,
    load_gray,
    moving_windows,
    static_windows,
)
from src.config import Settings
from src.video_processor import VideoProcessor
from tests import synthetic

FPS = 2.0


def _run(tmp_path, n, events=None, noise=0, s=None):
    s = s or Settings(groq_api_key="x", jina_api_key="x", data_dir=tmp_path)
    frames = synthetic.make_frames(tmp_path / "f", n, events=events, noise=noise, fps=FPS)
    times = [t for t, _ in frames]
    grays = [load_gray(p) for _, p in frames]
    return static_windows(times, grays, n / FPS, s), times, grays


def test_load_gray_shape(tmp_path):
    frames = synthetic.make_frames(tmp_path, 1)
    g = load_gray(frames[0][1])
    assert g.shape == (90, 160) and g.dtype == np.float32


def test_cat_on_sill_is_detected(tmp_path):
    ev = [(12.0, synthetic.ellipse((400, 300, 445, 330)), 13.0)]
    wins, _, _ = _run(tmp_path, 60, ev)
    real = [w for w in wins if not w.context]
    assert len(real) == 1
    assert real[0].start <= 12.0 and real[0].end >= 13.0
    assert 12.0 <= real[0].peak <= 13.0


def test_door_ajar_detected(tmp_path):
    ev = [(20.0, synthetic.rect((600, 80, 625, 340)))]
    wins, _, _ = _run(tmp_path, 60, ev)
    real = [w for w in wins if not w.context]
    assert real and 18.5 <= real[0].start <= 20.0


IR_NOISE = 60  # raw pair differences far exceed MOTION_PIXEL_DELTA; only blur/downscale suppress them


def test_ir_noise_not_active(tmp_path):
    s = Settings(groq_api_key="x", jina_api_key="x", data_dir=tmp_path)
    frames = synthetic.make_frames(tmp_path / "f", 60, noise=IR_NOISE, fps=FPS)
    # Control: on raw full-resolution frames the noise WOULD read as motion.
    raw = [np.asarray(Image.open(p).convert("L"), dtype=np.float32) for _, p in frames[:10]]
    raw_fracs = [float(np.mean(np.abs(b - a) > s.motion_pixel_delta)) for a, b in zip(raw, raw[1:])]
    assert min(raw_fracs) >= 10 * s.motion_area_threshold
    # ...but after load_gray (downscale + blur) it is not.
    wins, _, _ = _run(tmp_path / "g", 60, noise=IR_NOISE)
    assert [w for w in wins if not w.context] == []


def test_cat_detected_under_ir_noise(tmp_path):
    ev = [(12.0, synthetic.ellipse((400, 300, 445, 330)), 13.0)]
    wins, _, _ = _run(tmp_path, 60, ev, noise=IR_NOISE)
    real = [w for w in wins if not w.context]
    assert len(real) == 1
    assert real[0].start <= 12.0 and real[0].end >= 13.0
    assert 12.0 <= real[0].peak <= 13.0


def test_no_motion_gives_only_context_windows(tmp_path):
    wins, _, _ = _run(tmp_path, 300)
    assert all(w.context for w in wins)
    assert [round(w.start) for w in wins] == [0, 60, 120]
    assert all(w.start == w.end == w.peak and w.activity == 0.0 for w in wins)


def test_long_activity_split_into_8s_pieces(tmp_path):
    ev = [(5.0 + i * 0.5, synthetic.rect((50 + 15 * i, 100, 110 + 15 * i, 200)), 5.5 + i * 0.5) for i in range(40)]
    wins, _, _ = _run(tmp_path, 60, ev)
    real = sorted((w for w in wins if not w.context), key=lambda w: w.start)
    assert len(real) >= 3
    assert all(w.end - w.start <= 8.0 + 1e-6 for w in real)
    for a, b in zip(real, real[1:]):
        assert abs(a.end - b.start) < 1e-6
    assert real[0].start <= 5.0 and real[-1].end >= 24.5


def test_single_frame_clip(tmp_path):
    s = Settings(groq_api_key="x", jina_api_key="x", data_dir=tmp_path)
    frames = synthetic.make_frames(tmp_path / "f", 1)
    wins = static_windows([0.0], [load_gray(frames[0][1])], 0.4, s)
    assert wins == [Window(0.0, 0.0, 0.0, 0.0, context=True)]


def test_windows_clamped_to_duration(tmp_path):
    ev = [(0.0, synthetic.rect((100, 100, 300, 300)), 0.5), (29.0, synthetic.rect((100, 100, 300, 300)))]
    wins, _, _ = _run(tmp_path, 60, ev)
    for w in wins:
        assert 0.0 <= w.start <= w.end <= 30.0


def test_classify_static_vs_moving(tmp_path):
    ev = [(5.0, synthetic.ellipse((400, 300, 445, 330)), 6.0)]
    _, _, grays = _run(tmp_path, 30, ev)
    assert classify_camera(grays, 25) == "static"

    base = synthetic.textured_background()
    moving = []
    for i in range(20):
        p = tmp_path / f"m{i}.jpg"
        Image.fromarray(np.roll(base, 20 * i, axis=1)).save(p, quality=95)
        moving.append(load_gray(str(p)))
    assert classify_camera(moving, 25) == "moving"


def test_make_video_smoke(tmp_path):
    s = Settings(groq_api_key="x", jina_api_key="x", data_dir=tmp_path)
    video = synthetic.make_video(tmp_path, 8, size=(320, 180))
    frames = VideoProcessor(s).extract_frames(video, tmp_path / "out")
    assert len(frames) >= 7
    assert frames[0][0] == 0.0


def _moving(tmp_path, n, cut_at=None):
    frames = synthetic.make_moving_frames(tmp_path / "m", n, cut_at=cut_at)
    return [t for t, _ in frames], [load_gray(p) for _, p in frames]


def _settings(tmp_path, **kw):
    return Settings(groq_api_key="x", jina_api_key="x", data_dir=tmp_path, **kw)


def test_shot_cut_splits(tmp_path):
    times, grays = _moving(tmp_path, 24, cut_at=6.0)
    wins = moving_windows(times, grays, 12.0, _settings(tmp_path))
    assert not any(w.start < 6.0 - 1e-6 and w.end > 6.0 + 1e-6 for w in wins)
    assert any(abs(w.end - 6.0) < 1e-6 for w in wins)
    assert any(abs(w.start - 6.0) < 1e-6 for w in wins)
    dists = [_hist_distance(a, b) for a, b in zip(grays, grays[1:])]
    within_shot = max(d for i, d in enumerate(dists) if i != 11)
    assert dists[11] > _settings(tmp_path).shot_cut_threshold > within_shot


def test_moving_pieces_max_6s(tmp_path):
    times, grays = _moving(tmp_path, 60)
    wins = moving_windows(times, grays, 30.0, _settings(tmp_path))
    assert all(w.end - w.start <= 6.0 + 1e-6 for w in wins)
    assert wins[0].start == 0.0 and abs(wins[-1].end - 30.0) < 1e-6
    for a, b in zip(wins, wins[1:]):
        assert abs(a.end - b.start) < 1e-6
    for w in wins:
        assert abs(w.peak - (w.start + w.end) / 2) < 1e-6


def test_moving_single_frame_and_empty(tmp_path):
    times, grays = _moving(tmp_path, 1)
    wins = moving_windows(times, grays, 0.4, _settings(tmp_path))
    assert len(wins) == 1 and 0.0 <= wins[0].start <= wins[0].end <= 0.4
    assert moving_windows([], [], 0.0, _settings(tmp_path)) == [Window(0.0, 0.0, 0.0, 0.0)]


def test_budget_truncates_in_time_order():
    windows = [Window(i, i + 1.0, i + 0.5, 0.0) for i in range(100)]
    kept, until = apply_budget(windows, 80, 100.0)
    assert kept == windows[:80] and until == windows[79].end


def test_budget_no_truncation_returns_duration():
    windows = [Window(i, i + 1.0, i + 0.5, 0.0) for i in range(10)]
    kept, until = apply_budget(windows, 80, 42.0)
    assert kept == windows and until == 42.0


def test_find_windows_static_and_moving(tmp_path):
    s = _settings(tmp_path)
    ev = [(5.0, synthetic.ellipse((400, 300, 445, 330)), 6.0)]
    frames = synthetic.make_frames(tmp_path / "s", 30, events=ev)
    mode, wins, until = find_windows(frames, 15.0, s)
    assert mode == "static" and until == 15.0 and any(not w.context for w in wins)

    frames = synthetic.make_moving_frames(tmp_path / "mv", 24)
    mode, wins, until = find_windows(frames, 12.0, s)
    assert mode == "moving" and until == 12.0 and all(w.end - w.start <= 6.0 + 1e-6 for w in wins)
