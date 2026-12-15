"""Parsing the vision model's verdicts."""

import json

from src.verify import Verdict, parse_verdicts


def test_parse_valid():
    raw = json.dumps(
        {
            "verdicts": [
                {"candidate": 1, "match": True, "timestamp": 12.5, "explanation": "door opens"},
                {"candidate": 2, "match": False, "timestamp": None, "explanation": "no"},
            ]
        }
    )
    assert parse_verdicts(raw, 2) == [
        Verdict(1, True, 12.5, "door opens"),
        Verdict(2, False, None, "no"),
    ]


def test_parse_malformed_returns_none():
    assert parse_verdicts("not json {", 3) is None
    assert parse_verdicts("", 3) is None
    assert parse_verdicts('{"verdicts": "x"}', 3) is None


def test_missing_candidate_is_no_match():
    raw = json.dumps({"verdicts": [{"candidate": 2, "match": True, "timestamp": 3, "explanation": "y"}]})
    result = parse_verdicts(raw, 3)
    assert [v.candidate for v in result] == [1, 2, 3]
    assert [v.match for v in result] == [False, True, False]
    assert result[0].timestamp is None


def test_bare_list_accepted():
    raw = json.dumps([{"candidate": 1, "match": True, "timestamp": 1.0, "explanation": "z"}])
    assert parse_verdicts(raw, 1)[0].match is True


def test_fenced_json_and_string_numbers():
    raw = '```json\n{"verdicts": [{"candidate": "1", "match": true, "timestamp": "4.5", "explanation": "e"}]}\n```'
    assert parse_verdicts(raw, 1) == [Verdict(1, True, 4.5, "e")]


def test_out_of_range_candidates_ignored():
    raw = json.dumps([{"candidate": 9, "match": True, "timestamp": 1, "explanation": ""}])
    assert parse_verdicts(raw, 3) is None
    raw = json.dumps(
        [
            {"candidate": 0, "match": True, "timestamp": 1, "explanation": ""},
            {"candidate": 1, "match": True, "timestamp": 1, "explanation": ""},
        ]
    )
    assert [v.candidate for v in parse_verdicts(raw, 1)] == [1]


def test_bad_timestamp_becomes_none():
    raw = json.dumps([{"candidate": 1, "match": True, "timestamp": "soon", "explanation": ""}])
    assert parse_verdicts(raw, 1)[0].timestamp is None


def test_timestamp_formats():
    for stamp in (65.5, "65.5", "65.5s", "1:05.5", " 1:05.5 "):
        raw = json.dumps([{"candidate": 1, "match": True, "timestamp": stamp, "explanation": ""}])
        assert parse_verdicts(raw, 1)[0].timestamp == 65.5, stamp
    for stamp in (True, "nan", "inf", "1:xx"):
        raw = json.dumps([{"candidate": 1, "match": True, "timestamp": stamp, "explanation": ""}])
        assert parse_verdicts(raw, 1)[0].timestamp is None, stamp


# --- verify_candidates: sheets, one call, retry, snapping -------------------------------

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from src.verify import verify_candidates  # noqa: E402

VIDEO = "33333333-3333-3333-3333-333333333333"


@pytest.fixture
def frames(settings):
    folder = settings.frames_dir(VIDEO)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(41):  # 0..20 s at 2 fps
        Image.new("RGB", (16, 9), (i, i, i)).save(folder / f"frame_{i + 1:06d}.jpg")
    return folder


def cand(cid, start, end, peak):
    return {"id": cid, "kind": "event", "start": start, "end": end, "peak": peak}


def test_verify_candidates_snaps_clamps_and_keys_by_id(frames, ai, settings):
    ai.verify_reply = json.dumps(
        {
            "verdicts": [
                {"candidate": 1, "match": True, "timestamp": 5.3, "explanation": "yes"},
                {"candidate": 2, "match": True, "timestamp": None, "explanation": "seen"},
                {"candidate": 3, "match": True, "timestamp": 1.0, "explanation": "early"},
            ]
        }
    )
    got = verify_candidates(
        "q", [cand("a", 4, 7, 5), cand("b", 10, 12, 11), cand("c", 15, 18, 16)], ai, settings, VIDEO
    )
    # Sheet for [3, 8] s keeps 8 of 11 frames: 3, 3.5, 4.5, 5, 6, 6.5, 7.5, 8 (no 5.5), so 5.3 -> 5.0
    assert got["a"] == Verdict(1, True, 5.0, "yes")
    assert got["b"].timestamp == 11  # null -> peak
    assert got["c"].timestamp == 15  # clamped to the window start


def test_verify_candidates_single_frame_window(settings, ai):
    folder = settings.frames_dir(VIDEO)
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (9, 16), (1, 2, 3)).save(folder / "frame_000001.jpg")
    ai.verify_reply = json.dumps([{"candidate": 1, "match": True, "timestamp": 0.4}])
    got = verify_candidates("q", [cand("only", 0, 0.4, 0.2)], ai, settings, VIDEO)
    assert got["only"].timestamp == 0.0


def test_verify_candidates_retries_once_then_none(frames, ai, settings):
    ai.verify_reply = "not json"
    assert verify_candidates("q", [cand("a", 4, 7, 5)], ai, settings, VIDEO) is None
    assert ai.calls["verify"] == 2


def test_verify_candidates_error_is_none(frames, ai, settings):
    from src.ai_service import AIServiceError

    ai.verify_reply = AIServiceError("down")
    assert verify_candidates("q", [cand("a", 4, 7, 5)], ai, settings, VIDEO) is None
    assert ai.calls["verify"] == 1


def test_verify_candidates_without_frames_makes_no_call(settings, ai):
    assert verify_candidates("q", [cand("a", 4, 7, 5)], ai, settings, VIDEO) == {}
    assert verify_candidates("q", [], ai, settings, VIDEO) == {}
    assert ai.calls["verify"] == 0


def test_verify_candidates_sheets_are_temporary(frames, ai, settings):
    seen = []

    def spy(question, sheets):
        seen.extend(sheets)
        assert all(Path(s).is_file() for s in sheets)
        raise RuntimeError("boom")

    ai.verify = spy
    with pytest.raises(RuntimeError):
        verify_candidates("q", [cand("a", 4, 7, 5)], ai, settings, VIDEO)
    assert seen and not any(Path(s).exists() for s in seen)
