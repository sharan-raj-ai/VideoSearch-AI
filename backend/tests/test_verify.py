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
