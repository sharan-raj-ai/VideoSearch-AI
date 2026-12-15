"""The double-check: contact sheets for event candidates, one vision call, verdict parsing."""

import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from loguru import logger

from .ai_service import AIProvider, AIServiceError
from .config import Settings
from .contact_sheet import _pick_evenly, make_contact_sheet
from .video_processor import frames_between

SHEET_MARGIN = 1.0  # seconds of frames shown either side of a window
VERIFY_ATTEMPTS = 2  # one retry when the reply can't be parsed

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


@dataclass
class Verdict:
    candidate: int
    match: bool
    timestamp: float | None
    explanation: str


_CLOCK = re.compile(r"^(\d+):(\d{1,2}(?:\.\d+)?)$")


def _number(value) -> float | None:
    """A finite number of seconds from a number, `"65.5"`, `"65.5s"`, `"1:05.5"`; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        clock = _CLOCK.match(text)
        if clock:
            return int(clock.group(1)) * 60 + float(clock.group(2))
        value = text[:-1].strip() if text.endswith("s") else text
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _match(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes")
    return value is True


def parse_verdicts(raw: str, n: int) -> list[Verdict] | None:
    """One verdict per candidate 1..n (missing ones are `match=False`), or None if nothing usable."""
    text = (raw or "").strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except ValueError:
        return None
    items = data.get("verdicts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return None

    found: dict[int, Verdict] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        number = _number(item.get("candidate"))
        if number is None or number != int(number) or not 1 <= int(number) <= n:
            continue
        candidate = int(number)
        if candidate in found:
            continue
        found[candidate] = Verdict(
            candidate=candidate,
            match=_match(item.get("match")),
            timestamp=_number(item.get("timestamp")),
            explanation=str(item.get("explanation") or "").strip(),
        )
    if not found:
        return None
    return [found.get(i) or Verdict(i, False, None, "") for i in range(1, n + 1)]


def _confirmed_time(verdict: Verdict, cand: dict, sheet_times: list[float]) -> float:
    """The jump point: the model's time snapped to the nearest sheet frame (or the peak), inside the window."""
    start, end = float(cand["start"]), float(cand["end"])
    if verdict.timestamp is None:
        t = cand.get("peak")
        t = float(t) if t is not None else start
    else:
        t = min(sheet_times, key=lambda s: abs(s - verdict.timestamp))
    return min(max(t, start), end)


def verify_candidates(
    question: str, candidates: list[dict], ai: AIProvider, settings: Settings, video_id: str
) -> dict[str, Verdict] | None:
    """
    Double-check event candidates in one vision call, one contact sheet each.

    Returns verdicts keyed by candidate id (confirmed ones carry the clamped jump point),
    `{}` when no candidate has frames on disk (nothing to ask), or None when the call
    failed or its reply was unusable twice.
    """
    frames_dir = settings.frames_dir(video_id)
    with tempfile.TemporaryDirectory(prefix="sheets-") as tmp:
        sent: list[tuple[dict, list[float]]] = []
        sheets: list[str] = []
        for cand in candidates:
            start, end = float(cand["start"]), float(cand["end"])
            frames = frames_between(frames_dir, start - SHEET_MARGIN, end + SHEET_MARGIN, settings.analysis_fps)
            if not frames:
                logger.info("No stored frames for {}-{}s; left unverified", start, end)
                continue
            chosen = _pick_evenly(frames, settings.sheet_max_frames)
            try:
                path = make_contact_sheet(chosen, Path(tmp) / f"sheet_{len(sheets) + 1}.jpg", settings.sheet_max_frames)
            except (OSError, ValueError) as exc:
                logger.warning("Contact sheet failed for {}-{}s: {}", start, end, exc)
                continue
            sent.append((cand, [t for t, _ in chosen]))
            sheets.append(str(path))
        if not sheets:
            return {}

        parsed = None
        for attempt in range(VERIFY_ATTEMPTS):
            try:
                raw = ai.verify(question, sheets)
            except AIServiceError as exc:
                logger.warning("Verification failed, results stay unverified: {}", exc)
                return None
            parsed = parse_verdicts(raw, len(sheets))
            if parsed is not None:
                break
            logger.warning("Unusable verification reply (attempt {}/{})", attempt + 1, VERIFY_ATTEMPTS)
        if parsed is None:
            return None

    result: dict[str, Verdict] = {}
    for verdict in parsed:
        cand, times = sent[verdict.candidate - 1]
        if verdict.match:
            verdict = replace(verdict, timestamp=_confirmed_time(verdict, cand, times))
        result[cand["id"]] = verdict
    return result
