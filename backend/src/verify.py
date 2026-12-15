"""Parsing the vision model's verification verdicts."""

import json
import re
from dataclasses import dataclass

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


@dataclass
class Verdict:
    candidate: int
    match: bool
    timestamp: float | None
    explanation: str


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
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
