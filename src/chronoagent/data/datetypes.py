"""Heuristic typing of free-text date expressions.

Used to stratify the test set and to report results per expression type. It is a
deterministic approximation, not ground truth, so the agent's planner does not use it.
"""

from __future__ import annotations

import re

# Ordered by priority: the first matching type wins.
EXPR_TYPES = (
    "regnal_or_calendar",
    "open_ended",
    "named_period",
    "century_part",
    "decade",
    "circa",
    "range",
    "exact",
    "other",
)

_TRIVIAL = re.compile(r"\d{3,4}(\s*[-–]\s*\d{2,4})?")

_PATTERNS = {
    "regnal_or_calendar": re.compile(
        # Era names count only with a year number ("Meiji 3"); "Meiji period" is a named period.
        r"\ba\.?\s?h\.?(?![a-z])|hijr|regnal|\breign\b|mark and period|"
        r"\b(meiji|taish[oō]|sh[oō]wa|heisei|kan'?ei)\s+\d",
        re.IGNORECASE,
    ),
    "open_ended": re.compile(
        r"\b(before|after|or later|or earlier|not before|not after|until|by|prior to|post|ante)\b", re.IGNORECASE
    ),
    # "1700s" denotes a century, so it is typed with the other century expressions.
    "century_part": re.compile(r"centur|millenni|\b\d{1,2}(st|nd|rd|th)\b|\b\d{1,2}00s\b", re.IGNORECASE),
    "decade": re.compile(r"\b\d{2,4}s\b"),
    "circa": re.compile(r"(?<![a-z])(ca\.|c\.|circa|about|approx|around)|\?", re.IGNORECASE),
    "range": re.compile(
        r"\d{1,4}\s*(b\.?\s?c\.?(e\.?)?|bce|c\.?e\.?|a\.?d\.?)?\s*(-|–|—|/|\bto\b|\bor\b|\band\b)\s*\d{1,4}", re.IGNORECASE
    ),
    "exact": re.compile(r"\d{3,4}|\b\d{1,4}\s*(b\.?\s?c\.?(e\.?)?|bce|c\.?e\.?|a\.?d\.?)(?![a-z])", re.IGNORECASE),
}


_NO_INFO = re.compile(r"unknown|undated|not dated|\bn\.?\s?d\.?(?![a-z])|invalid|no date|uncertain", re.IGNORECASE)


def is_date_placeholder(date_text: str) -> bool:
    """Recognize a standalone placeholder while preserving any accompanying evidence."""
    text = " ".join(date_text.strip().casefold().split()).removesuffix(".").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    text = text.removesuffix(".")
    if text in {"date unknown", "date uncertain", "unknown date", "uncertain date"}:
        return True
    return bool(_NO_INFO.fullmatch(text))


def is_no_info(date_text: str) -> bool:
    """Placeholders such as 'n.d.' or 'undated' that carry no date information of their own."""
    s = date_text.strip()
    return bool(_NO_INFO.search(s)) and not re.search(r"\d|centur", s, re.IGNORECASE)


def is_trivial(date_text: str) -> bool:
    """A plain year or plain year range, e.g. '1853' or '1853-56'."""
    return _TRIVIAL.fullmatch(date_text.strip()) is not None


def expr_type(date_text: str) -> str:
    s = date_text.strip()
    if _PATTERNS["regnal_or_calendar"].search(s):
        return "regnal_or_calendar"
    if _PATTERNS["open_ended"].search(s):
        return "open_ended"
    if not re.search(r"\d", s):
        return "named_period" if re.search(r"[A-Za-z]{3,}", s) else "other"
    for name in ("century_part", "decade", "circa", "range", "exact"):
        if _PATTERNS[name].search(s):
            return name
    return "other"
