"""Deterministic museum date expression parser.

Handles explicit years, year ranges, decades, centuries, century parts,
BCE/CE era markers, Hijri/CE printed dates, open bounds (before/after),
and printing-date pairs. Returns literal bounds without guessing institutional
conventions.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from chronoagent.template import DASHES as _DASHES
from chronoagent.template import MONTHS, ORDINAL_WORDS

_ERA = r"(?:b\.?\s*c\.?\s*(?:e\.?)?|c\.?\s*e\.?|a\.?\s*d\.?)"
_CIRCA = r"(?:c\.|ca\.|(?:c|ca|circa|about|around)\s+)"

_YEAR = re.compile(
    rf"(?P<circa>{_CIRCA})?\s*(?P<pre_era>{_ERA}\s+)?(?P<first>[1-9]\d{{0,3}})"
    rf"(?:(?:\s*-\s*|\s+to\s+)(?P<last>[1-9]\d{{0,3}}|0\d?))?\s*(?P<era>{_ERA})?",
    re.IGNORECASE,
)
_DECADE = re.compile(
    rf"(?P<circa>{_CIRCA})?\s*(?:(?P<part>early|mid|late)[-\s]+)?([1-9]\d{{1,2}}0)s\s*({_ERA})?",
    re.IGNORECASE,
)
_DECADE_RANGE = re.compile(
    rf"(?P<circa>{_CIRCA})?\s*(?P<first>[1-9]\d{{1,2}}0)s(?:\s*-\s*|\s+to\s+)(?P<last>[1-9]\d{{1,2}}0|\d0)s\s*(?P<era>{_ERA})?",
    re.IGNORECASE,
)
_CENTURY = re.compile(rf"(?P<circa>{_CIRCA})?\s*([1-9]\d?)(?:st|nd|rd|th)\s+century\s*({_ERA})?", re.IGNORECASE)
_CENTURY_RANGE = re.compile(
    rf"(?P<circa>{_CIRCA})?\s*(?P<first>[1-9]\d?)(?:st|nd|rd|th)(?:\s*-\s*|\s+to\s+)(?P<last>[1-9]\d?)(?:st|nd|rd|th)\s+centur(?:y|ies)\s*(?P<era>{_ERA})?",
    re.IGNORECASE,
)
_ERA_VALUE = r"(?:[1-9]\d?(?:st|nd|rd|th)\s+century|[1-9]\d{0,2}(?:,\d{3}){1,2}|[1-9]\d{0,4})"
_ERA_ENDPOINT = rf"(?:{_ERA_VALUE}\s*{_ERA}|{_ERA}\s*{_ERA_VALUE})"
_ERA_RANGE = re.compile(
    rf"(?P<first>{_ERA_ENDPOINT})(?:\s*-\s*|\s+to\s+)(?P<last>{_ERA_ENDPOINT})",
    re.IGNORECASE,
)
_ERA_MARKER = re.compile(rf"(?<![a-z])({_ERA})(?![a-z])", re.IGNORECASE)
_OPEN_BOUND = re.compile(r"(before|after)\s+(.+)", re.IGNORECASE)
_INCLUSIVE_OPEN = re.compile(
    r"(?:in\s+or\s+(?P<prefix>before|after)\s+(?P<following>.+)|"
    r"(?P<preceding>.+)\s+or\s+(?P<suffix>before|earlier|after|later))",
    re.IGNORECASE,
)
_HIJRI_YEARS = r"[1-9]\d{0,4}(?:\s*-\s*\d{1,5})?"
_HIJRI_ERA = r"a\.?\s*h\.?"
_PRINTED_CE = re.compile(
    rf"(?:(?:dated|probably|possibly|circa|c\.|ca\.)\s+)*"
    rf"(?:{_HIJRI_ERA}\s*{_HIJRI_YEARS}|{_HIJRI_YEARS}\s*{_HIJRI_ERA})"
    rf"\s*(?P<sep>[/\(])\s*(?P<begin>[1-9]\d{{0,3}})"
    rf"(?:\s*-\s*(?P<end>\d{{1,4}}))?\s*(?:c\.?\s*e\.?|a\.?\s*d\.?)\s*(?P<close>\))?",
    re.IGNORECASE,
)
_PRINTING_YEARS = re.compile(
    rf"(?P<orig_circa>{_CIRCA})?(?P<original>[1-9]\d{{3}})"
    rf"(?:\s*(?P<sep>[,;])\s*|\s*(?P<paren>\())printed\s+"
    rf"(?P<print_circa>{_CIRCA})?(?P<printing>[1-9]\d{{3}})(?(paren)\))",
    re.IGNORECASE,
)
_ORDINAL_NUMBER = {word: number for number, word in enumerate(ORDINAL_WORDS, 1)}
_ERA_CENTURY_RE = re.compile(r"([1-9]\d?)(?:st|nd|rd|th)\s+century", re.IGNORECASE)
_ERA_YEAR_RE = re.compile(r"[1-9]\d{0,2}(?:,\d{3}){1,2}|[1-9]\d{0,4}")
_UNFINISHED_RANGE_RE = re.compile(r"([1-9]\d{3})\s*-")
_CENTURY_FRACTIONS: dict[str, tuple[float, float]] = {
    "early": (0.0, 0.33), "mid": (0.33, 0.67), "late": (0.67, 1.0),
    "early to mid": (0.0, 0.5), "early/mid": (0.0, 0.5), "early-mid": (0.0, 0.5),
    "mid to late": (0.5, 1.0), "mid- to late": (0.5, 1.0), "mid/late": (0.5, 1.0), "mid-late": (0.5, 1.0),
    "first half": (0.0, 0.5), "1st half": (0.0, 0.5),
    "second half": (0.5, 1.0), "2nd half": (0.5, 1.0), "last half": (0.5, 1.0),
    "first quarter": (0.0, 0.25), "1st quarter": (0.0, 0.25),
    "second quarter": (0.25, 0.5), "2nd quarter": (0.25, 0.5),
    "third quarter": (0.5, 0.75), "3rd quarter": (0.5, 0.75),
    "fourth quarter": (0.75, 1.0), "4th quarter": (0.75, 1.0), "last quarter": (0.75, 1.0),
    "first third": (0.0, 1 / 3), "1st third": (0.0, 1 / 3),
    "second third": (1 / 3, 2 / 3), "2nd third": (1 / 3, 2 / 3), "middle third": (1 / 3, 2 / 3),
    "third third": (2 / 3, 1.0), "3rd third": (2 / 3, 1.0), "last third": (2 / 3, 1.0),
}
_CENTURY_PART = re.compile(
    rf"(?P<circa>{_CIRCA})?\s*(?P<part>early(?:\s+to\s+|[-/])mid|mid-?(?:\s+to\s+|[-/])late|early|mid|late|"
    rf"(?:first|second|last|1st|2nd)\s+half|"
    rf"(?:first|second|third|fourth|last|1st|2nd|3rd|4th)\s+quarter|"
    rf"(?:first|second|middle|third|last|1st|2nd|3rd)\s+third)"
    rf"(?:\s+of)?(?:\s+the)?[-\s]+(?P<number>[1-9]\d?(?:st|nd|rd|th)|{'|'.join(ORDINAL_WORDS)})"
    rf"\s+century\s*(?P<era>{_ERA})?",
    re.IGNORECASE,
)
_MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
_MONTH_YEAR = re.compile(
    rf"(?:{_MONTH_PATTERN})\.?\s+(?:[0-9]{{1,2}}\s*,\s*)?(?P<year>[1-9]\d{{3}})"
    rf"|[0-9]{{1,2}}\s+(?:{_MONTH_PATTERN})\.?(?:\s*,\s*|\s+)(?P<year2>[1-9]\d{{3}})"
    rf"|(?:[1-9]|1[0-2])(?:st|nd|rd|th)\s+month(?:,?\s+|\s+of\s+)(?P<year3>[1-9]\d{{3}})"
    rf"|(?:spring|summer|autumn|fall|winter)\s+(?P<year4>[1-9]\d{{3}})"
    rf"|(?:0?[1-9]|1[0-2])/(?P<year5>[1-9]\d{{3}})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PrintingYears:
    original: int
    printing: int


def is_bce_era(era: str) -> bool:
    return era.lower().startswith("b")


def _century_bounds(number: int, bce: bool) -> tuple[int, int]:
    return (-number * 100, -(number - 1) * 100) if bce else ((number - 1) * 100, number * 100)


def _expand_year_bounds(first_s: str, last_s: str | None, bce: bool) -> tuple[int, int] | None:
    first = int(first_s)
    if not last_s:
        year = -first if bce else first
        return year, year
    if not bce and len(last_s) < len(first_s):
        last = int(first_s[: len(first_s) - len(last_s)] + last_s)
        if last < first:
            last += 10 ** len(last_s)
    else:
        last = int(last_s)
    begin, end = (-first, -last) if bce else (first, last)
    return (begin, end) if begin <= end else None


def _year_match_bce(match: re.Match[str]) -> bool | None:
    """Return BCE flag for a _YEAR match, or None if prefix and suffix eras conflict."""
    pre, post = match["pre_era"], match["era"]
    if pre and post and is_bce_era(pre.strip()) != is_bce_era(post.strip()):
        return None
    era = (post or pre or "").strip()
    return bool(era and is_bce_era(era))


def _parse_era_endpoint(text: str) -> tuple[int, int] | None:
    cleaned = text.strip().translate(_DASHES).strip("[]").strip()
    era_match = _ERA_MARKER.search(cleaned)
    if not era_match:
        return None
    bce = is_bce_era(era_match[1])
    value = _ERA_MARKER.sub("", cleaned).strip()
    if match := _ERA_CENTURY_RE.fullmatch(value):
        return _century_bounds(int(match[1]), bce)
    if _ERA_YEAR_RE.fullmatch(value):
        year = int(value.replace(",", ""))
        return (-year, -year) if bce else (year, year)
    return None


def explicit_era_range(text: str) -> tuple[int, int] | None:
    """Parse a closed range where both endpoints carry explicit BCE/CE eras."""
    match = _ERA_RANGE.fullmatch(text.strip().translate(_DASHES))
    if not match:
        return None
    first = _parse_era_endpoint(match["first"])
    last = _parse_era_endpoint(match["last"])
    if not first or not last:
        return None
    begin, end = first[0], last[1]
    return (begin, end) if begin <= end else None


def reversed_era_range(text: str) -> bool:
    """Return True if explicit era endpoints are written in reverse chronological order."""
    match = _ERA_RANGE.fullmatch(text.strip().translate(_DASHES))
    if not match:
        return False
    first = _parse_era_endpoint(match["first"])
    last = _parse_era_endpoint(match["last"])
    return bool(first and last and first[0] > last[1])


def is_numeric_era_range(text: str) -> bool:
    return explicit_era_range(text) is not None and "century" not in text.casefold()


def unfinished_year_range(text: str) -> int | None:
    match = _UNFINISHED_RANGE_RE.fullmatch(text.strip().translate(_DASHES))
    return int(match[1]) if match else None


def printed_ce_bounds(text: str) -> tuple[int, int] | None:
    """Extract explicit CE/AD year bounds printed alongside a Hijri (A.H.) date."""
    match = _PRINTED_CE.fullmatch(text.strip().translate(_DASHES))
    if not match or (match["sep"] == "(") != bool(match["close"]):
        return None
    return _expand_year_bounds(match["begin"], match["end"], bce=False)


def printing_years(text: str) -> PrintingYears | None:
    """Extract (original, printing) years from expressions like '1930, printed 1955'."""
    match = _PRINTING_YEARS.fullmatch(text.strip().translate(_DASHES))
    if not match:
        return None
    return PrintingYears(original=int(match["original"]), printing=int(match["printing"]))


def open_bound(text: str, *, allow_approx: bool = False) -> tuple[str, int] | None:
    """Extract a single explicit limit from 'before YEAR' / 'after YEAR' expressions."""
    cleaned = text.strip()
    if match := _OPEN_BOUND.fullmatch(cleaned):
        direction, year_text = match.groups()
    elif match := _INCLUSIVE_OPEN.fullmatch(cleaned):
        word = (match["prefix"] or match["suffix"]).lower()
        direction = "before" if word in {"before", "earlier"} else "after"
        year_text = match["following"] or match["preceding"]
    else:
        return None
    year = _YEAR.fullmatch(year_text.strip().translate(_DASHES))
    if not year or (not allow_approx and (year["circa"] or year["last"])):
        return None
    bce = _year_match_bce(year)
    if bce is None:
        return None
    bounds = _expand_year_bounds(year["first"], year["last"], bce)
    if bounds is None:
        return None
    d = direction.lower()
    return d, (bounds[1] if d == "before" else bounds[0])


@lru_cache(maxsize=65536)
def parse_date(text: str) -> tuple[int, int] | None:
    """Return literal (begin, end) bounds for unambiguous date expressions, else None."""
    cleaned = text.strip().translate(_DASHES).strip("[]").strip()
    if not cleaned:
        return None
    if bounds := explicit_era_range(cleaned):
        return bounds
    if bounds := printed_ce_bounds(cleaned):
        return bounds
    if match := _YEAR.fullmatch(cleaned):
        bce = _year_match_bce(match)
        return None if bce is None else _expand_year_bounds(match["first"], match["last"], bce)
    if match := _DECADE.fullmatch(cleaned):
        decade = int(match[3])
        if decade % 100 == 0:
            return None
        d_lo, d_hi = (-decade - 9, -decade) if (match[4] and is_bce_era(match[4])) else (decade, decade + 9)
        if part := (match["part"] or "").lower():
            f_lo, f_hi = _CENTURY_FRACTIONS[part]
            return round(d_lo + (d_hi - d_lo) * f_lo), round(d_lo + (d_hi - d_lo) * f_hi)
        return d_lo, d_hi
    if match := _DECADE_RANGE.fullmatch(cleaned):
        bce = bool(match["era"] and is_bce_era(match["era"]))
        first, last_s = int(match["first"]), match["last"]
        if first % 100 == 0 or (len(last_s) >= 3 and int(last_s) % 100 == 0):
            return None
        if not bce and len(last_s) == 2:
            last = (first // 100) * 100 + int(last_s)
            if last < first:
                last += 100
        else:
            last = int(last_s)
        begin, end = (-first - 9, -last) if bce else (first, last + 9)
        return (begin, end) if begin <= end else None
    if match := _CENTURY.fullmatch(cleaned):
        return _century_bounds(int(match[2]), bool(match[3] and is_bce_era(match[3])))
    if match := _CENTURY_RANGE.fullmatch(cleaned):
        bce = bool(match["era"] and is_bce_era(match["era"]))
        b0, _ = _century_bounds(int(match["first"]), bce)
        _, e1 = _century_bounds(int(match["last"]), bce)
        return (b0, e1) if b0 <= e1 else None
    if match := _CENTURY_PART.fullmatch(cleaned):
        raw_num = match["number"].lower()
        num = _ORDINAL_NUMBER[raw_num] if raw_num in _ORDINAL_NUMBER else int(re.sub(r"\D+", "", raw_num))
        start, end = _century_bounds(num, bool(match["era"] and is_bce_era(match["era"])))
        part = re.sub(r"\s+", " ", match["part"].lower())
        lo, hi = _CENTURY_FRACTIONS[part]
        span = end - start
        return round(start + span * lo), round(start + span * hi)
    if match := _MONTH_YEAR.fullmatch(cleaned):
        year = int(match["year"] or match["year2"] or match["year3"] or match["year4"] or match["year5"])
        return year, year
    return None
