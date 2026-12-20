"""Deterministic sanity checks for predicted [begin, end] year intervals."""

from chronoagent.parser import (
    _ERA_MARKER,
    explicit_era_range,
    is_bce_era,
    open_bound,
    parse_date,
    printed_ce_bounds,
    printing_years,
    reversed_era_range,
    unfinished_year_range,
)
from chronoagent.template import extract_template_and_anchors, split_event_clause

_OTHER_DATE_TOKENS = {"#", "before", "after", "earlier", "later"}


def validate_bounds(
    text: str,
    begin: int,
    end: int,
    *,
    context: dict[str, list[int]] | None = None,
    creator: dict[str, object] | None = None,
) -> str | None:
    """Check if [begin, end] is consistent with the date text, period, and artist lifespan.

    Returns None when valid, or a short error message to feed back to the LLM.
    """
    # 1. Basic ordering and placeholder checks.
    if begin > end:
        return "The beginning year must be less than or equal to the ending year."
    if begin == end == 0:
        return "The interval 0–0 is a missing-date placeholder."
    if end > 2030:
        return "The ending year cannot be in the future."
    if reversed_era_range(text):
        return "The stated era endpoints are in reverse chronological order."

    # 2. Artist lifespan and historical period checks.
    has_event = split_event_clause(text) is not None
    if creator:
        birth, death = creator.get("birth"), creator.get("death")
        if type(birth) is int and end < birth - 5:
            return f"The ending year {end} precedes the creator's birth ({birth})."
        if type(death) is int and not has_event and not open_bound(text, allow_approx=True) and begin > death + 50:
            return f"The beginning year {begin} is over 50 years after the creator's death ({death})."

    if context and not has_event:
        for field, span in context.items():
            if len(span) == 2 and (end < span[0] - 50 or begin > span[1] + 50):
                return f"The interval [{begin}, {end}] is disjoint from the stated {field} span {span[0]} to {span[1]}."

    # 3. Open-ended dates ('before 1929', 'after 1773', '1920-').
    if constraint := open_bound(text):
        direction, year = constraint
        if direction == "before" and end > year:
            return f"The ending year must be at or before {year}."
        if direction == "after" and begin < year:
            return f"The beginning year must be at or after {year}."
        return None
    if (start := unfinished_year_range(text)) is not None and end < start:
        return f"The unfinished range starts at {start}; ending year must be at or after {start}."

    # 4. Printing / explicit CE year overlap checks.
    if printed := printing_years(text):
        lo, hi = min(printed.original, printed.printing), max(printed.original, printed.printing)
        if end < lo - 25 or begin > hi + 25:
            return f"The interval must relate to the stated years {lo} to {hi}."
    if printed_ce := printed_ce_bounds(text):
        first, last = printed_ce
        if end < first or begin > last:
            return f"The interval must overlap the printed CE dates {first} to {last}."

    # 5. BCE / CE sign checks (negative = BCE, positive = CE).
    eras = {is_bce_era(match[1]) for match in _ERA_MARKER.finditer(text)}
    if (
        len(eras) == 2
        and (explicit := explicit_era_range(text))
        and explicit[0] < 0 < explicit[1]
        and not (begin < 0 < end)
    ):
        return "The range starts in BCE and ends in CE. Use a negative beginning and a positive ending."
    if eras == {True} and (end > 0 or (end == 0 and begin < -100)):
        return "The date explicitly uses BCE. Both years must be negative."
    if eras == {False} and (begin < 0 or (begin == 0 and end > 100)):
        return "The date explicitly uses CE or AD. Both years must be positive."
    if not eras and (lit := parse_date(text)) and lit[0] >= 1000 and begin <= 0:
        return "The date refers to a modern CE year; beginning year must be positive."

    # 6. Single century or single decade overlap checks.
    pattern, anchors = extract_template_and_anchors(text)
    if len(anchors) == 1:
        tokens = set(pattern)
        is_single_century = (pattern.count("#CENT") + pattern.count("#CENT_S")) == 1 and not (tokens & (_OTHER_DATE_TOKENS | {"#DEC"}))
        if is_single_century:
            century_start, century_end = anchors[0], anchors[0] + 100
            if end < century_start or begin > century_end:
                return f"The stated century spans {century_start} to {century_end}; your interval must overlap it."

        is_single_decade = pattern.count("#DEC") == 1 and not (tokens & (_OTHER_DATE_TOKENS | {"#CENT", "#CENT_S"}))
        if is_single_decade:
            decade_lo, decade_hi = anchors[0] - 25, anchors[0] + 35
            if end < decade_lo or begin > decade_hi:
                return f"The stated decade centers near {anchors[0]}s; interval must overlap {decade_lo} to {decade_hi}."

    return None
