"""Typed-slot template abstraction and structural clause decomposition.

Decouples a shared typed template interface tau(s) and signed anchor vector a(s)
from institution-specific affine implementations:
  - #CENT   : century ordinals ('18th century' -> 1700, '4th century BCE' -> -400)
  - #CENT_S : century plurals ('1700s' -> 1700), kept disjoint from decades
  - #DEC    : decade plurals ('1760s' -> 1760)
  - #MONTH / #SEASON : calendar slots so equivalent date formats share one template
  - strip_non_event_parens : Tier-2 gloss skeleton (e.g. '1700s (Regency period)')
  - split_event_clause     : production-event decomposition ('X, printed Y', 'X, cast Y')
"""

import re
from functools import lru_cache

DASHES = str.maketrans("–—−‐‑‒", "------")
_NUM = re.compile(r"\d+(?:,\d{3})*")
_PAT_TOK = re.compile(r"[^\W\d_]+|\d+(?:,\d{3})*|[^\w\s]", re.UNICODE)
ORDINAL_WORDS = {
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th",
    "sixth": "6th", "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th",
    "eleventh": "11th", "twelfth": "12th", "thirteenth": "13th", "fourteenth": "14th",
    "fifteenth": "15th", "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
    "nineteenth": "19th", "twentieth": "20th", "twenty-first": "21st",
}
_ORD_RE = re.compile(r"\b(" + "|".join(ORDINAL_WORDS) + r")\b", re.IGNORECASE)
MONTHS = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_SEASONS = frozenset({"spring", "summer", "autumn", "fall", "winter"})

_PAREN_RE = re.compile(r"\s*\(([^()]*)\)")
_HEDGE_PREFIX_RE = re.compile(r"^(?:probably|possibly|perhaps|likely)\s+", re.IGNORECASE)
_QUALIFIER_PREFIX_RE = re.compile(
    r"^(?:originally\s+published|original\s+(?:model|wax|plaster|clay|terracotta|negative)|"
    r"thermoluminescence\s+date|radiocarbon\s+date|carbon-14\s+date|"
    r"published|dated|model|printed|designed|composed|conceived|executed)\s*[:\s]\s*(.+)$",
    re.IGNORECASE,
)
_SECONDARY_CLAUSE_RE = re.compile(
    r"^(?P<head>.+?)(?:[,;]|\s+)\s*(?:with\s+.*?\b(?:alterations?|additions?|modifications?|restorations?)\b"
    r"|after\s+.*?\b(?:original|model|prototype|design|composition)\b"
    r"|in\s+(?:the\s+)?(?:style\s+)+of\b).*$",
    re.IGNORECASE,
)
_EVENT_IN_PAREN = re.compile(
    r"\b(?:printed|reprinted|published|reissued|cast|before|after|later|earlier|negative|edition|model|\d{4})\b|\?",
    re.IGNORECASE,
)
_EVENT_SPLIT = re.compile(
    r"^(?P<head>.+?)\s*(?P<delim>[,;]\s*|\(\s*|\s+)(?P<verb>printed|reprinted|published|reissued|cast)\b(?P<tail>.*)$",
    re.IGNORECASE,
)
_PLAIN_LITERAL_RE = re.compile(
    r"(?:[a-z]+\s+\d{1,2},?\s+)?\d{1,4}(?:\s*[-–]\s*\d{1,4})?(?:\s*(?:b\.?c\.?e?\.?|c\.?e\.?|a\.?d\.?))?",
    re.IGNORECASE,
)
_MULTI_WS_RE = re.compile(r"\s{2,}")
_AH_WORD_RE = re.compile(r"\bah\b")
TRAILING_Q = re.compile(r"\s*(?:\(\s*\?\s*\)|\?)\s*$")
_CANON_SUBS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?<![a-z])(?:b\.?\s*c\.?\s*(?:e\.?)?|av\.?\s*j\.?-?c\.?|v\.?\s*chr\.?|m\.?\s*ö\.?)(?![a-z])"), " bce ", ""),
    (re.compile(r"(?<![a-z])(?:a\.?\s*d\.?|c\.?\s*e\.?|ap\.?\s*j\.?-?c\.?|n\.?\s*chr\.?|m\.?\s*s\.?)(?![a-z])"), " ce ", ""),
    (re.compile(r"(?<![a-z])a\.?\s*h\.?(?![a-z])"), " ah ", "h"),
    (re.compile(r"\bah\s+(\d+(?:\s*-\s*\d+)?)"), r"\1 ah", "ah"),
    (re.compile(r"\bah\s*\(\s*([^()]*\bce\b[^()]*)\)"), r"ah / \1", "ah"),
    (re.compile(r"\bce\s+(\d+(?:\s*-\s*\d+)?)"), r"\1 ce", "ce"),
    (re.compile(r"\b(?:ca\.|c\.|about|around)\s*"), "circa ", ""),
    (re.compile(r"\b(?:ca?|vers|env\.|environ|um|etwa|hacia|yaklaşık)\s+(?=\d)"), "circa ", ""),
    (re.compile(r"\b(?:début|debut|anfang)\s+(?:du\s+)?(?=\d)"), "early ", ""),
    (re.compile(r"\b(?:milieu|mitte)\s+(?:du\s+)?(?=\d)"), "mid ", "mi"),
    (re.compile(r"\b(?:ende|fin(?:\s+du)?)\s+(?=\d)"), "late ", ""),
    (re.compile(r"\b(?:avant|vor)\s+(?=\d)"), "before ", ""),
    (re.compile(r"\b(?:après|apres|nach)\s+(?=\d)"), "after ", ""),
    (re.compile(r"\b(?:centuries|siècles?|siecles?|jahrhunderte?|jh\.|secolo|siglo|yüzyıl|yuzyil|yy\.)"), "century", ""),
    (re.compile(r"\b([1-9]\d?)(?:e|ème|eme|er|ère|\.)\s+(?=century\b)"), r"\1th ", "century"),
    (re.compile(r"(\d)'s\b"), r"\1s", "'"),
    (re.compile(r"\b(early|mid|late)\s*-\s*(?=\d|to\b)"), r"\1 ", "-"),
    (re.compile(r"\b(early|mid)\s*(?:/|to|or|-)\s*(mid|late)\b"), r"\1 \2", ""),
    (re.compile(r"\b(half|quarter|third)\s+of\s+(?:the\s+)?(?=\d+(?:st|nd|rd|th)\s+centur)"), r"\1 ", "of"),
    (re.compile(r"\(\s*\?\s*\)"), "?", "?"),
)


def canonicalize_text(text: str) -> str:
    """Normalize purely typographic and cross-lingual aliases while preserving semantic qualifiers."""
    s = text.strip().translate(DASHES).replace("[", " ").replace("]", " ").casefold()
    s = _ORD_RE.sub(lambda m: ORDINAL_WORDS[m[1].lower()], s)
    for rx, repl, hint in _CANON_SUBS:
        if not hint or hint in s:
            s = rx.sub(repl, s)
    return _MULTI_WS_RE.sub(" ", s).strip()


_FRACTION_WORDS = frozenset({"half", "quarter", "third"})
_CENTURY_CONNECTORS = frozenset({"-", "/", "to", "or", "and", "early", "mid", "late", "circa", "st", "nd", "rd", "th", "last"}) | _FRACTION_WORDS


def _is_century_ordinal(toks: list[str], start: int) -> bool:
    """Return True if the ordinal ending before `start` modifies 'century'/'centuries'."""
    if start < len(toks) and toks[start] in _FRACTION_WORDS:
        return False
    for tok in toks[start:]:
        if tok in {"century", "centuries"}:
            return True
        if tok.isdecimal() or tok in _CENTURY_CONNECTORS:
            continue
        return False
    return False


def _next_era(toks: list[str], start: int) -> str | None:
    """Return the nearest following era token ('bce' or 'ce') within the same clause."""
    for tok in toks[start:]:
        if tok in {"bce", "ce"}:
            return tok
        if tok in {",", ";", "(", ")"}:
            return None
    return None


_COMP_SPLIT = re.compile(r"\s+(?:or|to)\s+|\s*/\s*|\s*-\s*", re.IGNORECASE)
_ERA_SUFFIX = re.compile(r"\b(bce|ce)\s*$")
_CENT_SUFFIX = re.compile(r"\b(centur(?:y|ies)(?:\s+(?:bce|ce))?)\s*$")
_ORD_HINT = re.compile(r"\b\d+(?:st|nd|rd|th)\b")


def _expand_abbreviated_year(base: int, short_text: str) -> int:
    """Expand an abbreviated range endpoint like '1793-97' -> 1797."""
    scale = 10 ** len(short_text)
    expanded = (base // scale) * scale + int(short_text)
    return expanded + scale if expanded < base else expanded


def _is_dated_month(toks: list[str], i: int) -> bool:
    """Return True if a month token at index `i` is part of a date expression."""
    if i + 1 < len(toks) and (_NUM.fullmatch(toks[i + 1]) or toks[i + 1] == "."):
        return True
    if i > 0 and _NUM.fullmatch(toks[i - 1]):
        return True
    return i + 2 < len(toks) and toks[i + 1] in {"/", "-", "or", "to"} and toks[i + 2] in MONTHS


def _is_dated_season(toks: list[str], i: int) -> bool:
    """Return True if a season token at index `i` is paired with a year or another season."""
    if i + 1 >= len(toks):
        return False
    if _NUM.fullmatch(toks[i + 1]):
        return True
    return i + 2 < len(toks) and toks[i + 1] in {"/", "-", "or", "to"} and toks[i + 2] in _SEASONS


@lru_cache(maxsize=65536)
def extract_template_and_anchors(text: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return typed structural template tau(s) and signed integer anchor vector a(s)."""
    toks = _PAT_TOK.findall(canonicalize_text(text))
    has_bce, has_ce = "bce" in toks, "ce" in toks
    all_bce = has_bce and not has_ce
    has_century = "century" in toks or "centuries" in toks
    pat: list[str] = []
    anchors: list[int] = []
    i = 0

    while i < len(toks):
        t = toks[i]

        # Ordinals: "4th month", "18th century", or plain ordinal like "1st"
        if i + 1 < len(toks) and toks[i + 1] in {"st", "nd", "rd", "th"} and t.isdecimal():
            num = int(t)
            if 1 <= num <= 12 and i + 2 < len(toks) and toks[i + 2] == "month":
                pat.append("#MONTH")
                i += 3
                continue
            if has_century and _is_century_ordinal(toks, i + 2):
                local_bce = all_bce or (_next_era(toks, i + 2) == "bce")
                pat.append("#CENT")
                anchors.append(-num * 100 if local_bce else (num - 1) * 100)
                i += 2
                continue
            pat.append(f"{t}{toks[i + 1]}")
            i += 2
            continue

        # Numbers: month/year ("03/1920"), century plural ("1700s"), decade ("1760s"), or year ("1760")
        if _NUM.fullmatch(t):
            val = int(t.replace(",", ""))
            is_month_slash = (
                not anchors
                and 1 <= val <= 12
                and i + 2 < len(toks)
                and toks[i + 1] == "/"
                and _NUM.fullmatch(toks[i + 2])
                and len(toks[i + 2]) == 4
            )
            if is_month_slash:
                pat.append("#MONTH")
                i += 1
                continue

            local_bce = all_bce or (i > 0 and toks[i - 1] == "bce") or (_next_era(toks, i + 1) == "bce")
            if not local_bce and anchors and i > 0 and toks[i - 1] in {"-", "/"} and len(t) < 4 and anchors[-1] >= 100:
                val = _expand_abbreviated_year(anchors[-1], t)

            if i + 1 < len(toks) and toks[i + 1] == "s":
                if val >= 100 and val % 100 == 0:
                    pat.append("#CENT_S")
                elif val >= 10 and val % 10 == 0:
                    pat.append("#DEC")
                else:
                    pat.append("#")
                anchors.append(-val if local_bce else val)
                i += 2
                continue

            pat.append("#")
            anchors.append(-val if local_bce else val)
        elif t in MONTHS and _is_dated_month(toks, i):
            pat.append("#MONTH")
            if i + 1 < len(toks) and toks[i + 1] == ".":
                i += 1
        elif t in _SEASONS and _is_dated_season(toks, i):
            pat.append("#SEASON")
        elif t == "ce" and not has_bce and "ah" not in toks:
            pass  # positive CE anchors already carry the + sign; avoids sparse 'ce' buckets
        else:
            pat.append(t)
        i += 1

    return tuple(pat), tuple(anchors)


_CENT_PART_WORDS = frozenset({"early", "mid", "late", "half", "quarter", "third"})


def alt_templates(pat: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """Return sign-unified (BCE-stripped) and cross-notation (#CENT <-> #CENT_S) fallback templates."""
    alts: list[tuple[str, ...]] = []
    if "bce" in pat:
        no_bce = tuple(t for t in pat if t != "bce")
        if no_bce:
            alts.append(no_bce)

    if _CENT_PART_WORDS.intersection(pat):
        if "#CENT" in pat and "century" in pat:
            # Map "early #CENT century" -> "early #CENT_S"
            mapped: list[str] = []
            for i, tok in enumerate(pat):
                if tok == "century" and i > 0 and pat[i - 1] == "#CENT":
                    continue
                mapped.append("#CENT_S" if tok == "#CENT" else tok)
            alts.append(tuple(mapped))
        elif "#CENT_S" in pat and _FRACTION_WORDS.intersection(pat):
            # Map "first half #CENT_S" -> "first half #CENT century"
            expanded: list[str] = []
            for tok in pat:
                if tok == "#CENT_S":
                    expanded.extend(("#CENT", "century"))
                else:
                    expanded.append(tok)
            alts.append(tuple(expanded))
    return tuple(alts)


def strip_non_event_parens(text: str) -> str | None:
    """Strip parenthetical glosses that contain no 4-digit year, '?', or event verb."""
    changed = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal changed
        if _EVENT_IN_PAREN.search(match.group(1)):
            return match.group(0)
        changed = True
        return ""

    out = _MULTI_WS_RE.sub(" ", _PAREN_RE.sub(_repl, text).strip())
    return out if changed and out else None


def strip_epistemic_hedge(text: str) -> str | None:
    """Strip leading epistemic hedges ('probably', 'possibly', 'perhaps', 'likely') as a fallback skeleton."""
    s = text.strip()
    if m := _HEDGE_PREFIX_RE.match(s):
        return s[m.end():].strip() or None
    return None


def strip_secondary_clause(text: str) -> str | None:
    """Strip trailing secondary reference/alteration clauses (e.g. ', with ... alterations')."""
    if m := _SECONDARY_CLAUSE_RE.match(text.strip()):
        head = m.group("head").strip(" ,;:")
        return head if head and head != text.strip() else None
    return None


def strip_prefix_qualifier(text: str) -> str | None:
    """Strip single-clause leading production qualifiers ('model ...', 'published ...', 'dated ...')."""
    s = text.strip()
    if ";" in s or split_event_clause(s):
        return None
    if m := _QUALIFIER_PREFIX_RE.match(s):
        rest = m.group(1).strip()
        return rest if rest and rest != s else None
    return None


@lru_cache(maxsize=65536)
def split_event_clause(text: str) -> tuple[str, str, str] | None:
    """Split 'X, printed Y' / 'X (reprinted Y)' / 'X, cast Y' into (head, verb, tail)."""
    match = _EVENT_SPLIT.match(text.strip())
    if not match:
        return None
    head = match.group("head").strip(" ,;:")
    delim = match.group("delim")
    if not delim.lstrip().startswith((",", ";", "(")) and not _NUM.search(head):
        return None
    verb = match.group("verb").lower()
    if verb == "reprinted":
        verb = "printed"
    tail = match.group("tail").strip(" :")
    if delim.startswith("("):
        tail = tail.rstrip(")").strip()
    return (head, verb, tail) if head and tail else None


def is_plain_literal_clause(text: str) -> bool:
    """Return True when a sub-clause is a plain year, month-day-year, or bare numeric range."""
    return bool(_PLAIN_LITERAL_RE.fullmatch(text.strip().strip("[]").strip()))


def split_compound_span(text: str) -> tuple[str, str] | None:
    """Split a binary disjunction/range ('late 1600s or early 1700s') into two sub-clauses."""
    canon = canonicalize_text(text)
    if any(c in canon for c in ",;:") or _AH_WORD_RE.search(canon):
        return None
    parts = _COMP_SPLIT.split(canon)
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(" ,;:"), parts[1].strip(" ,;:")
    if len(left) < 3 or len(right) < 3:
        return None
    if (
        "century" not in left and (m := _CENT_SUFFIX.search(right)) and _ORD_HINT.search(left)
    ) or (not _ERA_SUFFIX.search(left) and (m := _ERA_SUFFIX.search(right))):
        left = f"{left} {m.group(1)}"
    return left, right
