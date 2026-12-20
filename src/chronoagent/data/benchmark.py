"""Versioned source data and expression-disjoint benchmark partitions."""

import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from chronoagent.data.datetypes import expr_type
from chronoagent.data.records import Record
from chronoagent.data.splits import allocate
from chronoagent.template import DASHES as _DASHES

SOURCES = {
    "met": (
        "MetObjects.csv",
        "https://media.githubusercontent.com/media/metmuseum/openaccess/06ad104b0e601421b21996e6e474c4682a399c7e/MetObjects.csv",
        "a6f75084ef240e09ee672ca2888a1aa2e32622cd3b0127015df57a1c74ac2eeb",
    ),
    "cma": (
        "cma_data.csv",
        "https://media.githubusercontent.com/media/ClevelandMuseumArt/openaccess/6910cdf70c190faa09a7666497b78d3e4e88fca8/data.csv",
        "3ab64d1542707bfabc7faa9a8fd9d378d8402b255cec0b933b800b11cdde8b6f",
    ),
    "nga": (
        "nga_objects.csv",
        "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/3a187753c941dd153c2632cffc15d802f171e012/data/objects.csv",
        "25f24ada0d5f69fb1a3cca8728166a51fd4a81289f7af45b15d7b32115c7bd13",
    ),
}
_CIRCA = re.compile(r"(?<![a-z])(?:c\.|ca\.?\b|circa\b|around\b|approx(?:imately)?\b)")
_ERA = re.compile(r"(?<![a-z])(?:b\.?\s*c\.?\s*e?\.?|c\.?\s*e\.?|a\.?\s*d\.?)(?![a-z])")
_RANGE = re.compile(r"(?<=\d)\s+to\s+(?=\d)")
_SPACE_SYMBOLS = re.compile(r"\s*([-+±/,?])\s*")
_ABBREVIATED = re.compile(r"(?<![\d-])([1-9]\d{2,3})-(\d\d)(?!\d|.*\bbce\b)")


_SINGLE_DIGIT_END = re.compile(r"(?P<prefix>circa |about )?(?P<first>[1-9]\d{3})-(?P<last>\d)")
_NON_DECIMAL_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")


def _normalize_expression(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", text).translate(_DASHES).casefold().split())
    text = _ERA.sub(lambda m: " bce " if m[0].startswith("b") else " ce ", text)
    text = _CIRCA.sub("circa ", text)
    text = _RANGE.sub("-", text)
    text = _SPACE_SYMBOLS.sub(r"\1", text)

    def expand(match: re.Match) -> str:
        first, short = map(int, match.groups())
        last = first // 100 * 100 + short
        return f"{first}-{last + 100 if last < first else last}"

    return _ABBREVIATED.sub(expand, text)


@lru_cache(maxsize=65536)
def expression_key(text: str) -> str:
    """Group typographic aliases while preserving qualifiers and range semantics."""
    text = _normalize_expression(text)
    text = " ".join(_NON_DECIMAL_DOT.sub("", text).split())
    if short := _SINGLE_DIGIT_END.fullmatch(text):
        first = int(short["first"])
        last = first + (int(short["last"]) - first) % 10
        return f"{short['prefix'] or ''}{first}-{last}"
    return text


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class Partitions:
    dev: list[Record]
    test: list[Record]
    memory: list[Record]


def split_collections(
    collections: dict[str, list[Record]], *, n_dev: int, n_test: int, seed: int,
    development_expressions: set[str] | None = None,
) -> dict[str, Partitions]:
    grouped = {}
    for museum, records in collections.items():
        groups = defaultdict(list)
        for record in records:
            groups[expression_key(record.date_text)].append(record)
        grouped[museum] = groups

    def sample(museum: str, split: str, n: int, excluded: set[str]) -> dict[str, Record]:
        rng = random.Random(f"{seed}:{museum}:{split}")
        strata = defaultdict(list)
        groups = grouped[museum]
        for key in sorted(groups.keys() - excluded):
            representative = rng.choice(groups[key])
            strata[expr_type(representative.date_text)].append((key, representative))
        counts = {category: len(rows) for category, rows in sorted(strata.items())}
        if not counts:
            return {}
        minimum = min(12, n // len(counts))
        sizes = allocate(counts, n, minimum)
        return dict(
            item for category, size in sizes.items()
            for item in rng.sample(strata[category], size)
        )

    test_exclusions = development_expressions or set()
    test = {museum: sample(museum, "test", n_test, test_exclusions) for museum in collections}
    test_keys = set().union(*(rows.keys() for rows in test.values()))
    dev = {
        museum: sample(museum, "dev", n_dev, test_keys)
        for museum in collections
    }
    excluded = test_keys.union(*(rows.keys() for rows in dev.values()))
    return {
        museum: Partitions(
            list(dev[museum].values()),
            list(test[museum].values()),
            [record for key, rows in groups.items() if key not in excluded for record in rows],
        )
        for museum, groups in grouped.items()
    }


def strata_counts(records: list[Record]) -> dict[str, int]:
    return dict(sorted(Counter(expr_type(record.date_text) for record in records).items()))
