"""Filtering, deduplication and leakage-free memory/dev/test splits."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .datetypes import EXPR_TYPES, expr_type, is_no_info, is_trivial
from .records import Record


@dataclass
class SplitConfig:
    n_test: int = 400
    n_dev: int = 150
    min_per_type: int = 15  # so that per-type results are reportable
    seed: int = 13


@dataclass
class MuseumSplit:
    museum: str
    test: list[Record]
    dev: list[Record]
    memory: list[Record]
    stats: dict = field(default_factory=dict)


def clean(
    records: list[Record], *, keep_label_conflicts: bool = False,
) -> tuple[list[Record], Counter]:
    """Keep valid, informative, non-trivial records and drop duplicate (date text, context) pairs."""
    dropped: Counter = Counter()
    seen: set = set()
    kept = []
    for r in records:
        key: tuple[object, ...] = (*r.dedup_key(), r.begin, r.end) if keep_label_conflicts else r.dedup_key()
        if r.begin > r.end:
            dropped["begin_after_end"] += 1
        elif r.begin == 0 and r.end == 0:
            dropped["missing_label"] += 1  # 0..0 is used as a placeholder, not a real year range
        elif is_no_info(r.date_text):
            dropped["no_date_info"] += 1
        elif is_trivial(r.date_text):
            dropped["trivial"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append(r)
    return kept, dropped


def allocate(available: dict[str, int], n: int, minimum: int) -> dict[str, int]:
    """Split n across types: a floor of `minimum` each (if available), the rest proportionally."""
    if n <= 0 or not available:
        return dict.fromkeys(available, 0)
    caps = {t: min(minimum, c) for t, c in available.items()}
    if sum(caps.values()) > n:
        alloc = dict.fromkeys(available, 0)
        rem = n
        while rem > 0:
            open_types = [t for t, cap in caps.items() if alloc[t] < cap]
            if not open_types:
                break
            step = max(1, rem // len(open_types))
            for t in open_types:
                add = min(step, caps[t] - alloc[t], rem)
                alloc[t] += add
                rem -= add
        return alloc
    alloc = caps
    remaining = n - sum(alloc.values())
    spare = {t: c - alloc[t] for t, c in available.items()}
    total_spare = sum(spare.values())
    if remaining <= 0 or total_spare == 0:
        return alloc
    remaining = min(remaining, total_spare)
    quotas = {t: remaining * s / total_spare for t, s in spare.items()}
    for t, q in quotas.items():
        alloc[t] += int(q)
    # Hand out what rounding left over, largest fractional part first.
    leftover = remaining - sum(int(q) for q in quotas.values())
    for t in sorted(quotas, key=lambda t: quotas[t] - int(quotas[t]), reverse=True):
        if leftover == 0:
            break
        if alloc[t] < available[t]:
            alloc[t] += 1
            leftover -= 1
    return alloc


def _sample(pool: list[Record], n: int, minimum: int, rng: random.Random, banned: set[str]) -> list[Record]:
    """Stratified sample by expression type, one record per date string, avoiding `banned` strings."""
    by_type: dict[str, list[Record]] = defaultdict(list)
    seen_strings: set[str] = set()
    shuffled = pool[:]
    rng.shuffle(shuffled)
    for r in shuffled:
        s = r.date_text.strip().lower()
        if s in banned or s in seen_strings:
            continue
        seen_strings.add(s)
        by_type[expr_type(r.date_text)].append(r)
    alloc = allocate({t: len(v) for t, v in by_type.items()}, n, minimum)
    return [r for t in EXPR_TYPES for r in by_type.get(t, [])[: alloc.get(t, 0)]]


def split_museum(museum: str, records: list[Record], cfg: SplitConfig) -> MuseumSplit:
    kept, dropped = clean(records)
    rng = random.Random(f"{cfg.seed}-{museum}")
    test = _sample(kept, cfg.n_test, cfg.min_per_type, rng, banned=set())
    test_strings = {r.date_text.strip().lower() for r in test}
    dev = _sample(kept, cfg.n_dev, max(1, cfg.min_per_type // 3), rng, banned=test_strings)
    held_out = test_strings | {r.date_text.strip().lower() for r in dev}
    # Memory never contains a date string that appears in dev or test.
    memory = [r for r in kept if r.date_text.strip().lower() not in held_out]
    stats = {
        "loaded": len(records),
        "dropped": dict(dropped),
        "clean_unique": len(kept),
        "test": len(test),
        "dev": len(dev),
        "memory": len(memory),
        "test_types": dict(Counter(expr_type(r.date_text) for r in test)),
        "clean_types": dict(Counter(expr_type(r.date_text) for r in kept)),
    }
    return MuseumSplit(museum, test, dev, memory, stats)
