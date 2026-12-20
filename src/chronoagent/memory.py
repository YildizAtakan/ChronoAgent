"""Museum catalog memory: retrieves similar example dates and wraps the rule inducer."""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from heapq import nsmallest

from chronoagent.data.benchmark import expression_key
from chronoagent.data.records import Record
from chronoagent.induction import ConventionInducer, InducedConvention
from chronoagent.template import (
    TRAILING_Q,
    alt_templates,
    extract_template_and_anchors,
    split_compound_span,
    split_event_clause,
    strip_epistemic_hedge,
    strip_non_event_parens,
    strip_prefix_qualifier,
    strip_secondary_clause,
)

_TOKEN = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)


@lru_cache(maxsize=65536)
def _token_sets(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return (all_tokens, word_only_tokens) for quick similarity scoring."""
    tokens = frozenset(_TOKEN.findall(text.casefold()))
    words = frozenset(t for t in tokens if not t.isdecimal())
    return tokens, words


@dataclass(frozen=True, slots=True)
class _IndexedRecord:
    record: Record
    pattern: tuple[str, ...]
    anchors: tuple[int, ...]
    tokens: frozenset[str]
    words: frozenset[str]
    key: str


class ConventionMemory:
    """Stores past museum records to (1) induce rules and (2) retrieve similar examples."""

    def __init__(self, records: list[Record], *, same_museum: bool = True) -> None:
        self.records = list(records)
        self.same_museum = same_museum
        self._indexed: list[_IndexedRecord] = []
        self._by_museum: dict[str, list[_IndexedRecord]] = defaultdict(list)
        self._by_museum_pattern: dict[tuple[str, tuple[str, ...]], list[_IndexedRecord]] = defaultdict(list)
        self._by_pattern: dict[tuple[str, ...], list[_IndexedRecord]] = defaultdict(list)

        # Empirical [p10, p90] year spans for periods, dynasties, and reigns.
        raw_ctx_museum: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
        raw_ctx_pooled: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

        for rec in self.records:
            pattern, anchors = extract_template_and_anchors(rec.date_text)
            tokens, words = _token_sets(rec.date_text)
            key = expression_key(rec.date_text)
            item = _IndexedRecord(rec, pattern, anchors, tokens, words, key)

            self._indexed.append(item)
            self._by_museum[rec.museum].append(item)
            self._by_museum_pattern[(rec.museum, pattern)].append(item)
            self._by_pattern[pattern].append(item)

            for field in ("period", "dynasty", "reign"):
                value = getattr(rec, field)
                if value:
                    raw_ctx_museum[(rec.museum, field, value)].append((rec.begin, rec.end))
                    raw_ctx_pooled[(field, value)].append((rec.begin, rec.end))

        self._ctx_museum = {k: self._percentile_span(v) for k, v in raw_ctx_museum.items() if len(v) >= 3}
        self._ctx_pooled = {k: self._percentile_span(v) for k, v in raw_ctx_pooled.items() if len(v) >= 3}
        self.inducer = ConventionInducer(
            self.records,
            same_museum=same_museum,
            preindexed=[(it.record, it.pattern, it.anchors, it.key) for it in self._indexed],
        )

    def induce(self, record: Record, *, min_lcb: float = 0.50) -> InducedConvention | None:
        """Induce [begin, end] directly if confidence (95% Wilson LCB) >= min_lcb."""
        return self.inducer.induce(record, min_lcb=min_lcb)

    def soft_prior(self, record: Record) -> InducedConvention | None:
        """Return the best lower-confidence rule as a hint for the LLM."""
        return self.inducer.soft_prior(record)

    @staticmethod
    def _percentile_span(rows: list[tuple[int, int]]) -> list[int]:
        """Compute robust [10th percentile begin, 90th percentile end] span."""
        begins = sorted(b for b, _ in rows)
        ends = sorted(e for _, e in rows)
        return [begins[len(begins) // 10], ends[(9 * len(ends)) // 10]]

    def context_prior(self, record: Record) -> dict[str, list[int]]:
        """Look up empirical [begin, end] spans for this record's period, dynasty, or reign."""
        found: dict[str, list[int]] = {}
        for field in ("period", "dynasty", "reign"):
            val = getattr(record, field, "").strip()
            if not val:
                continue
            span = self._ctx_museum.get((record.museum, field, val))
            if span is None and not self.same_museum:
                span = self._ctx_pooled.get((field, val))
            if span is not None:
                found[field] = list(span)
        return found

    @staticmethod
    def _has_enough_distinct(items: list[_IndexedRecord], record_id: str, target_key: str, limit: int) -> bool:
        keys: set[str] = set()
        for item in items:
            if (record_id and item.record.object_id == record_id) or item.key == target_key:
                continue
            keys.add(item.key)
            if len(keys) >= limit:
                return True
        return False

    @staticmethod
    def _related_patterns(date_text: str, target_pattern: tuple[str, ...]) -> frozenset[tuple[str, ...]]:
        """Collect simplified sub-clause patterns to widen example search when needed."""
        clauses = [
            c
            for c in (
                strip_non_event_parens(date_text),
                strip_secondary_clause(date_text),
                strip_epistemic_hedge(date_text),
                strip_prefix_qualifier(date_text),
            )
            if c
        ]
        if event := split_event_clause(date_text):
            clauses.append(event[0])
        if pair := split_compound_span(date_text):
            clauses.extend(pair)

        patterns = {extract_template_and_anchors(c)[0] for c in clauses}
        patterns.update(alt_templates(target_pattern))
        unquoted = TRAILING_Q.sub("", date_text).strip()
        if unquoted and unquoted != date_text:
            patterns.add(extract_template_and_anchors(unquoted)[0])
        if "circa" in target_pattern:
            patterns.add(tuple(t for t in target_pattern if t != "circa"))
        patterns.discard(target_pattern)
        return frozenset(p for p in patterns if p)

    def _candidate_pool(
        self,
        record: Record,
        target_pattern: tuple[str, ...],
        related_patterns: frozenset[tuple[str, ...]],
        target_key: str,
        limit: int,
    ) -> list[_IndexedRecord]:
        """Pick the smallest local-first bucket that has at least `limit` distinct examples."""
        # Try same-museum exact pattern, then same-museum related patterns.
        pools = [self._by_museum_pattern.get((record.museum, target_pattern), [])]
        if related_patterns:
            extra = [it for pat in related_patterns for it in self._by_museum_pattern.get((record.museum, pat), [])]
            pools.append([*pools[0], *extra])

        # If cross-museum pooling is allowed, try pooled exact and related patterns.
        if not self.same_museum:
            pooled = self._by_pattern.get(target_pattern, [])
            pools.append(pooled)
            if related_patterns:
                extra = [it for pat in related_patterns for it in self._by_pattern.get(pat, [])]
                pools.append([*pooled, *extra])

        for pool in pools:
            if self._has_enough_distinct(pool, record.object_id, target_key, limit):
                return pool
        return self._by_museum.get(record.museum, []) if self.same_museum else self._indexed

    def lookup(self, record: Record, limit: int = 4) -> list[Record]:
        """Return up to `limit` most similar distinct examples from museum memory."""
        if limit <= 0:
            return []

        target_pat, target_anc = extract_template_and_anchors(record.date_text)
        related_pats = self._related_patterns(record.date_text, target_pat)
        target_tokens, target_words = _token_sets(record.date_text)
        target_key = expression_key(record.date_text)
        pool = self._candidate_pool(record, target_pat, related_pats, target_key, limit)

        # Keep the single best-ranked record per distinct date expression.
        best_by_key: dict[str, tuple[tuple, Record]] = {}
        for item in pool:
            cand = item.record
            if (record.object_id and cand.object_id == record.object_id) or item.key == target_key:
                continue

            pattern_tier = 0 if item.pattern == target_pat else (1 if item.pattern in related_pats else 2)

            if target_tokens.isdisjoint(item.tokens):
                shared_words, jaccard = 0, 0.0
            else:
                inter = len(target_tokens & item.tokens)
                shared_words = len(target_words & item.words)
                union = len(target_tokens) + len(item.tokens) - inter
                jaccard = inter / union if union else 0.0

            same_dept = bool(record.department and record.department == cand.department)
            period_matches = (
                int(bool(record.period and record.period == cand.period))
                + int(bool(record.dynasty and record.dynasty == cand.dynasty))
                + int(bool(record.reign and record.reign == cand.reign))
            )
            context_matches = (
                int(bool(record.culture and record.culture == cand.culture)) + period_matches + int(same_dept)
            )

            anchor_dist = (
                sum(abs(a - b) for a, b in zip(target_anc, item.anchors, strict=True))
                if target_anc and len(item.anchors) == len(target_anc)
                else 999_999
            )
            scope_rank = (-period_matches, not same_dept) if not target_anc else (not same_dept, -period_matches)

            rank_key = (
                pattern_tier,
                cand.museum != record.museum,
                *scope_rank,
                -context_matches,
                -shared_words,
                -jaccard,
                anchor_dist,
                cand.object_id,
            )
            prev = best_by_key.get(item.key)
            if prev is None or rank_key < prev[0]:
                best_by_key[item.key] = (rank_key, cand)

        return [cand for _, cand in nsmallest(limit, best_by_key.values(), key=lambda pair: pair[0])]
