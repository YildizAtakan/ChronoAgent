"""Rule induction from past museum records (zero LLM calls).

Given a date like 'ca. 1760', this module:
1. Turns it into a pattern + numbers: ('circa', '#'), anchors=(1760,)
2. Finds past records with the same pattern (Department -> Museum -> Pooled).
3. Learns the offset rule (e.g. begin = a[0] - 5, end = a[0] + 5).
4. Accepts the rule only if its 95% Wilson lower confidence bound >= min_lcb (default 0.50).
"""

import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from heapq import nsmallest
from statistics import median

from chronoagent.data.benchmark import expression_key
from chronoagent.data.records import Record
from chronoagent.parser import open_bound, parse_date
from chronoagent.template import (
    alt_templates,
    canonicalize_text,
    extract_template_and_anchors,
    is_plain_literal_clause,
    split_compound_span,
    split_event_clause,
    strip_epistemic_hedge,
    strip_non_event_parens,
    strip_prefix_qualifier,
    strip_secondary_clause,
)
from chronoagent.validator import validate_bounds

__all__ = [
    "ConventionInducer",
    "InducedConvention",
    "canonicalize_text",
    "extract_template_and_anchors",
    "wilson_lower",
]

DEFAULT_Z = 1.645          # z-score for 95% one-sided confidence
DEFAULT_SPREAD = 5         # tolerance window (W5 = within 5 years)
DEFAULT_NEIGHBORS = 24     # max nearest distinct-anchor peers to inspect
EXACT_WEIGHT = 0.30        # small tie-breaker bonus for exact year matches
_LOCAL_SCOPES = frozenset({"department", "museum"})
_POOLED_SCOPES = frozenset({"pooled"})


def wilson_lower(k: float, n: int, z: float = DEFAULT_Z) -> float:
    """Conservative confidence score for k successes out of n trials (Wilson lower bound).

    Penalizes small sample sizes: e.g. 2/2 -> 0.43 (too few), 4/4 -> 0.60 (passes 0.50).
    """
    if n <= 0:
        return 0.0
    if k < 0 or k > n or z < 0.0:
        raise ValueError("wilson_lower requires 0 <= k <= n and z >= 0")
    p = k / n
    z2 = z * z
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (p + z2 / (2.0 * n) - margin) / (1.0 + z2 / n))


@dataclass(frozen=True)
class InducedConvention:
    bounds: tuple[int, int]
    agreement: float
    lcb: float
    peer_count: int
    scope: str
    begin_rule: str
    end_rule: str
    examples: list[Record]


_RawItem = tuple[tuple[int, ...], str, Record]
_YearCounts = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class AnchorPeer:
    """Summary of all records sharing one exact anchor value (e.g. all 'ca. 1750' records)."""

    anchors: tuple[int, ...]
    rep: Record            # representative record (most common [begin, end])
    keys: frozenset[str]
    oids: frozenset[str]
    begins: _YearCounts    # (begin_year, count) distribution
    ends: _YearCounts      # (end_year, count) distribution
    count: int


@dataclass(frozen=True, slots=True)
class _EventEntry:
    head_bounds: tuple[int, int]
    tail_bounds: tuple[int, int] | None
    key: str
    record: Record


@dataclass(frozen=True, slots=True)
class _RuleScore:
    lcb: float
    exact_rate: float
    agreement: float
    value: int
    rule: str
    penalty: int

    def sort_key(self) -> tuple[float, float, int]:
        return (self.lcb + EXACT_WEIGHT * self.exact_rate, self.exact_rate, self.penalty)


@dataclass(frozen=True, slots=True)
class _Config:
    min_lcb: float = 0.50
    z: float = DEFAULT_Z
    max_spread: int = DEFAULT_SPREAD
    max_neighbors: int = DEFAULT_NEIGHBORS
    scopes: frozenset[str] | None = None
    layers: frozenset[str] | None = None


def _anchor_distance(peer_anchors: tuple[int, ...], target_anchors: tuple[int, ...]) -> int:
    """How close two dates' numbers are (for 2-year ranges, also prefers similar span lengths)."""
    if len(target_anchors) == 1:
        return abs(peer_anchors[0] - target_anchors[0])
    if len(target_anchors) == 2:
        span_diff = abs((peer_anchors[1] - peer_anchors[0]) - (target_anchors[1] - target_anchors[0]))
        return abs(peer_anchors[0] - target_anchors[0]) + abs(peer_anchors[1] - target_anchors[1]) + 2 * span_diff
    return sum(abs(a - b) for a, b in zip(peer_anchors, target_anchors, strict=True))


class ConventionInducer:
    """Learns museum date-offset rules and event policies from catalog memory."""

    def __init__(
        self,
        records: list[Record],
        *,
        same_museum: bool = True,
        preindexed: list[tuple[Record, tuple[str, ...], tuple[int, ...], str]] | None = None,
    ) -> None:
        self.same_museum = same_museum

        # Buckets grouped from most specific to most general: dept+culture -> dept -> museum -> pooled.
        raw_dc: defaultdict[tuple[str, str, str, tuple[str, ...]], list[_RawItem]] = defaultdict(list)
        raw_dept: defaultdict[tuple[str, str, tuple[str, ...]], list[_RawItem]] = defaultdict(list)
        raw_mus: defaultdict[tuple[str, tuple[str, ...]], list[_RawItem]] = defaultdict(list)
        raw_pool: defaultdict[tuple[str, ...], list[_RawItem]] = defaultdict(list)

        # Event verb buckets (e.g. 'printed', 'cast', 'designed') at dept / museum / pooled scopes.
        self._ev_dept: defaultdict[tuple[str, str, str], list[_EventEntry]] = defaultdict(list)
        self._ev_mus: defaultdict[tuple[str, str], list[_EventEntry]] = defaultdict(list)
        self._ev_pool: defaultdict[str, list[_EventEntry]] = defaultdict(list)

        items = (
            preindexed
            if preindexed is not None
            else [(r, *extract_template_and_anchors(r.date_text), expression_key(r.date_text)) for r in records]
        )
        for rec, pattern, anchors, rec_key in items:
            if anchors:
                item = (anchors, rec_key, rec)
                raw_pool[pattern].append(item)
                raw_mus[(rec.museum, pattern)].append(item)
                if rec.department:
                    raw_dept[(rec.museum, rec.department, pattern)].append(item)
                    if rec.culture:
                        raw_dc[(rec.museum, rec.department, rec.culture, pattern)].append(item)
            self._index_event_record(rec, rec_key)

        self._by_dept_cul = {k: self._compact_bucket(v) for k, v in raw_dc.items()}
        self._by_dept = {k: self._compact_bucket(v) for k, v in raw_dept.items()}
        self._by_museum = {k: self._compact_bucket(v) for k, v in raw_mus.items()}
        self._by_template = {k: self._compact_bucket(v) for k, v in raw_pool.items()}

    @staticmethod
    def _compact_bucket(bucket: list[_RawItem]) -> list[AnchorPeer]:
        """Group duplicate anchors (e.g. 50 records of 'ca. 1750') into one AnchorPeer each."""
        by_anchor: dict[tuple[int, ...], list[_RawItem]] = defaultdict(list)
        for item in bucket:
            by_anchor[item[0]].append(item)

        peers: list[AnchorPeer] = []
        for anc, group in by_anchor.items():
            if len(group) == 1:
                _, key0, rec0 = group[0]
                peers.append(
                    AnchorPeer(
                        anchors=anc,
                        rep=rec0,
                        keys=frozenset((key0,)),
                        oids=frozenset((rec0.object_id,)),
                        begins=((rec0.begin, 1),),
                        ends=((rec0.end, 1),),
                        count=1,
                    )
                )
                continue

            pair_counts = Counter((rec.begin, rec.end) for _, _, rec in group)
            modal_bounds = min(pair_counts, key=lambda b: (-pair_counts[b], b))
            rep = min((rec for _, _, rec in group if (rec.begin, rec.end) == modal_bounds), key=lambda r: r.object_id)
            peers.append(
                AnchorPeer(
                    anchors=anc,
                    rep=rep,
                    keys=frozenset(key for _, key, _ in group),
                    oids=frozenset(rec.object_id for _, _, rec in group),
                    begins=tuple(Counter(rec.begin for _, _, rec in group).items()),
                    ends=tuple(Counter(rec.end for _, _, rec in group).items()),
                    count=len(group),
                )
            )

        if peers and len(peers[0].anchors) in {1, 2}:
            peers.sort(key=lambda p: (p.anchors, p.rep.object_id))
        return peers

    def _index_event_record(self, rec: Record, rec_key: str) -> None:
        """Index records with production verbs like '1885, printed 1920'."""
        split = split_event_clause(rec.date_text)
        if not split:
            return
        head, verb, tail = split
        head_bounds = parse_date(head)
        if head_bounds is None:
            return
        entry = _EventEntry(head_bounds, parse_date(tail), rec_key, rec)
        self._ev_pool[verb].append(entry)
        self._ev_mus[(rec.museum, verb)].append(entry)
        if rec.department:
            self._ev_dept[(rec.museum, rec.department, verb)].append(entry)

    @staticmethod
    def _event_matches(entry: _EventEntry, max_spread: int) -> tuple[bool, bool, bool]:
        """Check whether a record followed the primary date, full span, or secondary date."""
        bh, bt, rec = entry.head_bounds, entry.tail_bounds, entry.record
        primary = abs(rec.begin - bh[0]) <= max_spread and abs(rec.end - bh[1]) <= max_spread
        span = bt is not None and abs(rec.begin - bh[0]) <= max_spread and abs(rec.end - bt[1]) <= max_spread
        secondary = bt is not None and abs(rec.begin - bt[0]) <= max_spread and abs(rec.end - bt[1]) <= max_spread
        return (primary, span, secondary)

    def museum_buckets(self, museum: str) -> list[tuple[tuple[str, ...], list[AnchorPeer]]]:
        return [(pat, bucket) for (mus, pat), bucket in self._by_museum.items() if mus == museum]

    def museum_events(self, museum: str, *, max_spread: int = DEFAULT_SPREAD) -> list[tuple[str, list[tuple[bool, bool, bool]]]]:
        return [
            (verb, [self._event_matches(entry, max_spread) for entry in rows])
            for (mus, verb), rows in sorted(self._ev_mus.items())
            if mus == museum
        ]

    def _induce_layers(self, target: Record, cfg: _Config) -> InducedConvention | None:
        """Try 5 layers in order: direct template -> gloss -> event -> compound -> hedge."""
        layers = cfg.layers
        text = target.date_text

        # Layer 1: Direct template match (e.g. 'ca. 1760' -> ('circa', '#')).
        if layers is None or "direct" in layers:
            hit = self._induce_direct(target, cfg)
            if hit is not None:
                # If only a few direct peers exist, check if a learned event policy is stronger.
                if hit.peer_count <= 5 and (layers is None or "event" in layers):
                    ev = self._induce_event_policy(target, cfg)
                    if ev is not None and ev.lcb > hit.lcb:
                        return ev
                return hit

        # Layer 2: Strip parenthetical notes or secondary glosses (e.g. '1760 (dated)').
        if layers is None or "gloss" in layers:
            skeleton = strip_non_event_parens(text) or strip_secondary_clause(text)
            if (hit := self._induce_skeleton(target, skeleton, "gloss", cfg)) is not None:
                return hit

        # Layer 3: Production-event policy (e.g. '1885, printed 1920' -> primary/span/secondary).
        if (layers is None or "event" in layers) and (hit := self._induce_event_policy(target, cfg)) is not None:
            return hit

        # Layer 4: Compound range (e.g. 'late 1600s or early 1700s' -> [left.begin, right.end]).
        if (layers is None or "compound" in layers) and (hit := self._induce_compound(target, cfg)) is not None:
            return hit

        # Layer 5: Strip hedges like 'probably 1760' or 'dated 1760'.
        if layers is None or "hedge" in layers:
            skeleton = strip_epistemic_hedge(text) or strip_prefix_qualifier(text)
            if (hit := self._induce_skeleton(target, skeleton, "hedge", cfg)) is not None:
                return hit

        return None

    def induce(
        self,
        target: Record,
        *,
        min_lcb: float = 0.50,
        z: float = DEFAULT_Z,
        max_spread: int = DEFAULT_SPREAD,
        max_neighbors: int = DEFAULT_NEIGHBORS,
        scopes: frozenset[str] | None = None,
        layers: frozenset[str] | None = None,
    ) -> InducedConvention | None:
        """Induce [begin, end] if Wilson LCB >= min_lcb (always trying local museum before pooled)."""
        cfg = _Config(min_lcb, z, max_spread, max_neighbors, scopes, layers)
        if not self.same_museum and scopes is None:
            if local := self._induce_layers(target, replace(cfg, scopes=_LOCAL_SCOPES)):
                return local
            return self._induce_layers(target, replace(cfg, scopes=_POOLED_SCOPES))
        return self._induce_layers(target, cfg)

    def soft_prior(
        self,
        target: Record,
        *,
        min_peers: int = 3,
        min_agreement: float = 0.40,
    ) -> InducedConvention | None:
        """Find the best sub-threshold convention to pass to the LLM as a hint."""
        scope_groups = (("department", "museum"),) if self.same_museum else (("department", "museum"), ("pooled",))
        for group in scope_groups:
            candidates: list[InducedConvention] = []
            for scope in group:
                cand = self._induce_layers(target, _Config(min_lcb=0.0, scopes=frozenset({scope})))
                if cand is not None and cand.peer_count >= min_peers and cand.agreement >= min_agreement:
                    candidates.append(cand)
            if candidates:
                return max(candidates, key=lambda c: (c.lcb, c.agreement, c.peer_count))
        return None

    def _scopes(
        self,
        target: Record,
        key: object,
        by_dept: dict,
        by_mus: dict,
        by_pool: dict,
        allowed: frozenset[str] | None = None,
    ) -> list[tuple[str, list]]:
        """Return enabled (scope_name, bucket) pairs in local-first order: Dept -> Museum -> Pooled."""
        tiers = (
            ("department", bool(target.department), by_dept.get((target.museum, target.department, key), [])),
            ("museum", True, by_mus.get((target.museum, key), [])),
            ("pooled", not self.same_museum, by_pool.get(key, [])),
        )
        return [(name, bucket) for name, enabled, bucket in tiers if enabled and (allowed is None or name in allowed)]

    def _score_bucket(
        self,
        target: Record,
        anchors: tuple[int, ...],
        target_key: str,
        bucket: list[AnchorPeer],
        scope_name: str,
        cfg: _Config,
    ) -> InducedConvention | None:
        """Find nearest distinct-anchor peers in one bucket and fit begin/end offset rules."""
        if len(bucket) < 2:
            return None

        n_anc = len(anchors)
        window = bucket
        # Fast path: binary-search nearby anchors when a bucket has hundreds of entries.
        if n_anc in {1, 2} and len(bucket) > (48 if n_anc == 1 else 384):
            pos = bisect_left(bucket, anchors[0], key=lambda p: p.anchors[0])
            half = cfg.max_neighbors + 4 if n_anc == 1 else 192
            window = bucket[max(0, pos - half) : min(len(bucket), pos + half)]

        ranked: list[tuple[int, str, AnchorPeer]] = []
        for peer in window:
            if len(peer.anchors) != n_anc or peer.anchors == anchors:
                continue
            if target_key in peer.keys or (target.object_id and target.object_id in peer.oids):
                continue
            ranked.append((_anchor_distance(peer.anchors, anchors), peer.rep.object_id, peer))

        if len(ranked) < 2:
            return None

        nearest = nsmallest(cfg.max_neighbors, ranked, key=lambda item: (item[0], item[1]))
        peers = [peer for _, _, peer in nearest]

        begin_lcb, begin_rate, begin_val, begin_rule = self.best_endpoint(
            peers, anchors, is_begin=True, max_spread=cfg.max_spread, z=cfg.z
        )
        end_lcb, end_rate, end_val, end_rule = self.best_endpoint(
            peers, anchors, is_begin=False, max_spread=cfg.max_spread, z=cfg.z
        )
        lcb = min(begin_lcb, end_lcb)
        if lcb >= cfg.min_lcb and validate_bounds(target.date_text, begin_val, end_val) is None:
            return InducedConvention(
                bounds=(begin_val, end_val),
                agreement=min(begin_rate, end_rate),
                lcb=lcb,
                peer_count=len(peers),
                scope=scope_name,
                begin_rule=begin_rule,
                end_rule=end_rule,
                examples=[p.rep for p in peers[:4]],
            )
        return None

    def _induce_direct(self, target: Record, cfg: _Config) -> InducedConvention | None:
        """Match the exact date template (or safe alias) across Dept -> Museum -> Pooled."""
        pattern, anchors = extract_template_and_anchors(target.date_text)
        if not anchors:
            return None
        target_key = expression_key(target.date_text)

        for cand_pattern in (pattern, *alt_templates(pattern)):
            small_dept_hit: InducedConvention | None = None
            scopes = self._scopes(target, cand_pattern, self._by_dept, self._by_museum, self._by_template, cfg.scopes)
            for scope_name, bucket in scopes:
                hit = self._score_bucket(target, anchors, target_key, bucket, scope_name, cfg)

                # Try finer department+culture bucket if it gives a higher Wilson LCB.
                if scope_name == "department" and target.culture:
                    culture_bucket = self._by_dept_cul.get((target.museum, target.department, target.culture, cand_pattern), [])
                    already_perfect = hit is not None and hit.agreement >= 1.0 and len(culture_bucket) <= hit.peer_count
                    if 2 <= len(culture_bucket) < len(bucket) and not already_perfect:
                        culture_hit = self._score_bucket(target, anchors, target_key, culture_bucket, "dept_culture", cfg)
                        if culture_hit is not None and (hit is None or culture_hit.lcb > hit.lcb):
                            hit = culture_hit

                # If a department bucket is tiny (<= 5 peers), check whether museum-wide is much stronger.
                if scope_name == "department" and hit is not None and hit.peer_count <= 5:
                    small_dept_hit = hit
                    continue
                if scope_name == "museum" and small_dept_hit is not None:
                    if hit is not None and hit.lcb > small_dept_hit.lcb + 0.10:
                        return hit
                    return small_dept_hit
                if hit is not None:
                    return hit

            if small_dept_hit is not None:
                return small_dept_hit
        return None

    def _induce_skeleton(self, target: Record, skeleton: str | None, tag: str, cfg: _Config) -> InducedConvention | None:
        """Induce from a stripped simpler version of the date string (gloss or hedge)."""
        if not skeleton:
            return None
        sub = self._induce_direct(replace(target, date_text=skeleton), cfg)
        if sub is not None and validate_bounds(target.date_text, *sub.bounds) is None:
            return replace(sub, scope=f"{tag}:{sub.scope}")
        if cfg.min_lcb <= 0.80 and is_plain_literal_clause(skeleton):
            lit = parse_date(skeleton)
            if lit is not None and validate_bounds(target.date_text, *lit) is None:
                return InducedConvention(lit, 1.0, 0.80, 0, f"{tag}:literal", "lit_b", "lit_e", [])
        return None

    def _resolve_clause(
        self,
        target: Record,
        text: str,
        cfg: _Config,
        *,
        allow_compound: bool = True,
    ) -> tuple[InducedConvention | None, tuple[int, int] | None]:
        """Resolve one sub-clause via direct/gloss/hedge/compound induction, or plain literal parse."""
        sub_rec = replace(target, date_text=text)
        gloss = strip_non_event_parens(text) or strip_secondary_clause(text)
        raw_hedge = strip_epistemic_hedge(text) or strip_prefix_qualifier(text)
        hedge = None if (not raw_hedge or open_bound(raw_hedge, allow_approx=True)) else raw_hedge

        sub = (
            self._induce_direct(sub_rec, cfg)
            or self._induce_skeleton(sub_rec, gloss, "gloss", cfg)
            or self._induce_skeleton(sub_rec, hedge, "hedge", cfg)
            or (self._induce_compound(sub_rec, cfg) if allow_compound else None)
        )
        if sub is not None:
            return sub, sub.bounds
        literal = parse_date(text) if is_plain_literal_clause(text) else None
        return None, literal

    def _induce_compound(self, target: Record, cfg: _Config) -> InducedConvention | None:
        """Resolve two-part ranges like 'late 1600s or early 1700s' -> [left.begin, right.end]."""
        pair = split_compound_span(target.date_text)
        if not pair:
            return None
        left_conv, left_bounds = self._resolve_clause(target, pair[0], cfg, allow_compound=False)
        right_conv, right_bounds = self._resolve_clause(target, pair[1], cfg, allow_compound=False)
        if not (left_bounds and right_bounds) or (left_conv is None and right_conv is None):
            return None
        if left_bounds[0] > right_bounds[0] or left_bounds[1] > right_bounds[1]:
            return None

        lcb = min(left_conv.lcb if left_conv else 1.0, right_conv.lcb if right_conv else 1.0)
        if lcb < cfg.min_lcb or validate_bounds(target.date_text, left_bounds[0], right_bounds[1]) is not None:
            return None

        agreement = min(left_conv.agreement if left_conv else 1.0, right_conv.agreement if right_conv else 1.0)
        peer_count = min(left_conv.peer_count if left_conv else 999, right_conv.peer_count if right_conv else 999)
        examples = (left_conv.examples[:2] if left_conv else []) + (right_conv.examples[:2] if right_conv else [])
        return InducedConvention((left_bounds[0], right_bounds[1]), agreement, lcb, peer_count, "compound", "left_b", "right_e", examples)

    def _find_event_policy(
        self, target: Record, verb: str, cfg: _Config
    ) -> tuple[str, str, int, int, float, list[Record]] | None:
        """Learn whether a museum indexes verb clauses (e.g. 'printed') by primary, span, or secondary date."""
        target_key = expression_key(target.date_text)
        for scope_name, rows in self._scopes(target, verb, self._ev_dept, self._ev_mus, self._ev_pool, cfg.scopes):
            peers = [
                entry
                for entry in rows
                if entry.key != target_key and (not target.object_id or entry.record.object_id != target.object_id)
            ]
            if len(peers) < 3:
                continue
            flags = [self._event_matches(entry, cfg.max_spread) for entry in peers]
            mode_counts = (
                ("primary", sum(f[0] for f in flags)),
                ("span", sum(f[1] for f in flags)),
                ("secondary", sum(f[2] for f in flags)),
            )
            mode, k_best = max(mode_counts, key=lambda item: item[1])
            pol_lcb = wilson_lower(k_best, len(peers), cfg.z)
            if pol_lcb >= cfg.min_lcb:
                return scope_name, mode, k_best, len(peers), pol_lcb, [e.record for e in peers[:4]]
        return None

    def _induce_event_policy(self, target: Record, cfg: _Config) -> InducedConvention | None:
        """Apply the museum's learned verb policy to 'head, verb tail' dates."""
        split = split_event_clause(target.date_text)
        if not split:
            return None
        head, verb, tail = split
        found = self._find_event_policy(target, verb, cfg)
        if found is None:
            return None

        scope_name, mode, k_best, n, pol_lcb, examples = found
        tag = f"event:{verb}:{mode}:{scope_name}"

        if mode in {"primary", "secondary"}:
            sub, lit = self._resolve_clause(target, head if mode == "primary" else tail, cfg)
            if sub is not None:
                joint = min(sub.lcb, pol_lcb)
                if joint >= cfg.min_lcb and validate_bounds(target.date_text, *sub.bounds) is None:
                    return InducedConvention(
                        sub.bounds, min(sub.agreement, k_best / n), joint, n, tag, sub.begin_rule, sub.end_rule, examples
                    )
            elif lit is not None and validate_bounds(target.date_text, *lit) is None:
                return InducedConvention(lit, k_best / n, pol_lcb, n, tag, f"{mode}_lit_b", f"{mode}_lit_e", examples)
        elif mode == "span":
            r1, b1 = self._resolve_clause(target, head, cfg)
            r2, b2 = self._resolve_clause(target, tail, cfg)
            joint = min(pol_lcb, r1.lcb if r1 else 1.0, r2.lcb if r2 else 1.0)
            if b1 and b2 and joint >= cfg.min_lcb:
                bounds = (min(b1[0], b2[0]), max(b1[1], b2[1]))
                if validate_bounds(target.date_text, *bounds) is None:
                    agreement = min(k_best / n, r1.agreement if r1 else 1.0, r2.agreement if r2 else 1.0)
                    return InducedConvention(bounds, agreement, joint, n, tag, "span_head_b", "span_tail_e", examples)
        return None

    @staticmethod
    def _candidate_offsets(deltas: list[int]) -> list[int]:
        """Try the two most natural offsets: the median and the most common (mode)."""
        counts = Counter(deltas)
        mode = min(counts, key=lambda c: (-counts[c], abs(c), c))
        return sorted({round(median(deltas)), mode}, key=lambda x: (abs(x), x))

    @staticmethod
    def _score_rule(
        peers: list[AnchorPeer],
        dists: list[_YearCounts],
        preds: list[int],
        penalty: int,
        value: int,
        rule: str,
        max_spread: int,
        z: float,
    ) -> _RuleScore:
        """Score one candidate offset rule across all peers (each distinct anchor has equal weight)."""
        k_w5 = 0.0
        k_exact = 0.0
        for peer, dist, pred in zip(peers, dists, preds, strict=True):
            w5_hits = sum(cnt for year, cnt in dist if abs(year - pred) <= max_spread)
            exact_hits = sum(cnt for year, cnt in dist if year == pred)
            k_w5 += w5_hits / peer.count
            k_exact += exact_hits / peer.count

        n = len(peers)
        return _RuleScore(
            lcb=wilson_lower(min(float(n), k_w5), n, z),
            exact_rate=k_exact / n,
            agreement=min(1.0, k_w5 / n),
            value=value,
            rule=rule,
            penalty=penalty,
        )

    @staticmethod
    def best_endpoint(
        peers: list[AnchorPeer],
        target_anchors: tuple[int, ...],
        *,
        is_begin: bool,
        max_spread: int = DEFAULT_SPREAD,
        z: float = DEFAULT_Z,
    ) -> tuple[float, float, int, str]:
        """Pick the best 'anchor[i] + offset' rule for either begin or end year."""
        vals = [p.rep.begin if is_begin else p.rep.end for p in peers]
        dists = [p.begins if is_begin else p.ends for p in peers]
        best: _RuleScore | None = None

        for idx, anchor in enumerate(target_anchors):
            deltas = [v - p.anchors[idx] for v, p in zip(vals, peers, strict=True)]
            for offset in ConventionInducer._candidate_offsets(deltas):
                preds = [p.anchors[idx] + offset for p in peers]
                cand = ConventionInducer._score_rule(
                    peers, dists, preds, -abs(offset), anchor + offset, f"a[{idx}]{offset:+d}", max_spread, z
                )
                if best is None or cand.sort_key() > best.sort_key():
                    best = cand

        assert best is not None
        return best.lcb, best.agreement, best.value, best.rule
