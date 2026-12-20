"""Property-based randomized invariant tests, standards export, and context/creator validation."""

from __future__ import annotations

import random

from chronoagent import ChronoAgent, ConventionMemory, Record, to_cidoc_crm, to_edtf, validate_bounds, wilson_lower
from chronoagent.parser import parse_date
from chronoagent.template import canonicalize_text, extract_template_and_anchors


def test_wilson_lower_mathematical_invariants():
    rng = random.Random(42)
    for _ in range(200):
        n = rng.randint(1, 500)
        k = rng.randint(0, n)
        z = rng.uniform(0.5, 3.0)
        lcb = wilson_lower(k, n, z)
        assert 0.0 <= lcb <= k / n + 1e-12
        # Monotonicity in k (higher successes -> higher or equal LCB)
        if k < n:
            assert wilson_lower(k + 1, n, z) >= lcb - 1e-12
        # Monotonicity in z (stricter confidence -> lower or equal LCB)
        assert wilson_lower(k, n, z + 0.5) <= lcb + 1e-12
        # Monotonicity in n for unanimous observations
        assert wilson_lower(n + 1, n + 1, z) >= wilson_lower(n, n, z) - 1e-12


def test_parser_template_and_validator_randomized_invariants():
    rng = random.Random(13)
    prefixes = ("", "ca. ", "c. ", "about ", "probably ")
    cent_parts = ("early", "mid", "late", "first half", "second half", "1st quarter", "last third")
    for _ in range(200):
        y1 = rng.randint(100, 1990)
        y2 = rng.randint(y1, min(2025, y1 + 80))
        bce = rng.choice((False, True))
        era = " BCE" if bce else ""
        samples = [
            f"{rng.choice(prefixes)}{y1}{era}",
            f"{rng.choice(prefixes)}{y2}-{y1} BCE" if bce else f"{rng.choice(prefixes)}{y1}-{y2}",
            f"{rng.choice(cent_parts)} {rng.randint(1, 20)}th century{era}",
            f"{(y1 // 10) * 10}s{era}",
        ]
        for text in samples:
            c1 = canonicalize_text(text)
            assert canonicalize_text(c1) == c1  # idempotent canonicalization
            pat, anc = extract_template_and_anchors(text)
            assert (pat, anc) == extract_template_and_anchors(text)  # deterministic
            if bce and anc:
                assert all(a < 0 for a in anc)
            parsed = parse_date(text)
            if parsed is not None:
                b, e = parsed
                assert b <= e
                assert validate_bounds(text, b, e) is None
                if b < e:
                    assert validate_bounds(text, e, b) is not None  # reversed rejected


def test_edtf_and_cidoc_crm_standards_export():
    assert to_edtf(1760, 1760, "1760") == "1760"
    assert to_edtf(1755, 1765, "ca. 1760") == "1755~/1765~"
    assert to_edtf(1760, 1760, "probably 1760") == "1760?"
    assert to_edtf(1755, 1765, "probably ca. 1760") == "1755%/1765%"
    assert to_edtf(-500, -400, "5th century BCE") == "-0500/-0400"
    assert to_edtf(-120000, -30000, "c. 120,000–30,000 BCE") == "Y-120000~/Y-30000~"

    crm = to_cidoc_crm(1755, 1765, "ca. 1760")
    assert crm["type"] == "crm:E52_Time-Span"
    assert crm["crm:P82a_begin_of_the_begin"] == "1755-01-01"
    assert crm["crm:P82b_end_of_the_end"] == "1765-12-31"
    assert crm["edtf"] == "1755~/1765~"


def test_validator_enforces_creator_and_context_plausibility_and_agent_revises():
    # Creator birth/death plausibility
    creator = {"birth": 1840, "death": 1926}
    assert validate_bounds("late 19th century", 1800, 1820, creator=creator) is not None
    assert validate_bounds("late 19th century", 1880, 1899, creator=creator) is None
    assert validate_bounds("late 19th century", 1990, 1999, creator=creator) is not None
    # Posthumous print/cast event is exempt from the post-death upper check
    assert validate_bounds("1890, printed 1990", 1990, 1990, creator=creator) is None

    # Explicit period/culture context plausibility
    ctx = {"culture": [1615, 1868]}
    assert validate_bounds("after 1773", 1950, 1980, context=ctx) is not None
    assert validate_bounds("after 1773", 1773, 1868, context=ctx) is None

    # End-to-end ReAct loop revises when LLM hallucinates outside explicit culture period span
    rec = Record("cma", "t1", "after 1773", 0, 0, culture="Japan, Edo period (1615–1868)")
    replies = iter([
        {"action": "predict", "begin": 1950, "end": 1980, "reason": "Wrong century."},
        {"action": "predict", "begin": 1773, "end": 1868, "reason": "Bounded by Edo period span."},
    ])
    res = ChronoAgent(lambda *_: next(replies), ConventionMemory([]), adaptive=True).predict(rec)
    assert res.status == "predicted" and (res.begin, res.end) == (1773, 1868)
    assert any(ev.get("event") == "feedback" and "culture" in str(ev.get("error")) for ev in res.trace)
