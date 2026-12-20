"""Focused unit and integration tests for ChronoAgent."""

import pytest

from chronoagent.agent import ChronoAgent
from chronoagent.data.records import Record
from chronoagent.induction import ConventionInducer
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import OllamaError
from chronoagent.parser import open_bound, parse_date, printed_ce_bounds, printing_years
from chronoagent.template import extract_template_and_anchors
from chronoagent.validator import validate_bounds


def test_parser_handles_years_ranges_decades_centuries_and_eras():
    assert parse_date("1853") == (1853, 1853)
    assert parse_date("1853–56") == (1853, 1856)
    assert parse_date("1898-02") == (1898, 1902)
    assert parse_date("1920s") == (1920, 1929)
    assert parse_date("ca. 500 BCE") == (-500, -500)
    assert parse_date("4th century BCE–2nd century CE") == (-400, 200)
    assert parse_date("late 18th century") == (1767, 1800)
    assert parse_date("A.H. 1000 / 1591–92 CE") == (1591, 1592)
    assert printed_ce_bounds("A.H. 950 (1543 CE)") == (1543, 1543)
    assert open_bound("before 1929") == ("before", 1929)
    assert open_bound("in or after 500 BCE") == ("after", -500)
    p = printing_years("1930, printed 1955")
    assert p is not None and (p.original, p.printing) == (1930, 1955)


def test_validator_enforces_ordering_eras_and_open_limits():
    assert validate_bounds("1850-1860", 1860, 1850) is not None
    assert validate_bounds("1850", 0, 0) is not None
    assert validate_bounds("before 1929", 1800, 1935) is not None
    assert validate_bounds("before 1929", 1800, 1929) is None
    assert validate_bounds("after 1900", 1890, 1950) is not None
    assert validate_bounds("after 1900", 1900, 1950) is None
    assert validate_bounds("4th century BCE–2nd century CE", -400, -200) is not None
    assert validate_bounds("4th century BCE–2nd century CE", -400, 200) is None
    assert validate_bounds("500 BCE", 490, 510) is not None
    assert validate_bounds("500 BCE", -510, -490) is None
    assert validate_bounds("A.H. 1000 / 1591 CE", 1000, 1000) is not None
    assert validate_bounds("A.H. 1000 / 1591 CE", 1591, 1591) is None


def test_memory_is_expression_disjoint_and_museum_scoped():
    target = Record("met", "t1", "ca. 1760", 0, 0, department="Arms")
    memory = ConventionMemory([
        Record("met", "t1", "ca. 1750", 1745, 1755, department="Arms"),        # same object_id -> excluded
        Record("met", "dup", "circa 1760", 1755, 1765, department="Arms"),     # same expression_key -> excluded
        Record("cma", "other", "ca. 1755", 1750, 1760, department="Arms"),     # other museum -> excluded
        Record("met", "p1", "ca. 1755", 1750, 1760, department="Arms"),        # valid peer
    ])
    hits = memory.lookup(target)
    assert [h.object_id for h in hits] == ["p1"]


def test_adaptive_circa_consensus_resolves_with_zero_llm_calls():
    target = Record("met", "t", "ca. 1760", 0, 0, department="Paintings")
    peers = [
        Record("met", f"p{i}", f"ca. {y}", y - 5, y + 5, department="Paintings")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ]

    def fail_if_called(*_args):
        raise AssertionError("LLM should not be called")

    result = ChronoAgent(fail_if_called, ConventionMemory(peers), adaptive=True).predict(target)
    assert result.status == "predicted"
    assert (result.begin, result.end) == (1755, 1765)
    assert result.trace[0]["event"] == "convention_induction"
    assert result.trace[0]["rules"] == ["a[0]-5", "a[0]+5"]


def test_adaptive_printing_consensus_resolves_with_zero_llm_calls():
    target = Record("nga", "t", "1930, printed 1955", 0, 0, department="Photographs")
    peers = [
        Record("nga", f"p{i}", f"{y}, printed {y + 20}", y, y, department="Photographs")
        for i, y in enumerate((1920, 1925, 1935, 1940), 1)
    ]

    def fail_if_called(*_args):
        raise AssertionError("LLM should not be called")

    result = ChronoAgent(fail_if_called, ConventionMemory(peers), adaptive=True).predict(target)
    assert result.status == "predicted"
    assert (result.begin, result.end) == (1930, 1930)
    assert result.trace[0]["event"] == "convention_induction"
    assert result.trace[0]["rules"] == ["a[0]+0", "a[0]+0"]


def test_unified_induction_generalizes_to_arbitrary_unseen_templates():
    """ChronoAgent induces conventions for century parts & Hijri/CE without special-case rules."""
    target = Record("met", "t", "early 18th century", 0, 0, department="Arms")
    peers = [
        Record("met", f"p{i}", f"early {c}th century", (c - 1) * 100, (c - 1) * 100 + 25, department="Arms")
        for i, c in enumerate((15, 16, 17, 19), 1)
    ]
    res = ChronoAgent(lambda *_: None, ConventionMemory(peers), adaptive=True).predict(target)
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1700, 1725)


def test_template_abstraction_handles_bce_ordinals_and_multi_century_ranges():
    from chronoagent.induction import extract_template_and_anchors

    _, a1 = extract_template_and_anchors("ca. 2323–2100 B.C.")
    assert a1 == (-2323, -2100)
    _, a2 = extract_template_and_anchors("185–72 BCE")
    assert a2 == (-185, -72)
    _, a3 = extract_template_and_anchors("late sixth century BCE")
    assert a3 == (-600,)
    _, a4 = extract_template_and_anchors("third quarter 14th–15th century")
    assert a4 == (1300, 1400)


def test_typed_slots_separate_decades_from_centuries_and_abstract_calendar():
    from chronoagent.induction import extract_template_and_anchors

    assert extract_template_and_anchors("10/1890") == (("#MONTH", "/", "#"), (1890,))
    p_cent_s, a_cent_s = extract_template_and_anchors("c. 1700s")
    p_dec, a_dec = extract_template_and_anchors("c 1760's")
    assert p_cent_s == ("circa", "#CENT_S") and a_cent_s == (1700,)
    assert p_dec == ("circa", "#DEC") and a_dec == (1760,)
    assert p_cent_s != p_dec  # centuries and decades never collide

    p_m1, a_m1 = extract_template_and_anchors("May 14, 1892")
    p_m2, a_m2 = extract_template_and_anchors("October 3, 1901")
    assert p_m1 == p_m2 == ("#MONTH", "#", ",", "#")
    assert a_m1 == (14, 1892) and a_m2 == (3, 1901)

    p_s1, _ = extract_template_and_anchors("Spring 1920")
    p_s2, _ = extract_template_and_anchors("Autumn 1935")
    assert p_s1 == p_s2 == ("#SEASON", "#")

    p_q1, _ = extract_template_and_anchors("third quarter of the 19th century")
    p_q2, _ = extract_template_and_anchors("3rd quarter 19th century")
    assert p_q1 == p_q2


def test_gloss_skeleton_and_compositional_event_policy_induction():
    # 1. Non-event parenthetical gloss ('Regency period') inherits century-s rule; event parens are NOT stripped.
    from chronoagent.template import strip_non_event_parens
    assert strip_non_event_parens("1700s (Regency period)") == "1700s"
    assert strip_non_event_parens("2006 (reprinted 2024)") is None

    # 2. Compositional event policy learns opposite policies per verb ('printed' -> primary, 'cast' -> span)
    peers = [
        *[Record("met", f"p{i}", f"{y}, printed {y + 15}", y, y, department="Photos") for i, y in enumerate((1910, 1915, 1920, 1925, 1930, 1935, 1940), 1)],
        *[Record("met", f"d{i}", f"{y}s", y, y + 9, department="Photos") for i, y in enumerate((1880, 1890, 1910, 1920, 1930, 1940, 1960), 1)],
        *[Record("met", f"c{i}", f"{y}, cast {y + 10}", y, y + 10, department="Sculpture") for i, y in enumerate((1840, 1850, 1860, 1870, 1880, 1890, 1900), 1)],
    ]
    mem = ConventionMemory(peers)
    r_print = mem.induce(Record("met", "t1", "1950s, printed 1975", 0, 0, department="Photos"))
    assert r_print is not None and r_print.bounds == (1950, 1959) and "printed:primary" in r_print.scope
    r_cast = mem.induce(Record("met", "t2", "1883–86, cast 1899", 0, 0, department="Sculpture"))
    assert r_cast is not None and r_cast.bounds == (1883, 1899) and "cast:span" in r_cast.scope


def test_soft_inductive_prior_handoff_to_llm_when_below_lcb_gate():
    # 3/4 agreement -> Wilson LCB = 0.365 < 0.50 (defers to LLM), but hands off compact convention_prior.
    peers = [
        Record("met", "p1", "ca. 1740", 1735, 1745, department="Arms"),
        Record("met", "p2", "ca. 1750", 1745, 1755, department="Arms"),
        Record("met", "p3", "ca. 1770", 1765, 1775, department="Arms"),
        Record("met", "p4", "ca. 1780", 1760, 1800, department="Arms"),  # noisy outlier lowers LCB < 0.50
    ]
    seen_payloads = []

    def spy_model(messages, _schema):
        seen_payloads.append(messages[-1]["content"])
        return {"action": "predict", "begin": 1755, "end": 1765, "reason": "Follows modal department circa prior."}

    res = ChronoAgent(spy_model, ConventionMemory(peers), adaptive=True).predict(
        Record("met", "t", "ca. 1760", 0, 0, department="Arms")
    )
    assert res.status == "predicted" and (res.begin, res.end) == (1755, 1765)
    assert any(ev.get("event") == "soft_prior" for ev in res.trace)
    assert "convention_prior" in seen_payloads[0]


def test_open_bound_uses_unified_wilson_induction_and_defers_conflicts():
    target = Record("cma", "t", "before 1929", 0, 0, department="Drawings")
    unanimous = [
        Record("cma", f"p{i}", f"before {y}", y - 10, y, department="Drawings")
        for i, y in enumerate((1910, 1915, 1920, 1925), 1)
    ]
    ok = ChronoAgent(lambda *_: None, ConventionMemory(unanimous), adaptive=True).predict(target)
    assert ok.status == "predicted" and (ok.begin, ok.end) == (1919, 1929)

    conflicting = [
        Record("cma", "p1", "before 1910", 1, 1910, department="Drawings"),
        Record("cma", "p2", "before 1915", 1, 1915, department="Drawings"),
        Record("cma", "p3", "before 1920", 1800, 1920, department="Drawings"),
        Record("cma", "p4", "before 1925", 1800, 1925, department="Drawings"),
    ]
    rev = ChronoAgent(
        lambda *_: {"action": "review", "begin": None, "end": None, "reason": "Conflicting peers."},
        ConventionMemory(conflicting),
        adaptive=True,
    ).predict(target)
    assert rev.status == "review" and rev.begin is None


def test_mode_or_median_preserves_discrete_institutional_offset():
    # Even number of peers (2 at 0, 2 at +10): median would synthesize +5; mode picks an actual curator offset.
    peers = [
        Record("met", "p1", "ca. 1700", 1700, 1700, department="Prints"),
        Record("met", "p2", "ca. 1710", 1710, 1710, department="Prints"),
        Record("met", "p3", "ca. 1720", 1720, 1720, department="Prints"),
        Record("met", "p4", "ca. 1730", 1725, 1735, department="Prints"),
    ]
    res = ConventionMemory(peers).induce(Record("met", "t", "ca. 1740", 0, 0, department="Prints"))
    assert res is not None and res.bounds == (1740, 1740)


def test_agent_plans_executes_tools_and_self_corrects_on_validation_error():
    record = Record("met", "t", "4th century BCE–2nd century CE", 0, 0)
    replies = iter([
        {"tools": ["parse_date"], "reason": "Extract literal era bounds."},
        {"action": "predict", "begin": -400, "end": -200, "reason": "Both BCE."},
        {"action": "predict", "begin": -400, "end": 200, "reason": "BCE start to CE end."},
    ])
    result = ChronoAgent(lambda *_: next(replies), ConventionMemory([])).predict(record)
    assert result.status == "predicted"
    assert (result.begin, result.end) == (-400, 200)
    events = [step["event"] for step in result.trace]
    assert events == ["plan", "tool", "validation", "feedback", "validation"]


def test_agent_escalates_to_review_when_revision_budget_exhausted():
    record = Record("met", "t", "500 BCE", 0, 0)
    bad = {"action": "predict", "begin": 495, "end": 505, "reason": "Positive years."}
    replies = iter([{"tools": ["parse_date"], "reason": "Parse."}, bad, bad, bad])
    result = ChronoAgent(lambda *_: next(replies), ConventionMemory([]), max_revisions=2).predict(record)
    assert result.status == "review"
    assert result.begin is None


def test_agent_supports_followup_tool_call_and_handles_model_errors():
    record = Record("met", "t", "late 18th century", 0, 0)
    replies = iter([
        {"tools": ["parse_date"], "reason": "Parse first."},
        {"action": "lookup_conventions", "begin": None, "end": None, "reason": "Check museum peers."},
        {"action": "predict", "begin": 1767, "end": 1800, "reason": "Confirmed by parser and peers."},
    ])
    res = ChronoAgent(lambda *_: next(replies), ConventionMemory([])).predict(record)
    assert res.status == "predicted" and (res.begin, res.end) == (1767, 1800)

    def broken(*_args):
        raise OllamaError("connection refused")

    failed = ChronoAgent(broken, ConventionMemory([]), adaptive=True).predict(record)
    assert failed.status == "failed"


def test_input_review_catches_placeholders_and_negative_revisions():
    placeholder = Record("met", "t", "undated", 0, 0)
    res = ChronoAgent(lambda *_: None, ConventionMemory([])).predict(placeholder)
    assert res.status == "review"
    with pytest.raises(ValueError):
        ChronoAgent(lambda *_: None, ConventionMemory([]), max_revisions=-1)


def test_gloss_threshold_monotonicity_and_mixed_era_century_anchors():
    ind = ConventionInducer([])
    rec = Record("met", "t", "1780 (Regency period)", 0, 0)
    assert ind.induce(rec, min_lcb=0.50) is not None
    assert ind.induce(rec, min_lcb=0.85) is None

    pat, anc = extract_template_and_anchors("4th–2nd century BCE or 1st century CE")
    assert pat == ("#CENT", "-", "#CENT", "century", "bce", "or", "#CENT", "century", "ce")
    assert anc == (-400, -200, 0)


def test_secondary_production_event_policy_and_same_museum_lookup_priority():
    peers = [
        Record("cma", f"sec-{i}", f"{y}, printed {y + 15}", y + 15, y + 15, department="Prints")
        for i, y in enumerate((1820, 1825, 1830, 1835, 1840, 1845, 1850), 1)
    ]
    ind = ConventionInducer(peers)
    out = ind.induce(Record("cma", "q", "1860–1865, printed 1882", 0, 0, department="Prints"))
    assert out is not None and out.bounds == (1882, 1882) and "secondary" in out.scope

    # Cross-museum memory must still rank same-museum peers strictly ahead of closer foreign peers
    mem = ConventionMemory(
        [
            Record("met", "m1", "ca. 1700", 1695, 1705, department="Paintings"),
            Record("cma", "c1", "ca. 1760", 1755, 1765, department="Paintings"),
        ],
        same_museum=False,
    )
    hits = mem.lookup(Record("met", "q", "ca. 1761", 0, 0, department="Paintings"), limit=2)
    assert [h.museum for h in hits] == ["met", "cma"]


def test_audit_catalogue_and_export_museum_rules():
    from chronoagent.audit import audit_catalogue, export_museum_rules

    records = [
        Record("met", f"ok-{i}", f"ca. {y}", y - 5, y + 5, department="Drawings")
        for i, y in enumerate((1710, 1720, 1730, 1740, 1750, 1760, 1770, 1780), 1)
    ] + [Record("met", "bad-1", "ca. 1790", 1600, 1900, department="Drawings")]
    ind = ConventionInducer(records, same_museum=True)

    qa = audit_catalogue(ind, records, min_lcb=0.70, min_discrepancy=25)
    assert qa["anomalies_found"] == 1
    assert qa["top_anomalies"][0]["object_id"] == "bad-1"
    assert qa["top_anomalies"][0]["induced"] == [1785, 1795]

    rules = export_museum_rules(ind, "met", min_lcb=0.60, min_anchors=5)
    assert len(rules["template_rules"]) == 1
    assert rules["template_rules"][0]["template"] == "circa #"
    assert (rules["template_rules"][0]["begin_rule"], rules["template_rules"][0]["end_rule"]) == ("a[0]-5", "a[0]+5")


def test_canonicalization_ordinals_hijri_question_and_epistemic_hedge_backoff():
    from chronoagent.evidence import date_evidence

    assert extract_template_and_anchors("mid-fifth century BCE") == (("mid", "#CENT", "century", "bce"), (-500,))
    assert extract_template_and_anchors("mid- to late twentieth century") == (("mid", "late", "#CENT", "century"), (1900,))
    assert extract_template_and_anchors("early/mid 17th century") == (("early", "mid", "#CENT", "century"), (1600,))
    assert extract_template_and_anchors("[1781]") == (("#",), (1781,))
    assert extract_template_and_anchors("A.H. 1215 / 1800 CE") == (("#", "ah", "/", "#", "ce"), (1215, 1800))
    assert extract_template_and_anchors("1790s(?)") == (("#DEC", "?"), (1790,))
    assert date_evidence("5th–early 2nd century BCE")["anchors"] == [-500, -200]

    peers = [
        Record("met", f"c{i}", f"{c}th century", (c - 1) * 100 + 1, c * 100, department="Arms")
        for i, c in enumerate((14, 15, 16, 18, 19), 1)
    ]
    mem = ConventionMemory(peers)
    out = mem.induce(Record("met", "q", "possibly 17th century", 0, 0, department="Arms"))
    assert out is not None and out.bounds == (1601, 1700) and out.scope.startswith("hedge:")
    prior = mem.soft_prior(Record("met", "q2", "probably 17th century", 0, 0, department="Arms"))
    assert prior is not None and prior.bounds == (1601, 1700)


def test_agent_injects_event_policy_context_bounds_and_rejects_future_years():
    peers = [
        Record("cma", f"pr-{i}", f"{y}, printed {y + 15}", y, y, department="Photos")
        for i, y in enumerate((1860, 1865, 1870, 1875, 1880, 1890), 1)
    ]
    seen = []

    def spy_model(messages, _schema):
        seen.append(messages[-1]["content"])
        return {"action": "predict", "begin": 1850, "end": 1855, "reason": "Follows printed primary policy."}

    rec = Record("cma", "q", "original wax ca. 1850, printed later", 0, 0, department="Photos", period="Edo period (1615–1868)")
    res = ChronoAgent(spy_model, ConventionMemory(peers), adaptive=True).predict(rec)
    assert res.status == "predicted" and (res.begin, res.end) == (1850, 1855)
    assert "context_bounds" in seen[0]
    assert validate_bounds("1920", 1920, 2900) is not None

    # Skeleton-aware retrieval ranks matching stripped-hedge peers ahead of unrelated token overlaps
    skel_mem = ConventionMemory([
        Record("met", "s1", "probably 1850", 1845, 1855, department="Arms"),
        Record("met", "s2", "18th century", 1701, 1800, department="Arms"),
    ])
    ranked = skel_mem.lookup(Record("met", "q3", "probably 17th century", 0, 0, department="Arms"), limit=2)
    assert [r.object_id for r in ranked] == ["s2", "s1"]


def test_named_period_ranking_and_ce_sign_guard():
    # Zero-anchor named period prioritizes matching dynasty/period over unrelated same-department records
    np_mem = ConventionMemory([
        Record("met", "d1", "18th century", 1700, 1799, department="Asian Art"),
        Record("met", "d2", "Ming period", 1368, 1644, department="Costume", dynasty="Ming dynasty"),
    ])
    hits = np_mem.lookup(Record("met", "qnp", "early Ming", 0, 0, department="Asian Art", dynasty="Ming dynasty"), limit=2)
    assert hits[0].object_id == "d2"
    assert validate_bounds("1850", -1850, 1850) is not None


def test_lookup_creator_injects_biographical_lifespan():
    from chronoagent.creators import CreatorIndex

    creators = CreatorIndex({"met:42": {"creator": "David Buschman", "lifespan": [1626, 1701], "source": "metadata"}})
    seen = []

    def spy_model(messages, _schema):
        seen.append(messages[-1]["content"])
        return {"action": "predict", "begin": 1657, "end": 1701, "reason": "Bounded by creator death year."}

    rec = Record("met", "42", "probably after 1657", 0, 0, department="Arms")
    res = ChronoAgent(spy_model, ConventionMemory([]), adaptive=True, creators=creators).predict(rec)
    assert res.status == "predicted" and (res.begin, res.end) == (1657, 1701)
    assert "creator_lifespan" in seen[0] and "David Buschman" in seen[0] and "[1626, 1701]" in seen[0]

    # Undated record with a known creator lifespan should reach the LLM instead of early input_review
    undated = Record("met", "42", "undated", 0, 0, department="Arms")
    res_undated = ChronoAgent(spy_model, ConventionMemory([]), adaptive=True, creators=creators).predict(undated)
    assert res_undated.status == "predicted"


def test_bce_ranges_prefix_eras_century_plurals_and_first_century_validation():
    assert parse_date("100–50 BCE") == (-100, -50)
    assert parse_date("1200–900 BCE") == (-1200, -900)
    assert parse_date("185–72 BCE") == (-185, -72)
    assert parse_date("150–40 BCE") == (-150, -40)
    assert parse_date("50–100 BCE") is None
    assert parse_date("A.D. 500") == (500, 500)
    assert parse_date("A.D. 500 BCE") is None
    assert parse_date("ca 1850") == (1850, 1850)
    assert parse_date("1700s") is None
    assert open_bound("before A.D. 500") == ("before", 500)

    for text in ("1st century BCE", "1st century CE", "late 1st century BCE", "early 1st century CE"):
        bounds = parse_date(text)
        assert bounds is not None and validate_bounds(text, *bounds) is None
    assert validate_bounds("500 BCE", -500, 10) is not None
    assert validate_bounds("500 BCE", -500, 0) is not None
    assert validate_bounds("500 CE", -10, 500) is not None
    assert validate_bounds("500 CE", 0, 500) is not None


def test_template_ordinals_mixed_era_years_and_event_parens():
    from chronoagent.template import split_event_clause

    pat, anc = extract_template_and_anchors("18th dynasty, 14th century BCE")
    assert pat == ("18th", "dynasty", ",", "#CENT", "century", "bce") and anc == (-1400,)
    assert extract_template_and_anchors("500-450 BCE or 100 CE")[1] == (-500, -450, 100)
    assert extract_template_and_anchors("ca 1850") == (("circa", "#"), (1850,))
    assert split_event_clause("1930, printed 1955 (modern print)") == ("1930", "printed", "1955 (modern print)")
    assert split_event_clause("1930 (printed 1955)") == ("1930", "printed", "1955")


def test_induce_zero_lcb_includes_compositional_layers_and_scope_filter():
    ind = ConventionInducer([
        Record("met", f"d{i}", f"ca. {y}", y - 5, y + 5, department="Arms")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ])
    gloss = ind.induce(Record("met", "q", "1780 (Regency period)", 0, 0), min_lcb=0.0)
    assert gloss is not None and gloss.bounds == (1780, 1780)
    assert ind.induce(Record("met", "q2", "ca. 1760", 0, 0, department="Arms"), scopes=frozenset({"museum"})) is not None
    assert ind.induce(Record("met", "q2", "ca. 1760", 0, 0, department="Arms"), scopes=frozenset({"pooled"})) is None


def test_export_museum_rules_uses_all_distinct_anchors_not_only_earliest():
    from chronoagent.audit import audit_catalogue, export_museum_rules

    ancient_noisy = [
        Record("met", f"a{i}", f"ca. {100 + i * 20}", 100 + i * 20 - (i * 15), 100 + i * 20 + (i * 15))
        for i in range(1, 25)
    ]
    modern_consistent = [
        Record("met", f"m{i}", f"ca. {1600 + i}", 1600 + i - 5, 1600 + i + 5)
        for i in range(1, 80)
    ]
    ind = ConventionInducer(ancient_noisy + modern_consistent, same_museum=True)
    rules = export_museum_rules(ind, "met", min_lcb=0.60, min_anchors=5)
    assert len(rules["template_rules"]) == 1
    assert (rules["template_rules"][0]["begin_rule"], rules["template_rules"][0]["end_rule"]) == ("a[0]-5", "a[0]+5")
    with pytest.raises(ValueError):
        export_museum_rules(ind, "met", limit=-1)
    with pytest.raises(ValueError):
        export_museum_rules(ind, "met", min_anchors=0)
    with pytest.raises(ValueError):
        audit_catalogue(ind, [], limit=-1)
    with pytest.raises(ValueError):
        audit_catalogue(ind, [], min_lcb=1.5)


def test_public_api_invariants_and_lookup_deduplication():
    import chronoagent
    from chronoagent.induction import wilson_lower

    assert chronoagent.__version__ == "1.0.0"
    assert chronoagent.parse_date("1853") == (1853, 1853)
    with pytest.raises(ValueError):
        wilson_lower(5, 4)
    with pytest.raises(ValueError):
        wilson_lower(-1, 4)
    with pytest.raises(ValueError):
        wilson_lower(2, 4, z=-1.0)
    with pytest.raises(ValueError):
        ChronoAgent(lambda *_: None, ConventionMemory([]), min_lcb=1.5)

    # Many duplicates of one expression_key must not starve other distinct peers in lookup()
    dups = [Record("met", f"dup-{i}", "ca. 1750", 1745, 1755, department="Arms") for i in range(40)]
    distinct = [Record("met", f"d-{i}", f"ca. {1760 + i}", 1755 + i, 1765 + i, department="Arms") for i in range(1, 5)]
    hits = ConventionMemory(dups + distinct).lookup(Record("met", "q", "ca. 1755", 0, 0, department="Arms"), limit=4)
    assert len(hits) == 4 and len({r.date_text for r in hits}) == 4


def test_creator_index_load_validates_json_object(tmp_path):
    from chronoagent.creators import CreatorIndex

    missing = CreatorIndex.load(tmp_path / "missing.json")
    assert missing.lookup(Record("met", "1", "undated", 0, 0)) == {}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid creator index JSON"):
        CreatorIndex.load(bad_json)

    bad_type = tmp_path / "list.json"
    bad_type.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        CreatorIndex.load(bad_type)


def test_agent_plan_fallbacks_format_error_recovery_and_audit_formatting():
    from chronoagent.audit import audit_catalogue, export_museum_rules, format_audit_report, format_rules_report

    rec = Record("met", "q", "late 18th century", 0, 0, department="Arms")

    # 1. Plan fallback on malformed planner reply + format-error revision recovery
    replies = iter([
        "not-a-dict",  # plan_fallback -> runs both tools
        {"action": "predict", "begin": True, "end": 1800, "reason": "bool begin"},  # format_error -> retry
        {"action": "predict", "begin": 1767, "end": 1800, "reason": "Fixed integer bounds."},
    ])
    res = ChronoAgent(lambda *_: next(replies), ConventionMemory([]), max_revisions=2).predict(rec)
    assert res.status == "predicted" and (res.begin, res.end) == (1767, 1800)
    events = [e["event"] for e in res.trace]
    assert "plan_fallback" in events and "format_error" in events

    # 2. Planner OllamaError falls back to running all tools, then succeeds
    calls = 0

    def plan_err_then_ok(_msgs, _schema):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OllamaError("transient")
        return {"action": "predict", "begin": 1767, "end": 1800, "reason": "Recovered after plan error."}

    res2 = ChronoAgent(plan_err_then_ok, ConventionMemory([])).predict(rec)
    assert res2.status == "predicted" and res2.trace[0]["event"] == "plan_error"

    # 3. Empty & populated pretty formatters for audit and rules (including event policies)
    empty_ind = ConventionInducer([])
    assert "(no anomalies found)" in format_audit_report(audit_catalogue(empty_ind, []))
    assert "(no template rules met thresholds)" in format_rules_report(export_museum_rules(empty_ind, "met"))
    ev_peers = [Record("met", f"p{i}", f"{y}, printed {y + 10}", y, y) for i, y in enumerate(range(1900, 1910), 1)]
    rules_txt = format_rules_report(export_museum_rules(ConventionInducer(ev_peers), "met"))
    assert "Event Policies:" in rules_txt and "printed" in rules_txt


def test_evidence_printed_ce_placeholders_and_reversed_era_review():
    from chronoagent.data.datetypes import is_date_placeholder
    from chronoagent.evidence import date_evidence, input_review

    ev = date_evidence("A.H. 950 (1543 CE)")
    assert ev["printed_ce"] == [1543, 1543] and ev["candidate"] == [1543, 1543]
    assert date_evidence("1930, printed 1955")["printing_years"] == {"original": 1930, "printing": 1955}

    assert is_date_placeholder("[date unknown].")
    assert not is_date_placeholder("ca. 1850")

    assert validate_bounds("A.D. 300–500 BCE", -500, 300) is not None
    rev = input_review(Record("met", "r1", "A.D. 300–500 BCE", 0, 0))
    assert rev is not None and rev.status == "review" and "reverse" in rev.reason


def test_pooled_transfer_wilson_zero_and_cross_museum_skeleton_lookup():
    from chronoagent.induction import wilson_lower

    assert wilson_lower(0, 0) == 0.0
    src_peers = [
        Record("met", f"m{i}", f"ca. {y}", y - 5, y + 5, department="Paintings")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ]
    mem = ConventionMemory(src_peers, same_museum=False)
    assert mem.lookup(Record("nga", "q", "ca. 1760", 0, 0), limit=0) == []
    # Zero-shot pooled transfer resolves unseen museum NGA
    induced = mem.induce(Record("nga", "q", "ca. 1760", 0, 0))
    assert induced is not None and induced.scope == "pooled" and induced.bounds == (1755, 1765)
    # Cross-museum skeleton fast path matches stripped hedge across museums
    hits = mem.lookup(Record("nga", "q2", "probably ca. 1760", 0, 0), limit=2)
    assert len(hits) == 2 and all(h.museum == "met" for h in hits)


def test_permutation_invariance_and_adversarial_fuzz_invariants():
    import random
    from chronoagent.audit import export_museum_rules
    from chronoagent.data.benchmark import expression_key
    from chronoagent.evaluation import reported_expr_type
    from chronoagent.evidence import date_evidence
    from chronoagent.parser import parse_date
    from chronoagent.template import extract_template_and_anchors

    base_peers = [
        Record("met", f"m{i:02d}", f"ca. {y}", y - 5, y + 5, department="Paintings")
        for i, y in enumerate(range(1710, 1820, 10), 1)
    ] + [
        Record("met", f"t{i:02d}", f"c. {y}", y - (3 if i % 2 else 7), y + (3 if i % 2 else 7), department="Drawings")
        for i, y in enumerate(range(1800, 1860, 10), 1)
    ]
    q = Record("met", "q", "ca. 1755", 0, 0, department="Paintings")
    ref_mem = ConventionMemory(base_peers)
    ref_ind = ref_mem.induce(q)
    ref_rules = export_museum_rules(ref_mem.inducer, "met", min_anchors=3)
    ref_hits = [r.object_id for r in ref_mem.lookup(q, limit=4)]
    rng = random.Random(42)
    for _ in range(5):
        shuffled = base_peers[:]
        rng.shuffle(shuffled)
        mem = ConventionMemory(shuffled)
        assert mem.induce(q) == ref_ind
        assert export_museum_rules(mem.inducer, "met", min_anchors=3) == ref_rules
        assert [r.object_id for r in mem.lookup(q, limit=4)] == ref_hits

    adversarial = [
        "", "   ", "0", "0-0", "0 BCE", "1st century BCE", "1st century CE", "21st century",
        "100–50 BCE", "50 BCE–50 CE", "A.D. 500 BCE", "before A.D. 100", "after 100 BCE",
        "1700s", "1760s", "1760's", "ca 1850", "c 1850", "[date unknown].", "n.d.",
        "18th dynasty, 14th century BCE", "A.H. 950 / 1543 CE", "1930, printed 1955",
        "1930 (reprinted 1955)", "1880-", "1899-02", "999999999999", "((()))",
        "early-to-mid 19th century (Victorian)", "probably before 1800?", "Meiji 3",
        "春 1850", "—–−‒", "January 3, 1890", "3 Jan. 1890", "1/1900", "12/1900",
    ]
    for text in adversarial:
        bounds = parse_date(text)
        if bounds is not None:
            assert bounds[0] <= bounds[1], f"Inverted bounds for {text!r}: {bounds}"
        pat, anchors = extract_template_and_anchors(text)
        assert isinstance(pat, tuple) and isinstance(anchors, tuple)
        assert isinstance(expression_key(text), str)
        assert isinstance(date_evidence(text), dict)
        assert isinstance(reported_expr_type(text), str)
        ind = ref_mem.induce(Record("met", "fuzz", text, 0, 0))
        if ind is not None:
            assert 0.0 <= ind.lcb <= ind.agreement <= 1.0
            assert validate_bounds(text, *ind.bounds) is None


def test_compound_span_induction_and_hijri_guard():
    from chronoagent.template import split_compound_span

    assert split_compound_span("A.H. 1000 / 1591 CE") is None
    assert split_compound_span("case ca. 1770, dial ca. 1860-1890") is None
    assert split_compound_span("mid-3rd–mid-2nd century BCE") == ("mid 3rd century bce", "mid 2nd century bce")

    peers = [
        *[Record("cma", f"l{i}", f"late {c}00s", c * 100 + 80, c * 100 + 99, department="Textiles") for i, c in enumerate((12, 13, 14, 15, 17, 18), 1)],
        *[Record("cma", f"e{i}", f"early {c}00s", c * 100, c * 100 + 20, department="Textiles") for i, c in enumerate((12, 13, 14, 15, 16, 18), 1)],
    ]
    out = ConventionInducer(peers).induce(Record("cma", "q", "late 1600s or early 1700s", 0, 0, department="Textiles"))
    assert out is not None and out.bounds == (1680, 1720) and out.scope == "compound"


def test_local_compositional_layers_precede_pooled_transfer():
    # Foreign museum (met) has direct template '# - # ( published # )' -> primary;
    # target museum (nga) has local event policy 'published -> span'. Local must win.
    foreign = [
        Record("met", f"m{i}", f"{y}-{y + 10} (published {y + 30})", y, y + 10, department="Prints")
        for i, y in enumerate((1700, 1710, 1720, 1730, 1740, 1750), 1)
    ]
    local_nga = [
        Record("nga", f"n{i}", f"{y}, published {y + 20}", y, y + 20, department="Prints")
        for i, y in enumerate((1650, 1660, 1670, 1680, 1690, 1700), 1)
    ]
    ind = ConventionInducer(foreign + local_nga, same_museum=False)
    out = ind.induce(Record("nga", "q", "1729-1742 (published 1763)", 0, 0, department="Prints"))
    assert out is not None and out.bounds == (1729, 1763) and "published:span" in out.scope


def test_rao_blackwell_per_anchor_immunity_and_calibration():
    # At each anchor, 1 noisy lowest-ID outlier ('0001') cannot corrupt 3 modal consensus peers,
    # while intra-anchor disagreement properly lowers expected agreement & LCB (no overconfidence).
    peers: list[Record] = []
    for y in range(1700, 1820, 10):
        peers.append(Record("met", f"0001-{y}", f"ca. {y}", y - 50, y + 50, department="Arms"))
        peers.extend(Record("met", f"900{k}-{y}", f"ca. {y}", y - 5, y + 5, department="Arms") for k in range(3))
    out = ConventionInducer(peers).induce(Record("met", "q", "ca. 1755", 0, 0, department="Arms"))
    assert out is not None and out.bounds == (1750, 1760)
    assert abs(out.agreement - 0.75) < 1e-6 and 0.50 <= out.lcb < 0.60


def test_space_delimited_event_clause_and_non_year_guard():
    from chronoagent.template import split_event_clause

    assert split_event_clause("[1781] reissued 1786–95") == ("[1781]", "reissued", "1786–95")
    assert split_event_clause("first published 1850") is None
    assert split_event_clause("sand cast 1920") is None


def test_positive_ce_template_unification_preserves_mixed_and_hijri():
    assert extract_template_and_anchors("late 200s CE") == extract_template_and_anchors("late 200s")
    assert extract_template_and_anchors("4th century CE") == extract_template_and_anchors("4th century")
    assert extract_template_and_anchors("A.H. 1215 / 1800 CE") == (("#", "ah", "/", "#", "ce"), (1215, 1800))
    assert "ce" in extract_template_and_anchors("2nd century BCE–1st century CE")[0]


def test_soft_prior_local_first_fallback_and_compositional_layers():
    # Two noisy department peers must not block a stronger museum prior; local museum must beat pooled.
    peers = [
        Record("cma", "d1", "late 400s", 475, 499, department="Asian"),
        Record("cma", "d2", "late 500s", 575, 599, department="Asian"),
        *[Record("cma", f"m{i}", f"late {c}00s", c * 100 + 75, c * 100 + 99, department="Textiles") for i, c in enumerate((6, 8, 9), 1)],
        *[Record("met", f"p{i}", f"late {c}00s", c * 100 + 50, c * 100 + 99, department="Arms") for i, c in enumerate((6, 8, 9, 10, 11, 12), 1)],
    ]
    ind = ConventionInducer(peers, same_museum=False)
    prior = ind.soft_prior(Record("cma", "q", "late 700s", 0, 0, department="Asian"))
    assert prior is not None and prior.scope == "museum" and prior.bounds == (775, 799)


def test_compositional_lookup_and_structured_date_evidence_and_validator():
    from chronoagent.evidence import date_evidence

    ev = date_evidence("early 16th century; printed 1684")
    assert ev["event_clause"]["verb"] == "printed"
    assert ev["event_clause"]["head_bounds"] == [1500, 1533]
    assert ev["event_clause"]["tail_bounds"] == [1684, 1684]
    cmp_ev = date_evidence("late 15th century/early 16th century")
    assert len(cmp_ev["compound_parts"]) == 2
    assert cmp_ev["compound_parts"][0]["bounds"] == [1467, 1500]

    peers = [
        Record("nga", "p1", "early 17th century", 1600, 1649, department="Prints"),
        Record("nga", "p2", "early 18th century", 1700, 1749, department="Prints"),
        Record("nga", "p3", "1850", 1850, 1850, department="Paintings"),
    ]
    hits = ConventionMemory(peers).lookup(Record("nga", "q", "early 16th century; printed 1684", 0, 0, department="Prints"), limit=2)
    assert {r.object_id for r in hits} == {"p1", "p2"}

    assert validate_bounds("1942-", 1900, 1940) is not None
    assert validate_bounds("1942-", 1942, 1952) is None
    assert validate_bounds("1930, printed 1955", 1800, 1820) is not None
    assert validate_bounds("1930, printed 1955", 1930, 1930) is None


def test_template_and_parser_ordinal_months_centuries_and_fractions():
    assert extract_template_and_anchors("8th month 1857") == (("#MONTH", "#"), (1857,))
    assert parse_date("8th month 1857") == (1857, 1857)
    assert extract_template_and_anchors("19th–first half 20th century") == (("#CENT", "-", "1st", "half", "#CENT", "century"), (1800, 1900))
    assert extract_template_and_anchors("18th–19th centuries") == extract_template_and_anchors("18th–19th century")
    assert extract_template_and_anchors("spring/summer 1950") == (("#SEASON", "/", "#SEASON", "#"), (1950,))
    assert parse_date("[1781]") == (1781, 1781)
    assert parse_date("last quarter of the 18th century") == (1775, 1800)


def test_lcb_gated_dept_culture_specialization():
    # Two conflicting cultures inside one department (>10y apart): Dept+Culture achieves higher Wilson LCB than Dept.
    peers = [
        *[Record("met", f"f{i}", f"ca. {y}", y - 25, y + 25, department="Medieval", culture="French") for i, y in enumerate((1450, 1460, 1470, 1480, 1490), 1)],
        *[Record("met", f"i{i}", f"ca. {y}", y, y, department="Medieval", culture="Italian") for i, y in enumerate((1455, 1465, 1475, 1485, 1495), 1)],
    ]
    ind = ConventionInducer(peers, same_museum=True)
    res_fr = ind.induce(Record("met", "q1", "ca. 1499", 0, 0, department="Medieval", culture="French"))
    res_it = ind.induce(Record("met", "q2", "ca. 1499", 0, 0, department="Medieval", culture="Italian"))
    assert res_fr is not None and res_fr.scope == "dept_culture" and res_fr.bounds == (1474, 1524)
    assert res_it is not None and res_it.scope == "dept_culture" and res_it.bounds == (1499, 1499)


def test_secondary_clause_prefix_qualifier_and_hybrid_open_bound_gate():
    peers = [
        *[Record("nga", f"s{i}", f"{y}/{y + 25}", y, y + 25, department="Prints") for i, y in enumerate((1500, 1510, 1520, 1530), 1)],
        *[Record("nga", f"c{i}", f"{c}th century", (c - 1) * 100, c * 100 - 1, department="Sculpture") for i, c in enumerate((15, 16, 17, 18), 1)],
    ]
    ind = ConventionInducer(peers, same_museum=True)
    mod_res = ind.induce(Record("nga", "qm", "1550/1575, with late 19th century alterations", 0, 0, department="Prints"))
    assert mod_res is not None and mod_res.bounds == (1550, 1575) and mod_res.scope.startswith("gloss:")
    pre_res = ind.induce(Record("nga", "qp", "model 19th century", 0, 0, department="Sculpture"))
    assert pre_res is not None and pre_res.bounds == (1800, 1899) and pre_res.scope.startswith("hedge:")

    # Noisy 5/6 open-bound peers (LCB ~0.51) must escalate to the LLM in adaptive hybrid mode (gate >= 0.58)
    noisy_open = [
        *[Record("cma", f"o{i}", f"before {y}", y - 10, y, department="Drawings") for i, y in enumerate((1910, 1915, 1920, 1925, 1927), 1)],
        Record("cma", "o6", "before 1928", 1800, 1928, department="Drawings"),
    ]
    called = []
    def spy(_msgs, _schema):
        called.append(True)
        return {"action": "predict", "begin": 1919, "end": 1929, "reason": "Escalated open bound."}
    out = ChronoAgent(spy, ConventionMemory(noisy_open), adaptive=True).predict(Record("cma", "qo", "before 1929", 0, 0, department="Drawings"))
    assert called and out.status == "predicted" and (out.begin, out.end) == (1919, 1929)


def test_scientific_prefix_century_overlap_guard_and_semicolon_clauses():
    from chronoagent.evidence import date_evidence

    ind = ConventionInducer([], same_museum=True)
    tl = ind.induce(Record("cma", "qtl", "thermoluminescence date 20–620 CE", 0, 0, department="Asian"))
    assert tl is not None and tl.bounds == (20, 620)

    # Off-by-one century hallucination caught; wide curatorial span and open-ended centuries allowed
    assert validate_bounds("mid-19th century", 1925, 1975) is not None
    assert validate_bounds("mid-19th century", 1825, 1875) is None
    assert validate_bounds("first half of the 4th century BCE", -530, -300) is None
    assert validate_bounds("before 19th century", 1700, 1799) is None

    # Multi-part semicolon object exposes structured per-clause bounds/anchors to the LLM
    ev = date_evidence("c. 1760; borders mid-1700s")
    assert len(ev["clauses"]) == 2 and ev["clauses"][0]["bounds"] == [1760, 1760] and ev["clauses"][1]["anchors"] == [1700]


def test_open_bound_llm_gate_and_cli_transfer(tmp_path, monkeypatch, capsys):
    from chronoagent.__main__ import main
    from chronoagent.data.records import write_jsonl

    noisy_open = [
        *[Record("cma", f"o{i}", f"before {y}", y - 10, y, department="Drawings") for i, y in enumerate((1910, 1915, 1920, 1925, 1927), 1)],
        Record("cma", "o6", "before 1928", 1800, 1928, department="Drawings"),
    ]
    called = []
    def spy(_msgs, _schema):
        called.append(True)
        return {"action": "predict", "begin": 1919, "end": 1929, "reason": "Escalated open bound."}
    out = ChronoAgent(spy, ConventionMemory(noisy_open), adaptive=True).predict(
        Record("cma", "q", "before 1929", 0, 0, department="Drawings")
    )
    assert called and out.status == "predicted" and (out.begin, out.end) == (1919, 1929)

    # Single-record CLI supports zero-shot 'transfer' museum mode
    write_jsonl([Record("met", f"m{i}", f"ca. {y}", y - 5, y + 5) for i, y in enumerate((1700, 1710, 1720, 1730), 1)], tmp_path / "met_memory.jsonl")
    monkeypatch.setattr("sys.argv", ["chronoagent", "transfer", "ca. 1750", "--data-dir", str(tmp_path), "--pretty"])
    main()
    assert "[1745, 1755]" in capsys.readouterr().out


def test_stage2_evidence_compound_century_parts_and_unfinished_open_bounds():
    from chronoagent.evidence import date_evidence

    assert parse_date("early to mid-twentieth century") == (1900, 1950)
    assert parse_date("mid- to late twentieth century") == (1950, 2000)
    assert parse_date("early/mid 17th century") == (1600, 1650)
    assert date_evidence("1942-")["open_bound"] == {"direction": "after", "year": 1942}
    assert date_evidence("probably after 1657")["open_bound"] == {"direction": "after", "year": 1657}
    assert date_evidence("published mid-18th century")["candidate"] == [1733, 1767]
    assert date_evidence("1790s(?)")["candidate"] == [1790, 1799]
    hilt = date_evidence("Hilt: c. 1720, Blade: early 1700s")
    assert len(hilt["clauses"]) == 2 and hilt["clauses"][0]["bounds"] == [1720, 1720]


def test_hijri_ce_and_month_range_template_unification():
    assert extract_template_and_anchors("dated 1218 AH (1803–4 CE)") == extract_template_and_anchors("dated A.H. 1218 / 1803–4 CE")
    assert extract_template_and_anchors("100 BCE - AD 50") == extract_template_and_anchors("100 BCE - 50 CE")
    assert extract_template_and_anchors("January–February 1920") == (("#MONTH", "-", "#MONTH", "#"), (1920,))
    assert extract_template_and_anchors("July-August 1895") == (("#MONTH", "-", "#MONTH", "#"), (1895,))


def test_exact_aware_best_endpoint_avoids_midpoint_and_wrong_anchor():
    # Exact-aware selection must pick true a[1]+0 (high exact match) over a[0]+3 (narrow-span accident)
    # and must never invent a constant rule from a dense local neighborhood.
    peers = [
        *[Record("nga", f"n{i}", f"c. {1800 + i}/{1800 + i + (i % 4) + 1}", 1800 + i, 1800 + i + (i % 4) + 1, department="CG-E") for i in range(1, 16)],
        Record("nga", "o1", "c. 1818/1828", 1818, 1820, department="CG-E"),
        Record("nga", "o2", "c. 1819/1831", 1819, 1823, department="CG-E"),
    ]
    ind = ConventionInducer(peers)
    hit = ind.induce(Record("nga", "q", "c. 1820/1822", 0, 0, department="CG-E"))
    assert hit is not None and hit.bounds == (1820, 1822) and hit.end_rule == "a[1]+0"
    assert "const=" not in hit.begin_rule and "const=" not in hit.end_rule


def test_decade_parts_approx_open_bounds_and_comma_clauses():
    from chronoagent.evidence import date_evidence
    from chronoagent.parser import open_bound

    assert parse_date("early 1670s") == (1670, 1673)
    assert parse_date("mid-1670s") == (1673, 1676)
    assert parse_date("late 1670s") == (1676, 1679)
    assert open_bound("after c. 1571") is None  # hard validator stays conservative on circa
    assert open_bound("after c. 1571", allow_approx=True) == ("after", 1571)
    assert date_evidence("after c. 1571")["open_bound"] == {"direction": "after", "year": 1571, "approximate": True}
    assert date_evidence("c. 1715–30 or later")["open_bound"] == {"direction": "after", "year": 1715, "approximate": True}
    assert date_evidence("late 1670s?")["candidate"] == [1676, 1679]
    ev = date_evidence("case ca. 1770, dial and movement ca. 1860–90")
    assert len(ev["clauses"]) == 2 and ev["clauses"][0]["anchors"] == [1770]


def test_local_first_skeleton_lookup_and_decade_validator_guard():
    # Local-first lookup prefers same-museum skeleton peers ('after #') over foreign-museum exact peers ('after circa #')
    peers = [
        *[Record("met", f"m{i}", f"after ca. {1500 + i}", 1500 + i, 1520 + i, department="Prints") for i in range(1, 5)],
        *[Record("cma", f"c{i}", f"after {1500 + i}", 1500 + i, 1510 + i, department="Prints") for i in range(1, 5)],
    ]
    mem = ConventionMemory(peers, same_museum=False)
    hits = mem.lookup(Record("cma", "q", "after c. 1571", 0, 0, department="Prints"), limit=4)
    assert all(h.museum == "cma" for h in hits)
    assert validate_bounds("1760s", 1660, 1669) is not None
    assert validate_bounds("1760s", 1760, 1769) is None


def test_event_arbitration_beats_small_direct():
    # Direct bucket has only 3 peers (low LCB), while event:printed has 20 unanimous peers (high LCB).
    peers = [
        *[Record("nga", f"d{i}", f"{1850 + i}-{1852 + i}, printed c. {1880 + i}", 1850 + i, 1852 + i, department="CG-E") for i in range(3)],
        *[Record("nga", f"e{i}", f"{1700 + i}, printed {1750 + i}", 1700 + i, 1700 + i, department="CG-E") for i in range(20)],
    ]
    ind = ConventionInducer(peers)
    hit = ind.induce(Record("nga", "q", "1896-1902, printed c. 1913", 0, 0, department="CG-E"))
    assert hit is not None and hit.scope.startswith("event:printed:primary") and hit.lcb > 0.80


def test_multilingual_template_generalization_and_empirical_context_prior():
    # Zero-shot French, German, Spanish, and Turkish expressions map to shared English typed templates
    assert extract_template_and_anchors("vers 1760") == (("circa", "#"), (1760,))
    assert extract_template_and_anchors("um 1760") == (("circa", "#"), (1760,))
    assert extract_template_and_anchors("hacia 1760") == (("circa", "#"), (1760,))
    assert extract_template_and_anchors("yaklaşık 1760") == (("circa", "#"), (1760,))
    assert extract_template_and_anchors("fin 18e siècle") == (("late", "#CENT", "century"), (1700,))
    assert extract_template_and_anchors("Ende 18. Jahrhundert") == (("late", "#CENT", "century"), (1700,))
    assert extract_template_and_anchors("4. Jh. v. Chr.") == (("#CENT", "century", "bce"), (-400,))
    assert extract_template_and_anchors("18. yüzyıl") == (("#CENT", "century"), (1700,))
    # English art-history 'verso' must never be rewritten as 'circa'
    assert "circa" not in extract_template_and_anchors("recto 1611; verso 1601-2")[0]

    # Empirical period/dynasty/reign context_prior induces spans from memory when parentheses are absent
    peers = [
        Record("met", "h1", "3rd century BCE", -300, -200, period="Hellenistic"),
        Record("met", "h2", "2nd century BCE", -200, -100, period="Hellenistic"),
        Record("met", "h3", "1st century BCE", -100, -1, period="Hellenistic"),
    ]
    mem = ConventionMemory(peers)
    prior = mem.context_prior(Record("met", "q", "mid-3rd–mid-2nd century BCE", 0, 0, period="Hellenistic"))
    assert prior == {"period": [-300, -1]}


def test_scale_aware_two_anchor_distance_matches_span_width_regime():
    # Narrow 2-year ranges use +-5y padding; wide 50-year ranges use +-0y padding.
    narrow = [Record("cma", f"n{i}", f"c. {1800 + i}-{1802 + i}", 1795 + i, 1807 + i, department="Prints") for i in range(1, 25)]
    wide = [Record("cma", f"w{i}", f"c. {1795 + i}-{1845 + i}", 1795 + i, 1845 + i, department="Prints") for i in range(1, 25)]
    ind = ConventionInducer(narrow + wide)
    hit_n = ind.induce(Record("cma", "qn", "c. 1825-1827", 0, 0, department="Prints"))
    hit_w = ind.induce(Record("cma", "qw", "c. 1800-1850", 0, 0, department="Prints"))
    assert hit_n is not None and hit_n.bounds == (1820, 1832)
    assert hit_w is not None and hit_w.bounds == (1800, 1850)


def test_small_department_arbitrates_against_stronger_museum_convention():
    # 4 unanimous dept peers (LCB ~0.60) vs 20 unanimous museum peers (LCB ~0.88 > 0.60 + 0.10): prefer stronger museum.
    dept = [Record("met", f"d{i}", f"ca. {1800 + i}", 1800 + i, 1800 + i, department="Rare") for i in range(1, 5)]
    mus = [Record("met", f"m{i}", f"ca. {1810 + i}", 1805 + i, 1815 + i, department="Main") for i in range(1, 21)]
    ind = ConventionInducer(dept + mus)
    hit = ind.induce(Record("met", "q", "ca. 1808", 0, 0, department="Rare"))
    assert hit is not None and hit.scope == "museum" and hit.bounds == (1803, 1813)


def test_sign_unified_bce_and_cross_notation_century_fallbacks():
    from chronoagent.template import alt_templates

    # Bare 'circa #CENT_S' must NOT map to '#CENT' (could be a decade like 1700-1709).
    assert alt_templates(("circa", "#CENT_S")) == ()
    assert ("mid", "#CENT", "century") in alt_templates(("mid", "#CENT", "century", "bce"))
    assert ("early", "#CENT_S") in alt_templates(("early", "#CENT", "century"))

    # Signed anchors make affine rules era-invariant: CE 'mid Xth century' generalizes to sparse BCE.
    ce_peers = [
        Record("met", f"c{i}", f"mid-{c}th century", (c - 1) * 100 + 25, (c - 1) * 100 + 75, department="Art")
        for i, c in enumerate((15, 16, 17, 18, 19, 20), 1)
    ]
    ind = ConventionInducer(ce_peers)
    hit_bce = ind.induce(Record("met", "qb", "mid-5th century BCE", 0, 0, department="Art"))
    assert hit_bce is not None and hit_bce.bounds == (-475, -425)

    # Cross-notation: CMA '#CENT_S' ('early 1700s') generalizes to 'early 18th century'.
    cma_peers = [
        Record("cma", f"s{i}", f"early {y}s", y, y + 25, department="Art")
        for i, y in enumerate((1400, 1500, 1600, 1800, 1900), 1)
    ]
    hit_cent = ConventionInducer(cma_peers).induce(Record("cma", "qc", "early 18th century", 0, 0, department="Art"))
    assert hit_cent is not None and hit_cent.bounds == (1700, 1725)


def test_compositional_event_clause_handles_prefixed_heads_and_compound_tails():
    peers = [
        *[Record("met", f"e{i}", f"{y}, cast {y + 50}", y, y + 50, department="Sculpture") for i, y in enumerate((1600, 1620, 1640, 1660, 1680, 1700), 1)],
        *[Record("met", f"early{i}", f"early {c}th century", (c - 1) * 100, (c - 1) * 100 + 25, department="Sculpture") for i, c in enumerate((14, 15, 16, 18, 19), 1)],
        *[Record("met", f"cent{i}", f"{c}th century", (c - 1) * 100, (c - 1) * 100 + 99, department="Sculpture") for i, c in enumerate((14, 15, 16, 17, 20), 1)],
    ]
    ind = ConventionInducer(peers)
    hit = ind.induce(Record("met", "q", "Model: early 17th century; cast: 18th or 19th century", 0, 0, department="Sculpture"))
    assert hit is not None and hit.bounds == (1600, 1899) and "cast:span" in hit.scope


def test_expanded_parser_and_culture_context_bounds():
    from chronoagent.evidence import context_bounds

    assert parse_date("ca. late 18th century") == (1767, 1800)
    assert parse_date("first third of the 19th century") == (1800, 1833)
    assert parse_date("18th–19th century") == (1700, 1900)
    assert parse_date("3rd–2nd century BCE") == (-300, -100)
    assert parse_date("1920s–30s") == (1920, 1939)
    assert parse_date("Spring 1920") == (1920, 1920)
    assert parse_date("10/1890") == (1890, 1890)
    assert context_bounds(Record("cma", "q", "after 1773", 0, 0, culture="Japan, Edo period (1615–1868)")) == {"culture": [1615, 1868]}
    assert context_bounds(Record("cma", "q", "1850", 0, 0, culture="French (Paris)")) == {}
