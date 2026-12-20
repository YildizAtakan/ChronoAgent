"""Unit tests for Multi-Agent Specialist + Verifier-Arbiter AgenticChronoAgent."""

import pytest

from chronoagent.agentic import AgenticChronoAgent, decompose_clauses, periodo_lookup
from chronoagent.data.records import Record
from chronoagent.evidence import context_bounds
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import OllamaError


def _rec(oid: str, date_text: str, begin: int = 1800, end: int = 1800, museum: str = "met", dept: str = "Drawings", culture: str = "") -> Record:
    return Record(museum=museum, object_id=oid, date_text=date_text, begin=begin, end=end, department=dept, culture=culture)


def _memory() -> ConventionMemory:
    return ConventionMemory(
        [
            _rec("m1", "late 18th century", 1775, 1799),
            _rec("m2", "late 17th century", 1675, 1699),
            _rec("m3", "late 16th century", 1575, 1599),
            _rec("m4", "late 15th century", 1475, 1499),
            _rec("m5", "early 19th century", 1800, 1825),
            _rec("m6", "early 18th century", 1700, 1725),
            _rec("m7", "early 17th century", 1600, 1625),
            _rec("m8", "early 16th century", 1500, 1525),
        ],
        same_museum=True,
    )


def test_context_bounds_merges_multiple_parenthetical_spans() -> None:
    rec = _rec("c1", "after 1773", museum="cma", culture="Japan, Edo period (1615–1868) to Meiji period (1868–1912)")
    assert context_bounds(rec) == {"culture": [1615, 1912]}


def test_decompose_clauses_splits_compound_and_canonicalizes() -> None:
    parts = decompose_clauses("late sixth century BCE/early fifth century BCE")
    assert len(parts) == 2
    assert "6th" in parts[0] and "5th" in parts[1]
    assert decompose_clauses("1840 or before") == []
    assert decompose_clauses("early/mid 17th century") == []
    assert decompose_clauses("mid-19th century") == []


def test_multi_agent_consensus_skips_arbiter() -> None:
    replies = iter([
        {"begin": 1775, "end": 1825, "reason": "Met late 18th to early 19th."},
        {"begin": 1775, "end": 1824, "reason": "Decomposed sub-clauses agree."},
    ])
    agent = AgenticChronoAgent(lambda _m, _s: next(replies), _memory(), skill_bypass=False)
    res = agent.predict(_rec("t1", "late 18th - early 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1775, 1825)
    assert any(e["event"] == "consensus" for e in res.trace)
    assert not any(e["event"] == "arbiter" for e in res.trace)


def test_multi_agent_verifier_picks_valid_specialist_without_arbiter() -> None:
    replies = iter([
        {"begin": 1825, "end": 1775, "reason": "Reversed bounds error."},
        {"begin": 1775, "end": 1825, "reason": "Valid decomposed span."},
    ])
    agent = AgenticChronoAgent(lambda _m, _s: next(replies), _memory(), skill_bypass=False)
    res = agent.predict(_rec("t2", "late 18th - early 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1775, 1825)
    assert not any(e["event"] == "arbiter" for e in res.trace)


def test_periodo_lookup_resolves_named_periods() -> None:
    rec = _rec("p1", "late 1200s or earlier", museum="cma", culture="Iran, probably Tabriz, Ilkhanid period")
    assert periodo_lookup(rec) == {"periodo": [1256, 1353]}


def test_multi_agent_arbiter_resolves_disagreement() -> None:
    replies = iter([
        {"begin": 1750, "end": 1850, "reason": "Broad estimate."},
        {"begin": 1775, "end": 1825, "reason": "Decomposed sub-clauses."},
        {"choice": "context_specialist", "begin": 1775, "end": 1825, "reason": "Sub-clause peers match Met conventions."},
    ])
    agent = AgenticChronoAgent(lambda _m, _s: next(replies), _memory(), skill_bypass=False)
    res = agent.predict(_rec("t3", "late 18th - early 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1775, 1825)
    assert any(e["event"] == "arbiter" and e["choice"] == "context_specialist" for e in res.trace)


def test_multi_agent_revises_when_both_specialists_fail_validation() -> None:
    replies = iter([
        {"begin": 1825, "end": 1775, "reason": "Reversed bounds."},
        {"begin": 1830, "end": 1770, "reason": "Also reversed."},
        {"begin": 1775, "end": 1825, "reason": "Fixed ordering after feedback."},
    ])
    agent = AgenticChronoAgent(lambda _m, _s: next(replies), _memory(), skill_bypass=False, max_revisions=1)
    res = agent.predict(_rec("t3b", "late 18th - early 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1775, 1825)
    assert any(e["event"] == "validation_revision" for e in res.trace)


def test_skill_bypass_uses_zero_llm_calls() -> None:
    def fail_model(_m: list[dict[str, str]], _s: dict) -> object:
        raise AssertionError("Model should not be called when skill_bypass succeeds")

    agent = AgenticChronoAgent(fail_model, _memory(), skill_bypass=True)
    res = agent.predict(_rec("t4", "late 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1875, 1899)


def test_agentic_init_validation_and_arbiter_error_fallback() -> None:
    mem = _memory()
    with pytest.raises(ValueError, match="max_revisions"):
        AgenticChronoAgent(lambda _m, _s: {}, mem, max_revisions=-1)
    with pytest.raises(ValueError, match="min_lcb"):
        AgenticChronoAgent(lambda _m, _s: {}, mem, min_lcb=1.5)

    calls = 0

    def flaky_arbiter(_m: list[dict[str, str]], _s: dict) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"begin": 1750, "end": 1850, "reason": "Broad estimate."}
        if calls == 2:
            return {"begin": 1775, "end": 1825, "reason": "Decomposed sub-clauses."}
        raise OllamaError("timeout")

    res = AgenticChronoAgent(flaky_arbiter, mem, skill_bypass=False).predict(_rec("t5", "late 18th - early 19th century"))
    assert res.status == "predicted"
    assert (res.begin, res.end) == (1750, 1850)
    assert any(e["event"] == "arbiter_error" for e in res.trace)
