"""Interactive offline demonstration of ChronoAgent's core architectural pathways.

Run with:
    python -m chronoagent demo
"""

import json
from dataclasses import asdict
from typing import Any, NoReturn

from chronoagent.agent import ChronoAgent
from chronoagent.agentic import AgenticChronoAgent
from chronoagent.data.records import Record
from chronoagent.evidence import to_edtf
from chronoagent.memory import ConventionMemory


def _case_adaptive_shortcut() -> tuple[str, Record, dict]:
    """Pathway 1: Zero-LLM adaptive controller resolves a corroborated circa date."""
    record = Record("met", "demo-1", "ca. 1760", 0, 0, department="European Sculpture and Decorative Arts")
    peers = [
        Record("met", f"peer-{i}", f"ca. {y}", y - 5, y + 5, department="European Sculpture and Decorative Arts")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ]

    def unused_model(*_args: object) -> NoReturn:
        raise AssertionError("Adaptive shortcut should not invoke the LLM.")

    result = ChronoAgent(unused_model, ConventionMemory(peers), adaptive=True).predict(record)
    return "1. Adaptive Zero-LLM Shortcut (Corroborated Circa Offset)", record, {**asdict(result), "llm_calls": 0}


def _case_feedback_self_correction() -> tuple[str, Record, dict]:
    """Pathway 2: Validator catches an explicit-era violation and triggers self-correction."""
    record = Record("met", "demo-2", "4th century BCE–2nd century CE", 0, 0, department="Greek and Roman Art")
    replies: list[dict[str, Any]] = [
        {"tools": ["parse_date"], "reason": "Parse the explicit BCE-to-CE century range."},
        {"action": "predict", "begin": -400, "end": -200, "reason": "Treat both centuries as BCE."},
        {"action": "predict", "begin": -400, "end": 200, "reason": "Keep BCE start and positive CE end."},
    ]
    reply_iter = iter(replies)
    calls = 0

    def scripted_model(_messages: list[dict[str, str]], _schema: dict) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return next(reply_iter)

    result = ChronoAgent(scripted_model, ConventionMemory([])).predict(record)
    return "2. Execution & Feedback Loop (Validator Catch -> Self-Correction)", record, {**asdict(result), "llm_calls": calls}


def _case_selective_review() -> tuple[str, Record, dict]:
    """Pathway 3: Conflicting open-bound peers fail the Wilson LCB gate and escalate to selective review."""
    record = Record("cma", "demo-3", "before 1929", 0, 0, department="Drawings")
    peers = [
        Record("cma", "p1", "before 1910", 1, 1910, department="Drawings"),
        Record("cma", "p2", "before 1915", 1, 1915, department="Drawings"),
        Record("cma", "p3", "before 1920", 1800, 1920, department="Drawings"),
        Record("cma", "p4", "before 1925", 1800, 1925, department="Drawings"),
    ]
    calls = 0

    def scripted_model(_messages: list[dict[str, str]], _schema: dict) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "action": "review",
            "begin": None,
            "end": None,
            "reason": "Conflicting CMA peers (1 vs 1800) leave the start year unresolvable.",
        }

    result = ChronoAgent(scripted_model, ConventionMemory(peers), adaptive=True).predict(record)
    return "3. Selective Prediction / Review Queue (Conflicting Open-Bound Evidence)", record, {**asdict(result), "llm_calls": calls}


def _case_compositional_event_policy() -> tuple[str, Record, dict]:
    """Pathway 4: Zero-LLM compositional production-event policy ('printed' -> primary year)."""
    record = Record("cma", "demo-4", "1885, printed 1920", 0, 0, department="Photography")
    peers = [
        Record("cma", f"pr-{i}", f"{y}, printed {y + 18}", y, y, department="Photography")
        for i, y in enumerate((1860, 1865, 1870, 1875, 1880, 1890, 1895), 1)
    ]

    def unused_model(*_args: object) -> NoReturn:
        raise AssertionError("Compositional event policy should resolve without invoking the LLM.")

    result = ChronoAgent(unused_model, ConventionMemory(peers), adaptive=True).predict(record)
    return "4. Compositional Production-Event Policy (Printed -> Primary)", record, {**asdict(result), "llm_calls": 0}


def _case_multi_agent_arbiter() -> tuple[str, Record, dict]:
    """Pathway 5: Multi-Agent Specialists + Deterministic Verifier + Selective Arbiter."""
    record = Record("cma", "demo-5", "c. 1760; borders mid-1700s", 0, 0, department="Textiles")
    peers = [
        Record("cma", f"t-{i}", f"c. {y}", y - 5, y + 5, department="Textiles")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ]
    replies: list[dict[str, Any]] = [
        {"begin": 1755, "end": 1765, "reason": "Circa 1760 with +/-5y CMA buffer."},
        {"begin": 1733, "end": 1767, "reason": "Mid-1700s borders span 1733-1767."},
        {"choice": "reconcile", "begin": 1755, "end": 1767, "reason": "Combine primary c. 1760 start with mid-1700s border end."},
    ]
    reply_iter = iter(replies)
    calls = 0

    def scripted_model(_messages: list[dict[str, str]], _schema: dict) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return next(reply_iter)

    result = AgenticChronoAgent(scripted_model, ConventionMemory(peers), skill_bypass=True).predict(record)
    return "5. Multi-Agent Specialists + Verifier + Selective Arbiter", record, {**asdict(result), "llm_calls": calls}


def run_demo(*, as_json: bool = False) -> list[dict]:
    cases = [
        _case_adaptive_shortcut(),
        _case_feedback_self_correction(),
        _case_selective_review(),
        _case_compositional_event_policy(),
        _case_multi_agent_arbiter(),
    ]
    payload: list[dict[str, Any]] = [
        {
            "scenario": title,
            "input": {"museum": rec.museum, "date_text": rec.date_text, "department": rec.department},
            "result": {
                **res,
                "edtf": to_edtf(res["begin"], res["end"], rec.date_text) if res["begin"] is not None else None,
            },
        }
        for title, rec, res in cases
    ]
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    print("ChronoAgent — Offline Architecture Demo\n" + "=" * 42)
    for item in payload:
        res = item["result"]
        inp = item["input"]
        bounds = f"[{res['begin']}, {res['end']}]" if res["begin"] is not None else "REVIEW"
        edtf_str = f"  edtf={res['edtf']}" if res["edtf"] else ""
        print(f"\n{item['scenario']}")
        print(f"  Input      : ({inp['museum']}) \"{inp['date_text']}\" [{inp['department']}]")
        print(f"  Outcome    : status={res['status']}  bounds={bounds}{edtf_str}  llm_calls={res['llm_calls']}")
        print(f"  Reason     : {res['reason']}")
        events = [step.get("event") for step in res["trace"] if isinstance(step, dict)]
        print(f"  Trace      : {' -> '.join(str(e) for e in events)}")
    return payload
