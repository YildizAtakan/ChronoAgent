"""Smoke tests for the offline ChronoAgent CLI demo."""

from chronoagent.demo import run_demo


def test_offline_demo_exercises_all_five_pathways(capsys):
    payload = run_demo()
    assert len(payload) == 5

    shortcut, correction, review, comp_event, multi_agent = (item["result"] for item in payload)
    assert shortcut["status"] == "predicted"
    assert (shortcut["begin"], shortcut["end"]) == (1755, 1765)
    assert shortcut["edtf"] == "1755~/1765~"
    assert shortcut["llm_calls"] == 0

    assert correction["status"] == "predicted"
    assert (correction["begin"], correction["end"]) == (-400, 200)
    assert correction["llm_calls"] == 3
    assert any(
        step.get("event") == "validation" and step.get("error")
        for step in correction["trace"]
    )

    assert review["status"] == "review"
    assert review["begin"] is None and review["end"] is None
    assert review["llm_calls"] == 1

    assert comp_event["status"] == "predicted"
    assert (comp_event["begin"], comp_event["end"]) == (1885, 1885)
    assert comp_event["llm_calls"] == 0

    assert multi_agent["status"] == "predicted"
    assert (multi_agent["begin"], multi_agent["end"]) == (1755, 1767)
    assert multi_agent["llm_calls"] == 3
    assert any(step.get("event") == "arbiter" for step in multi_agent["trace"])
    assert "ChronoAgent — Offline Architecture Demo" in capsys.readouterr().out
