"""End-to-end CLI tests covering demo, audit, rules, and single-record dispatch."""

import json
import sys

import pytest

from chronoagent.__main__ import main
from chronoagent.data.records import Record, write_jsonl


def test_cli_demo_json(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["chronoagent", "demo", "--json"])
    main()
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 5
    assert payload[0]["result"]["bounds"] if "bounds" in payload[0]["result"] else payload[0]["result"]["begin"] == 1755


def test_cli_audit_and_rules(tmp_path, monkeypatch, capsys):
    records = [
        Record("cma", f"ok-{i}", f"ca. {y}", y - 5, y + 5, department="Drawings")
        for i, y in enumerate((1710, 1720, 1730, 1740, 1750, 1760, 1770, 1780, 1785), 1)
    ] + [Record("cma", "bad-1", "ca. 1790", 1600, 1900, department="Drawings")]
    write_jsonl(records, tmp_path / "cma_memory.jsonl")

    monkeypatch.setattr(sys, "argv", ["chronoagent", "audit", "cma", "--data-dir", str(tmp_path), "--limit", "5"])
    main()
    qa = json.loads(capsys.readouterr().out)
    assert qa["anomalies_found"] == 1 and qa["top_anomalies"][0]["object_id"] == "bad-1"

    monkeypatch.setattr(sys, "argv", ["chronoagent", "rules", "cma", "--data-dir", str(tmp_path), "--limit", "5"])
    main()
    rules = json.loads(capsys.readouterr().out)
    assert rules["museum"] == "cma" and rules["template_rules"][0]["template"] == "circa #"


def test_cli_single_record_and_missing_data(tmp_path, monkeypatch, capsys):
    records = [
        Record("met", f"p-{i}", f"ca. {y}", y - 5, y + 5, department="Paintings")
        for i, y in enumerate((1740, 1750, 1770, 1780), 1)
    ]
    write_jsonl(records, tmp_path / "met_memory.jsonl")

    monkeypatch.setattr(
        sys,
        "argv",
        ["chronoagent", "met", "ca. 1760", "--data-dir", str(tmp_path), "--department", "Paintings"],
    )
    main()
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "predicted" and (out["begin"], out["end"]) == (1755, 1765)

    monkeypatch.setattr(sys, "argv", ["chronoagent", "nga", "ca. 1760", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "build_benchmark.py" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["chronoagent", "audit", "nga", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "build_benchmark.py" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["chronoagent", "rules", "cma", "--limit", "-1"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2

    monkeypatch.setattr(sys, "argv", ["chronoagent", "--version"])
    main()
    assert "chronoagent 1.0.0" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["chronoagent", "audit", "met", "--data-dir", str(tmp_path), "--pretty"])
    main()
    assert "ChronoAgent Audit" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["chronoagent", "rules", "met", "--data-dir", str(tmp_path), "--pretty"])
    main()
    assert "ChronoAgent Style Guide" in capsys.readouterr().out

    monkeypatch.setattr(
        sys, "argv",
        ["chronoagent", "met", "ca. 1760", "--data-dir", str(tmp_path), "--department", "Paintings", "--pretty"],
    )
    main()
    pretty_out = capsys.readouterr().out
    assert "bounds=[1755, 1765]" in pretty_out and "convention_induction" in pretty_out

    # --min-anchors must be >= 1; malformed JSONL exits cleanly with code 1
    monkeypatch.setattr(sys, "argv", ["chronoagent", "rules", "met", "--min-anchors", "0"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2

    bad_file = tmp_path / "cma_memory.jsonl"
    bad_file.write_text("{not json\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["chronoagent", "audit", "cma", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "line 1" in capsys.readouterr().err

    # --min-lcb=0.50 resolves ca. 1760 from 4 peers (LCB=0.597)
    monkeypatch.setattr(
        sys, "argv",
        ["chronoagent", "met", "ca. 1760", "--data-dir", str(tmp_path), "--department", "Paintings", "--min-lcb", "0.55"],
    )
    main()
    assert json.loads(capsys.readouterr().out)["status"] == "predicted"

    # batch subcommand normalizes CSV files (both -o file and transfer stdout modes)
    csv_in = tmp_path / "in.csv"
    csv_out = tmp_path / "out.csv"
    csv_in.write_text("object_id,date_text,department\n1,ca. 1760,Paintings\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["chronoagent", "batch", "met", str(csv_in), "-o", str(csv_out), "--data-dir", str(tmp_path)],
    )
    main()
    assert "1/1 rows" in capsys.readouterr().out
    assert "1755" in csv_out.read_text(encoding="utf-8")

    bad_file.unlink()
    monkeypatch.setattr(sys, "argv", ["chronoagent", "batch", "transfer", str(csv_in), "--data-dir", str(tmp_path)])
    main()
    captured = capsys.readouterr()
    assert "1755" in captured.out and "1/1 rows" in captured.err
