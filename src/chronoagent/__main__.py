"""CLI entry point for ChronoAgent."""

import argparse
import csv
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path

from chronoagent import __version__
from chronoagent.agent import ChronoAgent
from chronoagent.agentic import AgenticChronoAgent
from chronoagent.audit import (
    audit_catalogue,
    export_museum_rules,
    format_audit_report,
    format_rules_report,
)
from chronoagent.creators import CreatorIndex
from chronoagent.data.records import CONTEXT_FIELDS, LOADERS, Record, read_jsonl
from chronoagent.demo import run_demo
from chronoagent.evidence import input_review, to_edtf
from chronoagent.induction import ConventionInducer
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import (
    DEFAULT_CHAT_TIMEOUT,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    Ollama,
    OllamaError,
    positive_seconds,
)

_DATE_COLUMNS = ("date_text", "date", "object date", "creation_date", "displaydate")


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return number


def _probability(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0.0 and 1.0")
    return number


def _load_memory(data_dir: Path, museum: str) -> ConventionMemory:
    if museum == "transfer":
        paths = [data_dir / f"{m}_memory.jsonl" for m in LOADERS if (data_dir / f"{m}_memory.jsonl").exists()]
        if not paths:
            raise FileNotFoundError(f"No retrieval pools found in {data_dir}.")
        return ConventionMemory([r for p in paths for r in read_jsonl(p)], same_museum=False)
    memory_path = data_dir / f"{museum}_memory.jsonl"
    if not memory_path.exists():
        raise FileNotFoundError(f"Missing retrieval pool {memory_path}.")
    return ConventionMemory(read_jsonl(memory_path), same_museum=True)


def _normalize_csv(memory: ConventionMemory, museum: str, csv_text: str, min_lcb: float) -> tuple[str, int, int, int]:
    """Normalize a CSV spreadsheet of museum dates with zero LLM calls."""
    cleaned = csv_text.lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError("CSV content is empty.")
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row.")

    col_map = {name.strip().lower(): name for name in reader.fieldnames if name}
    date_col = next((col_map[c] for c in _DATE_COLUMNS if c in col_map), None)
    if date_col is None:
        raise ValueError(f"CSV must include a date column (one of: {', '.join(_DATE_COLUMNS)}).")

    id_col = col_map.get("object_id") or col_map.get("id")
    ctx_cols = {f: col_map.get(f) for f in CONTEXT_FIELDS}
    extra = ["chrono_status", "chrono_begin", "chrono_end", "chrono_edtf", "chrono_lcb", "chrono_scope", "chrono_reason"]
    out_buf = io.StringIO()
    writer = csv.DictWriter(out_buf, fieldnames=list(dict.fromkeys([*reader.fieldnames, *extra])), extrasaction="ignore")
    writer.writeheader()

    total = predicted = review = 0
    for row in reader:
        date_text = (row.get(date_col) or "").strip()
        if not date_text:
            writer.writerow({
                **row,
                "chrono_status": "skipped", "chrono_begin": "", "chrono_end": "",
                "chrono_edtf": "", "chrono_lcb": "", "chrono_scope": "empty", "chrono_reason": "Empty date cell",
            })
            continue

        total += 1
        ctx_vals = {f: (row.get(col) or "").strip() if col else "" for f, col in ctx_cols.items()}
        obj_id = (row.get(id_col) or "").strip() if id_col else ""
        rec = Record(museum, obj_id, date_text, 0, 0, **ctx_vals)
        early = input_review(rec)
        ind = None if early else memory.induce(rec, min_lcb=min_lcb)
        if ind is not None:
            predicted += 1
            beg, end = ind.bounds
            writer.writerow({
                **row,
                "chrono_status": "predicted",
                "chrono_begin": beg,
                "chrono_end": end,
                "chrono_edtf": to_edtf(beg, end, date_text),
                "chrono_lcb": round(ind.lcb, 3),
                "chrono_scope": ind.scope,
                "chrono_reason": f"{ind.begin_rule}, {ind.end_rule} ({ind.peer_count} peers)",
            })
        else:
            review += 1
            writer.writerow({
                **row,
                "chrono_status": "review",
                "chrono_begin": "",
                "chrono_end": "",
                "chrono_edtf": "",
                "chrono_lcb": "",
                "chrono_scope": "review",
                "chrono_reason": early.reason if early else f"Below Wilson LCB {min_lcb:.2f}",
            })
    return out_buf.getvalue(), total, predicted, review


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] in {"-V", "--version"}:
        print(f"chronoagent {__version__}")
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "demo":
        demo_parser = argparse.ArgumentParser(prog="chronoagent demo", description="Run the offline architecture demo.")
        demo_parser.add_argument("--json", action="store_true", help="Emit full JSON trace payload")
        demo_args = demo_parser.parse_args(sys.argv[2:])
        run_demo(as_json=demo_args.json)
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "batch":
        b_parser = argparse.ArgumentParser(
            prog="chronoagent batch",
            description="Normalize a CSV spreadsheet of museum dates with zero LLM calls.",
        )
        b_parser.add_argument("museum", choices=(*LOADERS, "transfer"), help="Target museum or 'transfer' for zero-shot cross-museum transfer")
        b_parser.add_argument("input_csv", type=Path, help="Input CSV file path")
        b_parser.add_argument("-o", "--output", type=Path, default=None, help="Output CSV path (default: stdout)")
        b_parser.add_argument("--min-lcb", type=_probability, default=0.50, help="Wilson 95%% LCB threshold (default: %(default)s)")
        b_parser.add_argument("--data-dir", type=Path, default=Path("data/benchmark-printing-creators"), help="Benchmark data directory")
        b_args = b_parser.parse_args(sys.argv[2:])
        try:
            csv_text = b_args.input_csv.read_text(encoding="utf-8-sig")
            memory = _load_memory(b_args.data_dir, b_args.museum)
            out_csv, total, predicted, review = _normalize_csv(memory, b_args.museum, csv_text, b_args.min_lcb)
        except (FileNotFoundError, OSError, ValueError) as exc:
            b_parser.exit(1, f"{exc}\n")
        coverage = 100 * (predicted / total) if total else 0.0
        summary = f"Normalized {predicted}/{total} rows ({coverage:.1f}% zero-LLM; {review} review)"
        if b_args.output is not None:
            b_args.output.write_text(out_csv, encoding="utf-8")
            print(f"{summary} -> {b_args.output}")
        else:
            print(out_csv, end="")
            print(summary, file=sys.stderr)
        return

    if len(sys.argv) >= 2 and sys.argv[1] in {"audit", "rules"}:
        cmd = sys.argv[1]
        desc = (
            "Audit a museum catalog for indexing anomalies (zero LLM calls)."
            if cmd == "audit"
            else "Export a museum's Wilson-verified dating style guide (zero LLM calls)."
        )
        sub = argparse.ArgumentParser(prog=f"chronoagent {cmd}", description=desc)
        sub.add_argument("museum", choices=LOADERS, help="Target museum collection")
        sub.add_argument("--data-dir", type=Path, default=Path("data/benchmark-printing-creators"), help="Benchmark data directory")
        sub.add_argument("--limit", type=_nonnegative_int, default=15, help="Maximum rows to display")
        sub.add_argument("--min-lcb", type=_probability, default=0.75 if cmd == "audit" else 0.60, help="Minimum 95%% Wilson LCB")
        if cmd == "audit":
            sub.add_argument("--min-discrepancy", type=_nonnegative_int, default=25, help="Minimum discrepancy in years")
        else:
            sub.add_argument("--min-anchors", type=_positive_int, default=5, help="Minimum distinct anchors per template")
        sub.add_argument("--pretty", action="store_true", help="Render a human-readable terminal table")
        sub_args = sub.parse_args(sys.argv[2:])
        memory_path = sub_args.data_dir / f"{sub_args.museum}_memory.jsonl"
        try:
            recs = read_jsonl(memory_path)
        except FileNotFoundError:
            sub.exit(1, f"Missing retrieval pool {memory_path}. Run scripts/build_benchmark.py first.\n")
        except ValueError as exc:
            sub.exit(1, f"{exc}\n")
        ind = ConventionInducer(recs, same_museum=True)
        out = (
            audit_catalogue(ind, recs, min_lcb=sub_args.min_lcb, min_discrepancy=sub_args.min_discrepancy, limit=sub_args.limit)
            if cmd == "audit"
            else export_museum_rules(ind, sub_args.museum, min_lcb=sub_args.min_lcb, min_anchors=sub_args.min_anchors, limit=sub_args.limit)
        )
        if sub_args.pretty:
            print(format_audit_report(out) if cmd == "audit" else format_rules_report(out))
        else:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    parser = argparse.ArgumentParser(
        prog="chronoagent",
        description="Institution-aware museum date normalizer (zero-LLM induction + bounded ReAct).",
        epilog="Subcommands: batch, demo, audit, rules (run 'chronoagent <subcommand> --help' for options).",
    )
    parser.add_argument("-V", "--version", action="version", version=f"chronoagent {__version__}")
    parser.add_argument("museum", choices=(*LOADERS, "transfer"), help="Target museum collection or 'transfer' for zero-shot cross-museum transfer")
    parser.add_argument("date_text", help="Free-text catalog date expression")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag (default: %(default)s)")
    parser.add_argument("--routing", choices=("standard", "adaptive", "multi_agent"), default="adaptive",
                        help="Routing mode: standard (Pure ReAct), adaptive (Single-Agent Hybrid), or multi_agent (Specialist + Arbiter Hybrid)")
    parser.add_argument("--min-lcb", type=_probability, default=0.50, help="Wilson LCB threshold for zero-LLM induction")
    parser.add_argument("--max-revisions", type=_nonnegative_int, default=2, help="Max validator self-correction retries")
    parser.add_argument("--model-timeout", type=positive_seconds, default=DEFAULT_CHAT_TIMEOUT, help="Ollama socket timeout in seconds")
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL, help="Ollama server URL")
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmark-printing-creators"), help="Benchmark data directory")
    parser.add_argument("--object-id", default="", help="Object ID to exclude from retrieval memory")
    parser.add_argument("--pretty", action="store_true", help="Render a human-readable summary instead of JSON")
    ctx_group = parser.add_argument_group("catalog context", "Optional museum metadata fields")
    for field in CONTEXT_FIELDS:
        ctx_group.add_argument(f"--{field}", default="", help=f"Catalog {field} metadata")
    args = parser.parse_args()

    record = Record(
        args.museum, args.object_id, args.date_text, 0, 0,
        **{field: getattr(args, field) for field in CONTEXT_FIELDS},
    )
    try:
        adaptive = args.routing in {"adaptive", "multi_agent"}
        creators = CreatorIndex.load(args.data_dir / "creator_lifespans.json") if adaptive and args.object_id and args.museum != "transfer" else None
        result = input_review(record, has_creator=bool(creators and creators.lookup(record)))
        if result is None:
            memory = _load_memory(args.data_dir, args.museum)
            client = Ollama(args.model, args.url, timeout=args.model_timeout, output_tokens=160 if args.routing == "multi_agent" else None)
            if args.routing == "multi_agent":
                result = AgenticChronoAgent(client, memory, skill_bypass=True, max_revisions=args.max_revisions, min_lcb=args.min_lcb, creators=creators).predict(record)
            else:
                result = ChronoAgent(client, memory, max_revisions=args.max_revisions, adaptive=adaptive, min_lcb=args.min_lcb, creators=creators).predict(record)
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc} Run scripts/build_benchmark.py first.\n")
    except (OllamaError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    if args.pretty:
        bounds = f"[{result.begin}, {result.end}]" if result.begin is not None else "REVIEW"
        events = " -> ".join(str(step.get("event")) for step in result.trace if isinstance(step, dict))
        print(f"Input  : ({record.museum}) {record.date_text!r}")
        print(f"Outcome: status={result.status}  bounds={bounds}")
        if result.begin is not None and result.end is not None:
            print(f"EDTF   : {to_edtf(result.begin, result.end, record.date_text)}")
        print(f"Reason : {result.reason}")
        if events:
            print(f"Trace  : {events}")
    else:
        print(json.dumps(asdict(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        sys.exit(0)
