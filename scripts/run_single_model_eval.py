"""Resumable single-model paired benchmark runner for ChronoAgent.

Evaluates ONE up-to-date open-weight model (default: `gemma4:12b-it-qat`) on the exact
matched held-out test slices (120 Met+CMA with NGA strictly excluded, and 60 NGA)
across all paired baselines and the upgraded ChronoAgent Hybrid pipeline.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from chronoagent.agent import ChronoAgent
from chronoagent.creators import CreatorIndex
from chronoagent.data.benchmark import expression_key
from chronoagent.data.records import Record, read_jsonl
from chronoagent.evaluation import reported_expr_type, score, single_pass, summarize
from chronoagent.evidence import Result
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import DEFAULT_MODEL, Ollama


class CountingModel:
    """Wrap an Ollama client to count invocations, HTTP calls, retries, and token usage."""

    def __init__(self, inner: Ollama) -> None:
        self.inner = inner
        self.invocations = 0
        self.usage: list[dict] = []

    @property
    def calls(self) -> int:
        return len(self.usage) if self.usage else self.invocations

    def reset(self) -> None:
        self.invocations = 0
        self.usage = []

    def __call__(self, messages: list[dict[str, str]], schema: dict) -> object:
        self.invocations += 1
        return self.inner(messages, schema, usage=self.usage)


def _existing_keys(out_path: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not out_path.exists():
        return done
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done.add((row["split"], row["method"], f"{row['museum']}:{row['object_id']}"))
    return done


def _run_method(
    split: str,
    method: str,
    records: list[Record],
    runner: Callable[[Record], Result],
    counter: CountingModel,
    out_path: Path,
    done: set[tuple[str, str, str]],
) -> None:
    pending = [r for r in records if (split, method, f"{r.museum}:{r.object_id}") not in done]
    print(f"\n=== [{split}] {method}: {len(pending)} pending / {len(records)} total ===", flush=True)
    if not pending:
        return
    t_start = perf_counter()
    w5 = ex = ans = total_calls = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for i, rec in enumerate(pending, 1):
            counter.reset()
            t0 = perf_counter()
            res = runner(rec)
            dt = perf_counter() - t0
            s = score(rec, res)
            row = {
                "split": split,
                "method": method,
                "museum": rec.museum,
                "object_id": rec.object_id,
                "date_text": rec.date_text,
                "type": reported_expr_type(rec.date_text),
                "expression_key": expression_key(rec.date_text),
                "gold": [rec.begin, rec.end],
                "status": res.status,
                "begin": res.begin,
                "end": res.end,
                "reason": res.reason,
                "model_calls": counter.calls,
                "model_invocations": counter.invocations,
                "call_usage": list(counter.usage),
                "seconds": round(dt, 4),
                "trace": res.trace,
                **s,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done.add((split, method, f"{rec.museum}:{rec.object_id}"))
            ans += int(s["answered"])
            w5 += int(s["w5"])
            ex += int(s["exact"])
            total_calls += counter.calls
            if i % 10 == 0 or i == len(pending):
                elapsed = perf_counter() - t_start
                print(
                    f"  [{i:3d}/{len(pending):3d}] Ans {ans}/{i} | Ex {100*ex/i:4.1f}% | "
                    f"W5 {100*w5/i:4.1f}% | Calls {total_calls/i:.2f} | {elapsed:.1f}s",
                    flush=True,
                )


def main() -> None:
    job_names = (
        "src:hybrid",
        "nga:hybrid_local",
        "nga:hybrid_transfer",
        "src:zero_shot",
        "nga:zero_shot",
        "src:museum_rag",
        "nga:museum_rag",
        "nga:pooled_rag",
        "src:pure_react",
        "nga:pure_react",
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="results/test-gemma4/predictions.jsonl")
    ap.add_argument("--jobs", nargs="+", choices=job_names, default=list(job_names))
    args = ap.parse_args()

    data_dir = Path("data/benchmark-printing-creators")
    test_sets = {m: read_jsonl(data_dir / f"{m}_test.jsonl") for m in ("met", "cma", "nga")}
    mem_sets = {m: read_jsonl(data_dir / f"{m}_memory.jsonl") for m in ("met", "cma", "nga")}
    test_by_key = {(r.museum, r.object_id): r for m in test_sets for r in test_sets[m]}

    matched = json.loads((data_dir / "matched_keys.json").read_text(encoding="utf-8"))
    src_keys = [tuple(k) for k in matched["src_120"]]
    nga_keys = [tuple(k) for k in matched["nga_60"]]
    src_recs = [test_by_key[k] for k in src_keys]
    nga_recs = [test_by_key[k] for k in nga_keys]
    print(f"Model: {args.model} | Matched: {len(src_recs)} Met+CMA, {len(nga_recs)} NGA", flush=True)

    # STRICT: Met+CMA source memories NEVER see NGA records.
    src_local_mem = ConventionMemory(mem_sets["met"] + mem_sets["cma"], same_museum=True)
    src_3tier_mem = ConventionMemory(mem_sets["met"] + mem_sets["cma"], same_museum=False)
    nga_local_mem = ConventionMemory(mem_sets["nga"], same_museum=True)
    nga_3tier_mem = ConventionMemory(mem_sets["met"] + mem_sets["cma"] + mem_sets["nga"], same_museum=False)
    nga_transfer_mem = src_3tier_mem  # 0 NGA records!
    creators = CreatorIndex.load(data_dir / "creator_lifespans.json")

    counter = CountingModel(Ollama(args.model))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_keys(out_path)

    dispatch = {
        "src:hybrid": ("src", "hybrid", src_recs, ChronoAgent(counter, src_3tier_mem, adaptive=True, creators=creators).predict),
        "nga:hybrid_local": ("nga", "hybrid_local", nga_recs, ChronoAgent(counter, nga_3tier_mem, adaptive=True, creators=creators).predict),
        "nga:hybrid_transfer": ("nga", "hybrid_transfer", nga_recs, ChronoAgent(counter, nga_transfer_mem, adaptive=True).predict),
        "src:zero_shot": ("src", "zero_shot", src_recs, lambda r: single_pass(counter, r, memory=None)),
        "nga:zero_shot": ("nga", "zero_shot", nga_recs, lambda r: single_pass(counter, r, memory=None)),
        "src:museum_rag": ("src", "museum_rag", src_recs, lambda r: single_pass(counter, r, memory=src_local_mem)),
        "nga:museum_rag": ("nga", "museum_rag", nga_recs, lambda r: single_pass(counter, r, memory=nga_local_mem)),
        "nga:pooled_rag": ("nga", "pooled_rag", nga_recs, lambda r: single_pass(counter, r, memory=nga_transfer_mem)),
        "src:pure_react": ("src", "pure_react", src_recs, ChronoAgent(counter, src_local_mem, adaptive=False).predict),
        "nga:pure_react": ("nga", "pure_react", nga_recs, ChronoAgent(counter, nga_local_mem, adaptive=False).predict),
    }

    for job in args.jobs:
        split, method, recs, fn = dispatch[job]
        _run_method(split, method, recs, fn, counter, out_path, done)

    # Print summary of everything in out_path
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["split"], row["method"]), []).append(row)
    print("\n=== SUMMARY ===", flush=True)
    for (sp, meth), grp in sorted(groups.items()):
        s = summarize(grp)
        print(
            f"[{sp:3s}] {meth:16s} (n={s['n']:3d}) | Cov {100*s['coverage']:5.1f}% | "
            f"Ex {100*s['exact']:5.1f}% | W5 {100*s['w5']:5.1f}% | W25 {100*s['w25']:5.1f}% | "
            f"IoU {100*s['iou']:5.1f}% | Calls {s['mean_model_calls']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
