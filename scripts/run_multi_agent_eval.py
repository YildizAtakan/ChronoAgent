"""Resumable held-out test evaluation for Multi-Agent Specialist + Verifier-Arbiter ChronoAgent.

Evaluates `AgenticChronoAgent` (Conformal Procedural Skill Compilation + Multi-Agent Specialist &
Grounded Verifier-Arbiter on the deferred hard tail) on the exact matched held-out test slices
(`src_120`, `nga_60` local, `nga_60` zero-shot transfer) for paired comparison against Zero-shot,
Static Museum RAG, Pure ReAct, and Old Hybrid in `results/test-gemma4/predictions.jsonl`.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from chronoagent.agentic import AgenticChronoAgent
from chronoagent.creators import CreatorIndex
from chronoagent.data.benchmark import expression_key
from chronoagent.data.records import Record, read_jsonl
from chronoagent.evaluation import reported_expr_type, score
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import DEFAULT_MODEL, Ollama


class CountingModel:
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
        if line.strip():
            row = json.loads(line)
            done.add((row["split"], row["method"], f"{row['museum']}:{row['object_id']}"))
    return done


def _run_slice(
    split: str, method: str, records: list[Record], agent: AgenticChronoAgent,
    counter: CountingModel, out_path: Path, done: set[tuple[str, str, str]],
) -> None:
    pending = [r for r in records if (split, method, f"{r.museum}:{r.object_id}") not in done]
    print(f"\n=== [{split}] {method}: {len(pending)} pending / {len(records)} total ===", flush=True)
    if not pending:
        return
    t_start = perf_counter()
    w5 = ex = w25 = ans = total_calls = 0
    iou_sum = 0.0
    with out_path.open("a", encoding="utf-8") as fh:
        for i, rec in enumerate(pending, 1):
            counter.reset()
            t0 = perf_counter()
            res = agent.predict(rec)
            dt = perf_counter() - t0
            s = score(rec, res)
            row = {
                "split": split, "method": method, "museum": rec.museum, "object_id": rec.object_id,
                "date_text": rec.date_text, "type": reported_expr_type(rec.date_text),
                "expression_key": expression_key(rec.date_text), "gold": [rec.begin, rec.end],
                "status": res.status, "begin": res.begin, "end": res.end, "reason": res.reason,
                "model_calls": counter.calls, "model_invocations": counter.invocations,
                "call_usage": list(counter.usage), "seconds": round(dt, 4), "trace": res.trace, **s,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done.add((split, method, f"{rec.museum}:{rec.object_id}"))
            ans += int(s["answered"])
            w5 += int(s["w5"])
            ex += int(s["exact"])
            w25 += int(s["w25"])
            iou_sum += float(s["iou"])
            total_calls += counter.calls
            if i % 10 == 0 or i == len(pending):
                print(
                    f"  [{i:3d}/{len(pending):3d}] Ans {ans}/{i} | Ex {100*ex/i:4.1f}% | "
                    f"W5 {100*w5/i:4.1f}% | W25 {100*w25/i:4.1f}% | IoU {100*iou_sum/i:4.1f}% | "
                    f"Calls {total_calls/i:.2f} | {perf_counter()-t_start:.1f}s",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="results/test-gemma4/multi_agent_predictions.jsonl")
    args = ap.parse_args()

    data_dir = Path("data/benchmark-printing-creators")
    test_sets = {m: read_jsonl(data_dir / f"{m}_test.jsonl") for m in ("met", "cma", "nga")}
    mem_sets = {m: read_jsonl(data_dir / f"{m}_memory.jsonl") for m in ("met", "cma", "nga")}
    test_by_key = {(r.museum, r.object_id): r for m in test_sets for r in test_sets[m]}

    matched = json.loads((data_dir / "matched_keys.json").read_text(encoding="utf-8"))
    src_recs = [test_by_key[tuple(k)] for k in matched["src_120"]]
    nga_recs = [test_by_key[tuple(k)] for k in matched["nga_60"]]

    src_3tier_mem = ConventionMemory(mem_sets["met"] + mem_sets["cma"], same_museum=False)
    nga_3tier_mem = ConventionMemory(mem_sets["met"] + mem_sets["cma"] + mem_sets["nga"], same_museum=False)
    creators = CreatorIndex.load(data_dir / "creator_lifespans.json")

    counter = CountingModel(Ollama(args.model, output_tokens=160))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_keys(out_path)

    jobs = [
        ("src", "multi_agent_hybrid", src_recs, AgenticChronoAgent(counter, src_3tier_mem, skill_bypass=True, creators=creators)),
        ("nga", "multi_agent_local", nga_recs, AgenticChronoAgent(counter, nga_3tier_mem, skill_bypass=True, creators=creators)),
        ("nga", "multi_agent_transfer", nga_recs, AgenticChronoAgent(counter, src_3tier_mem, skill_bypass=True, creators=creators)),
    ]
    for split, method, recs, agent in jobs:
        _run_slice(split, method, recs, agent, counter, out_path, done)


if __name__ == "__main__":
    main()
