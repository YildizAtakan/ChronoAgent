"""Evaluate ChronoAgent (Gemma 4 12B IT QAT) on the locked 900-record held-out test set.

Computes and writes `results/heldout-eval.json`:
1. Zero-LLM Convention Induction (same-museum & 3-tier Dept->Museum->Pooled) on all 900 records.
2. Zero-shot Cross-Museum Transfer (Met+CMA memory -> NGA test) vs. Local NGA Adaptation.
3. Selective Prediction Risk-Coverage curve & AURC across Wilson LCB thresholds tau on 900 records.
4. Hierarchical Scope Ablation across all 900 test records.
5. Few-Shot Institutional Adaptation Curve (NGA 300 test, 5 seeds, 0 LLM).
6. Single-model Gemma 4 12B paired evaluation (120 Met+CMA + 60 NGA) with 5,000-resample
   expression-clustered paired bootstrap 95% CIs, exact two-sided McNemar p-values, and
   per-expression-type W5 breakdown.
"""

import argparse
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import stdev
from time import perf_counter

from chronoagent.data.benchmark import expression_key
from chronoagent.data.records import Record, read_jsonl
from chronoagent.evaluation import score
from chronoagent.evidence import Result
from chronoagent.induction import ConventionInducer
from chronoagent.ollama import DEFAULT_MODEL
from chronoagent.template import extract_template_and_anchors


def _eval_inducer(
    inducer: ConventionInducer, records: list[Record], *, min_lcb: float = 0.50,
    scopes: frozenset[str] | None = None, layers: frozenset[str] | None = None,
) -> dict:
    n = len(records)
    ans = exact = w5 = w25 = 0
    iou_sum = mae_sum = 0.0
    t0 = perf_counter()
    for rec in records:
        induced = inducer.induce(rec, min_lcb=min_lcb, scopes=scopes, layers=layers)
        if induced is None:
            continue
        s = score(rec, Result("predicted", induced.bounds[0], induced.bounds[1], "", []))
        ans += 1
        exact += int(s["exact"])
        w5 += int(s["w5"])
        w25 += int(s["w25"])
        iou_sum += s["iou"]
        mae_sum += (abs(induced.bounds[0] - rec.begin) + abs(induced.bounds[1] - rec.end)) / 2
    elapsed = perf_counter() - t0
    return {
        "n": n, "answered": ans,
        "coverage": ans / n if n else 0.0,
        "exact": exact / n if n else 0.0,
        "exact_answered": exact / ans if ans else None,
        "w5": w5 / n if n else 0.0,
        "w5_answered": w5 / ans if ans else None,
        "w25": w25 / n if n else 0.0,
        "iou": iou_sum / n if n else 0.0,
        "mae_answered": mae_sum / ans if ans else None,
        "ms_per_record": 1000 * elapsed / n if n else 0.0,
    }


def _pct(value: float | None) -> str:
    return f"{100 * value:5.1f}%" if value is not None else "  n/a"


def _fmt_mae(value: float | None) -> str:
    return f"{value:.2f}y" if value is not None else "n/a"


def _paired_bootstrap_ci(diffs_by_cluster: dict[str, list[float]], n_boot: int = 5000, seed: int = 13) -> tuple[float, float, float]:
    rng = random.Random(seed)
    keys = sorted(diffs_by_cluster)
    k = len(keys)
    total_vals = sum(len(vals) for vals in diffs_by_cluster.values())
    if k == 0 or total_vals == 0:
        return 0.0, 0.0, 0.0
    obs = sum(v for vals in diffs_by_cluster.values() for v in vals) / total_vals
    samples = []
    for _ in range(n_boot):
        num = den = 0.0
        for _ in range(k):
            vals = diffs_by_cluster[keys[rng.randrange(k)]]
            num += sum(vals)
            den += len(vals)
        samples.append(num / den)
    samples.sort()
    return obs, samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def _mcnemar_exact_p(a_hits: list[int], b_hits: list[int]) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs."""
    b = sum(1 for x, y in zip(a_hits, b_hits, strict=True) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_hits, b_hits, strict=True) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p_tail = sum(comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * p_tail)


def _compute_aurc(inducer: ConventionInducer, records: list[Record]) -> dict:
    """Compute selective risk-coverage AURC on induced records sorted by Wilson 95% LCB."""
    scored = []
    for rec in records:
        induced = inducer.induce(rec, min_lcb=0.0)
        if induced is None:
            continue
        s = score(rec, Result("predicted", induced.bounds[0], induced.bounds[1], "", []))
        scored.append((induced.lcb, 1 - int(s["w5"])))
    scored.sort(key=lambda pair: -pair[0])
    n = len(scored)
    errs = 0
    risks = []
    for i, (_, err) in enumerate(scored, 1):
        errs += err
        risks.append(errs / i)
    aurc = sum(risks) / n if n else 0.0
    # E-AURC subtracts optimal oracle AURC
    total_err = errs
    oracle_risks = [0.0] * (n - total_err) + [(i + 1) / (n - total_err + i + 1) for i in range(total_err)]
    oracle_aurc = sum(oracle_risks) / n if n else 0.0
    return {"induced_n": n, "aurc": aurc, "oracle_aurc": oracle_aurc, "e_aurc": aurc - oracle_aurc}


def _conformal_selective_risk(
    inducer: ConventionInducer,
    cal_records: list[Record],
    test_records: list[Record],
    *,
    alphas: tuple[float, ...] = (0.05, 0.10),
    delta: float = 0.05,
) -> list[dict]:
    """Split-conformal selective risk control (exact binomial Learn-then-Test on dev -> test)."""
    def _pairs(recs: list[Record]) -> list[tuple[float, int]]:
        out = []
        for rec in recs:
            ind = inducer.induce(rec, min_lcb=0.0)
            if ind is not None:
                err = 1 - int(score(rec, Result("predicted", ind.bounds[0], ind.bounds[1], "", []))["w5"])
                out.append((ind.lcb, err))
        return out

    cal_pairs, test_pairs = _pairs(cal_records), _pairs(test_records)
    grid = [round(i * 0.02, 2) for i in range(46)]  # 0.00 .. 0.90
    results = []
    for alpha in alphas:
        chosen_tau: float | None = None
        cal_risk = cal_cov = 0.0
        for tau in grid:
            sel = [err for lcb, err in cal_pairs if lcb >= tau]
            n_sel = len(sel)
            if n_sel < 10:
                continue
            k_err = sum(sel)
            # Exact one-sided binomial p-value for H0: true selective risk > alpha
            pval = sum(comb(n_sel, i) * (alpha ** i) * ((1.0 - alpha) ** (n_sel - i)) for i in range(k_err + 1))
            if pval <= delta:
                chosen_tau = tau
                cal_risk, cal_cov = k_err / n_sel, n_sel / len(cal_records)
                break
        if chosen_tau is None:
            results.append({"alpha": alpha, "delta": delta, "tau_hat": None, "achieved": False})
            continue
        t_sel = [err for lcb, err in test_pairs if lcb >= chosen_tau]
        t_risk = sum(t_sel) / len(t_sel) if t_sel else 0.0
        t_cov = len(t_sel) / len(test_records)
        results.append({
            "alpha": alpha, "delta": delta, "tau_hat": chosen_tau,
            "cal_cov": cal_cov, "cal_risk": cal_risk,
            "test_cov": t_cov, "test_risk": t_risk, "achieved": t_risk <= alpha,
        })
    return results


def _summarize_group(rows: dict[tuple[str, str], dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "coverage": 0.0, "exact": 0.0, "w5": 0.0, "w5_answered": None,
            "w25": 0.0, "iou": 0.0, "zero_llm_share": 0.0, "mean_model_calls": 0.0,
        }
    vals = list(rows.values())
    ans = sum(r["answered"] for r in vals)
    return {
        "n": n,
        "coverage": ans / n,
        "exact": sum(r["exact"] for r in vals) / n,
        "w5": sum(r["w5"] for r in vals) / n,
        "w5_answered": sum(r["w5"] for r in vals) / ans if ans else None,
        "w25": sum(r["w25"] for r in vals) / n,
        "iou": sum(r["iou"] for r in vals) / n,
        "zero_llm_share": sum(1 for r in vals if r["calls"] == 0) / n,
        "mean_model_calls": sum(r["calls"] for r in vals) / n,
    }


def _derive_ind_plus_rag(
    inducer: ConventionInducer, test_by_key: dict[tuple[str, str], Record], rag_rows: dict[tuple[str, str], dict],
) -> dict[tuple[str, str], dict]:
    """Derive Induction + Museum RAG ablation from paired RAG predictions with zero extra LLM calls."""
    out = {}
    for key, base in rag_rows.items():
        rec = test_by_key[key]
        induced = inducer.induce(rec, min_lcb=0.50)
        if induced is not None:
            s = score(rec, Result("predicted", induced.bounds[0], induced.bounds[1], "", []))
            out[key] = {
                "answered": 1, "exact": int(s["exact"]), "w5": int(s["w5"]), "w25": int(s["w25"]),
                "iou": float(s["iou"]), "calls": 0, "expr": base["expr"], "type": base["type"],
            }
        else:
            out[key] = dict(base)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/benchmark-printing-creators"))
    ap.add_argument("--predictions", type=Path, default=Path("results/test-gemma4/predictions.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/heldout-eval.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    data_dir = args.data_dir
    dev_sets = {m: read_jsonl(data_dir / f"{m}_dev.jsonl") for m in ("met", "cma", "nga")}
    test_sets = {m: read_jsonl(data_dir / f"{m}_test.jsonl") for m in ("met", "cma", "nga")}
    mem_sets = {m: read_jsonl(data_dir / f"{m}_memory.jsonl") for m in ("met", "cma", "nga")}
    all_dev = dev_sets["met"] + dev_sets["cma"] + dev_sets["nga"]
    all_recs = test_sets["met"] + test_sets["cma"] + test_sets["nga"]
    all_mem = mem_sets["met"] + mem_sets["cma"] + mem_sets["nga"]
    test_by_key = {(r.museum, r.object_id): r for r in all_recs}

    pre_by_mus = {
        m: [(rec, *extract_template_and_anchors(rec.date_text), expression_key(rec.date_text)) for rec in mem_sets[m]]
        for m in ("met", "cma", "nga")
    }
    all_pre = pre_by_mus["met"] + pre_by_mus["cma"] + pre_by_mus["nga"]
    src_pre = pre_by_mus["met"] + pre_by_mus["cma"]
    ind_local = ConventionInducer(all_mem, same_museum=True, preindexed=all_pre)
    ind_hier3 = ConventionInducer(all_mem, same_museum=False, preindexed=all_pre)
    ind_src_only = ConventionInducer(mem_sets["met"] + mem_sets["cma"], same_museum=False, preindexed=src_pre)

    # 1. Zero-LLM 900-record evaluation
    local_met_cma = _eval_inducer(ind_local, test_sets["met"] + test_sets["cma"])
    hier3_met_cma = _eval_inducer(ind_hier3, test_sets["met"] + test_sets["cma"])
    local_nga = _eval_inducer(ind_local, test_sets["nga"])
    hier3_nga = _eval_inducer(ind_hier3, test_sets["nga"])
    transfer_nga = _eval_inducer(ind_src_only, test_sets["nga"])
    all_local = _eval_inducer(ind_local, all_recs)
    all_hier3 = _eval_inducer(ind_hier3, all_recs)

    print("=== 1. Zero-LLM Wilson 95% LCB Induction (tau=0.50, 900 Held-Out Test Records) ===")
    for label, s in [
        ("Met+CMA (600) Local (Dept->Mus)  ", local_met_cma),
        ("Met+CMA (600) 3-Tier (+Pooled)   ", hier3_met_cma),
        ("NGA (300) Transfer (0 NGA ex.)   ", transfer_nga),
        ("NGA (300) Local (Dept->Mus)      ", local_nga),
        ("NGA (300) 3-Tier (+Pooled)       ", hier3_nga),
        ("ALL (900) Local (Dept->Mus)      ", all_local),
        ("ALL (900) 3-Tier (+Pooled)       ", all_hier3),
    ]:
        print(
            f"{label} | Cov {_pct(s['coverage'])} | Exact {_pct(s['exact'])} | "
            f"W5 {_pct(s['w5'])} (|Ans {_pct(s['w5_answered'])}) | W25 {_pct(s['w25'])} | "
            f"IoU {_pct(s['iou'])} | MAE {_fmt_mae(s['mae_answered'])} | {s['ms_per_record']:.2f}ms"
        )

    # 2. Risk-Coverage Curve + AURC
    print("\n=== 2. Wilson 95% LCB Risk-Coverage Curve & AURC (All 900 Test Records, 3-Tier, 0 LLM) ===")
    rc_curve = []
    for tau in (0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.40):
        row = _eval_inducer(ind_hier3, all_recs, min_lcb=tau)
        rc_curve.append({"tau": tau, **row})
        print(
            f"tau={tau:.2f} | Cov {_pct(row['coverage'])} | W5|Ans {_pct(row['w5_answered'])} | "
            f"Exact|Ans {_pct(row['exact_answered'])} | Overall W5 {_pct(row['w5'])}"
        )
    aurc = _compute_aurc(ind_hier3, all_recs)
    cal_ok = all(r["w5_answered"] is not None and r["w5_answered"] >= r["tau"] for r in rc_curve)
    min_margin = min((r["w5_answered"] - r["tau"]) for r in rc_curve if r["w5_answered"] is not None)
    print(f"Selective AURC (n={aurc['induced_n']}): AURC={aurc['aurc']:.4f}, Oracle={aurc['oracle_aurc']:.4f}, E-AURC={aurc['e_aurc']:.4f}")
    print(f"Wilson LCB Guarantee (W5|Ans >= tau across all tau): {'VERIFIED' if cal_ok else 'VIOLATED'} (min margin={100*min_margin:+.1f} pp)")
    conformal_rc = _conformal_selective_risk(ind_hier3, all_dev, all_recs)
    for row_c in conformal_rc:
        if row_c["tau_hat"] is not None:
            status = "SATISFIED" if row_c["achieved"] else "EXCEEDED"
            print(
                f"Split-Conformal Risk Control (alpha={row_c['alpha']:.2f}, delta={row_c['delta']:.2f}): "
                f"tau_hat={row_c['tau_hat']:.2f} | Cal risk={100*row_c['cal_risk']:.1f}% | "
                f"Test Cov={100*row_c['test_cov']:.1f}%, Test Risk={100*row_c['test_risk']:.1f}% [{status}]"
            )

    # 3. Scope Ablation
    print("\n=== 3. Hierarchical Scope Ablation (All 900 Test Records, tau=0.50) ===")
    ab_dept = _eval_inducer(ind_local, all_recs, scopes=frozenset({"department"}))
    ab_mus = _eval_inducer(ind_local, all_recs, scopes=frozenset({"museum"}))
    ab_pool = _eval_inducer(ind_hier3, all_recs, scopes=frozenset({"pooled"}))
    for name, s in [
        ("Department only", ab_dept),
        ("Museum only (no dept)", ab_mus),
        ("Pooled only", ab_pool),
        ("Hierarchical (Dept->Museum)", all_local),
        ("3-Tier (Dept->Museum->Pooled)", all_hier3),
    ]:
        print(
            f"{name:30s} | Cov {_pct(s['coverage'])} | Exact {_pct(s['exact'])} | "
            f"W5 {_pct(s['w5'])} | W5|Ans {_pct(s['w5_answered'])}"
        )

    print("\n=== 3b. Compositional Layer Ablation (All 900 Test Records, 3-Tier, tau=0.50) ===")
    layer_ablation = {}
    for key_l, name, active_layers in [
        ("direct", "Direct typed-slot only", frozenset({"direct"})),
        ("plus_gloss", "+ Gloss skeleton", frozenset({"direct", "gloss"})),
        ("plus_event", "+ Event policy (printed/cast)", frozenset({"direct", "gloss", "event"})),
        ("plus_compound", "+ Compound span (A or/to B)", frozenset({"direct", "gloss", "event", "compound"})),
        ("full", "Full (+ epistemic hedge)", None),
    ]:
        ev = _eval_inducer(ind_hier3, all_recs, min_lcb=0.50, layers=active_layers)
        layer_ablation[key_l] = {"coverage": ev["coverage"], "exact": ev["exact"], "w5": ev["w5"], "w5_answered": ev["w5_answered"] or 0.0}
        print(f"{name:30s} | Cov {_pct(ev['coverage'])} | Exact {_pct(ev['exact'])} | W5 {_pct(ev['w5'])} | W5|Ans {_pct(ev['w5_answered'])}")

    # 4. Few-Shot Institutional Adaptation Curve (NGA 300 test, 5 seeds)
    print("\n=== 4. Few-Shot Institutional Adaptation Curve (NGA 300 test, 0 LLM, 5 seeds) ===")
    nga_pre = pre_by_mus["nga"]
    few_shot = []
    for n_local in (0, 50, 100, 250, 500, 1000, 2500, len(nga_pre)):
        seeds = (0,) if n_local in (0, len(nga_pre)) else (11, 13, 17, 19, 23)
        covs, exs, w5s, w5as = [], [], [], []
        for sd in seeds:
            rng = random.Random(sd)
            sub_pre = [] if n_local == 0 else (nga_pre if n_local == len(nga_pre) else rng.sample(nga_pre, n_local))
            ev = _eval_inducer(ConventionInducer([], same_museum=False, preindexed=src_pre + sub_pre), test_sets["nga"])
            covs.append(ev["coverage"])
            exs.append(ev["exact"])
            w5s.append(ev["w5"])
            w5as.append(ev["w5_answered"])
        row_fs = {
            "n_local": n_local,
            "coverage": sum(covs) / len(covs),
            "exact": sum(exs) / len(exs),
            "exact_sd": stdev(exs) if len(exs) > 1 else 0.0,
            "w5": sum(w5s) / len(w5s),
            "w5_sd": stdev(w5s) if len(w5s) > 1 else 0.0,
            "w5_answered": sum(w5as) / len(w5as),
        }
        few_shot.append(row_fs)
        print(
            f"  N_local={n_local:5d} | Cov {100*row_fs['coverage']:5.1f}% | Exact {100*row_fs['exact']:5.1f}%±{100*row_fs['exact_sd']:3.1f} | "
            f"W5 {100*row_fs['w5']:5.1f}%±{100*row_fs['w5_sd']:3.1f} | W5|Ans {100*row_fs['w5_answered']:5.1f}%"
        )

    # 5. Live Single-Model Gemma 4 12B Paired Benchmark (120 Met+CMA + 60 NGA)
    pred_paths = [args.predictions, args.predictions.with_name("multi_agent_predictions.jsonl")]
    by_sm: dict[tuple[str, str], dict[tuple[str, str], dict]] = defaultdict(dict)
    for pred_path in pred_paths:
        if not pred_path.exists():
            continue
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_sm[(r["split"], r["method"])][(r["museum"], r["object_id"])] = {
                "answered": int(bool(r["answered"])),
                "exact": int(bool(r["exact"])),
                "w5": int(bool(r["w5"])),
                "w25": int(bool(r["w25"])),
                "iou": float(r["iou"]),
                "calls": int(r["model_calls"]),
                "expr": r["expression_key"],
                "type": r["type"],
            }

    if ("src", "museum_rag") in by_sm and len(by_sm[("src", "museum_rag")]) == 120:
        by_sm[("src", "ind_plus_rag")] = _derive_ind_plus_rag(ind_src_only, test_by_key, by_sm[("src", "museum_rag")])
    if ("nga", "museum_rag") in by_sm and len(by_sm[("nga", "museum_rag")]) == 60:
        by_sm[("nga", "ind_plus_rag")] = _derive_ind_plus_rag(ind_hier3, test_by_key, by_sm[("nga", "museum_rag")])

    print("\n=== 5. Single-Model Gemma 4 12B IT QAT Paired Test Results ===")
    gemma_summary = {}
    for (sp, meth), rows in sorted(by_sm.items()):
        s = _summarize_group(rows)
        gemma_summary[f"{sp}:{meth}"] = s
        print(
            f"[{sp:3s}] {meth:16s} (n={s['n']:3d}) | Cov {100*s['coverage']:5.1f}% | Ex {100*s['exact']:5.1f}% | "
            f"W5 {100*s['w5']:5.1f}% | W25 {100*s['w25']:5.1f}% | IoU {100*s['iou']:5.1f}% | "
            f"0-LLM {100*s['zero_llm_share']:4.1f}% | Calls {s['mean_model_calls']:.2f}"
        )

    print("\n=== 6. Clustered Paired Bootstrap 95% CIs & Exact McNemar p-values ===")
    comparisons = [
        ("Met+CMA: Hybrid vs Zero-shot", ("src", "hybrid"), ("src", "zero_shot")),
        ("Met+CMA: Hybrid vs MusRAG   ", ("src", "hybrid"), ("src", "museum_rag")),
        ("Met+CMA: Hybrid vs PureReAct", ("src", "hybrid"), ("src", "pure_react")),
        ("Met+CMA: MultiA vs Zero-shot", ("src", "multi_agent_hybrid"), ("src", "zero_shot")),
        ("Met+CMA: MultiA vs MusRAG   ", ("src", "multi_agent_hybrid"), ("src", "museum_rag")),
        ("Met+CMA: MultiA vs PureReAct", ("src", "multi_agent_hybrid"), ("src", "pure_react")),
        ("Met+CMA: MultiA vs Hybrid   ", ("src", "multi_agent_hybrid"), ("src", "hybrid")),
        ("NGA:     Hybrid vs Zero-shot", ("nga", "hybrid_local"), ("nga", "zero_shot")),
        ("NGA:     Hybrid vs MusRAG   ", ("nga", "hybrid_local"), ("nga", "museum_rag")),
        ("NGA:     Hybrid vs PureReAct", ("nga", "hybrid_local"), ("nga", "pure_react")),
        ("NGA:     MultiA vs MusRAG   ", ("nga", "multi_agent_local"), ("nga", "museum_rag")),
        ("NGA-Xfr: Hybrid vs PoolRAG  ", ("nga", "hybrid_transfer"), ("nga", "pooled_rag")),
        ("NGA-Xfr: MultiA vs PoolRAG  ", ("nga", "multi_agent_transfer"), ("nga", "pooled_rag")),
    ]
    ci_results = {}
    for label, ka, kb in comparisons:
        if ka not in by_sm or kb not in by_sm or set(by_sm[ka]) != set(by_sm[kb]):
            continue
        a, b = by_sm[ka], by_sm[kb]
        keys_ord = sorted(a)
        entry = {}
        for metric in ("w5", "exact", "calls"):
            cl = defaultdict(list)
            for k in keys_ord:
                cl[a[k]["expr"]].append(a[k][metric] - b[k][metric])
            obs, lo, hi = _paired_bootstrap_ci(cl)
            scale = 100 if metric != "calls" else 1
            p_str = ""
            pval = None
            if metric in ("w5", "exact"):
                pval = _mcnemar_exact_p([a[k][metric] for k in keys_ord], [b[k][metric] for k in keys_ord])
                p_str = f"  p={pval:.4g}"
            entry[metric] = {"diff": obs, "ci95": [lo, hi], "mcnemar_p": pval}
            print(f"{label} ({metric:5s}): {scale*obs:+6.2f}  95% CI [{scale*lo:+6.2f}, {scale*hi:+6.2f}]{p_str}")
        ci_results[label.strip()] = entry

    per_type = {}
    if ("src", "hybrid") in by_sm:
        print("\n=== 7. Per-Expression-Type W5 on Met+CMA (120) ===")
        by_t = defaultdict(list)
        for k, v in by_sm[("src", "hybrid")].items():
            by_t[v["type"]].append(k)
        for t in sorted(by_t):
            ks = by_t[t]
            row_t: dict[str, int | float] = {"n": len(ks)}
            parts = []
            for m in ("zero_shot", "museum_rag", "pure_react", "hybrid", "multi_agent_hybrid"):
                if ("src", m) in by_sm and all(k in by_sm[("src", m)] for k in ks):
                    w = sum(by_sm[("src", m)][k]["w5"] for k in ks) / len(ks)
                    row_t[m] = w
                    parts.append(f"{m}={100*w:5.1f}%")
            per_type[t] = row_t
            print(f"  {t:18s} (n={len(ks):2d}): " + "  ".join(parts))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "model": args.model,
        "zero_llm": {
            "local_met_cma": local_met_cma, "hier3_met_cma": hier3_met_cma,
            "transfer_nga": transfer_nga, "local_nga": local_nga, "hier3_nga": hier3_nga,
            "all_local": all_local, "all_hier3": all_hier3,
        },
        "risk_coverage_900": rc_curve,
        "aurc_900": aurc,
        "calibration_900": {"guarantee_verified": cal_ok, "min_margin": round(min_margin, 4)},
        "conformal_risk_control_900": conformal_rc,
        "ablation_900": {"dept": ab_dept, "museum": ab_mus, "pooled": ab_pool, "hier2": all_local, "hier3": all_hier3},
        "layer_ablation_900": layer_ablation,
        "few_shot_nga_300": few_shot,
        "gemma4_paired": gemma_summary,
        "paired_cis": ci_results,
        "per_type_src_120": per_type,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
