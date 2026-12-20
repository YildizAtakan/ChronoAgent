"""Zero-LLM catalog QA anomaly auditing and human-auditable rule export."""

from typing import Any

from chronoagent.data.records import Record
from chronoagent.induction import ConventionInducer, wilson_lower


def audit_catalogue(
    inducer: ConventionInducer,
    records: list[Record],
    *,
    min_lcb: float = 0.75,
    min_discrepancy: int = 25,
    limit: int = 20,
) -> dict[str, Any]:
    """Flag records whose stored bounds contradict high-confidence induced museum conventions."""
    if limit < 0 or min_discrepancy < 0 or not 0.0 <= min_lcb <= 1.0:
        raise ValueError("limit/min_discrepancy must be nonnegative and min_lcb in [0.0, 1.0]")
    checked = 0
    flagged: list[dict[str, Any]] = []
    for rec in records:
        induced = inducer.induce(rec, min_lcb=min_lcb)
        if induced is None:
            continue
        checked += 1
        discrepancy = max(abs(rec.begin - induced.bounds[0]), abs(rec.end - induced.bounds[1]))
        if discrepancy >= min_discrepancy:
            flagged.append({
                "museum": rec.museum,
                "object_id": rec.object_id,
                "department": rec.department,
                "date_text": rec.date_text,
                "stored": [rec.begin, rec.end],
                "induced": list(induced.bounds),
                "discrepancy_years": discrepancy,
                "wilson_lcb": round(induced.lcb, 3),
                "peer_count": induced.peer_count,
                "scope": induced.scope,
                "rules": [induced.begin_rule, induced.end_rule],
            })
    flagged.sort(key=lambda row: (-row["wilson_lcb"], -row["discrepancy_years"], row["object_id"]))
    return {
        "total_records": len(records),
        "min_lcb": min_lcb,
        "min_discrepancy": min_discrepancy,
        "high_confidence_checked": checked,
        "anomalies_found": len(flagged),
        "top_anomalies": flagged[:limit],
    }


def export_museum_rules(
    inducer: ConventionInducer,
    museum: str,
    *,
    min_lcb: float = 0.60,
    min_anchors: int = 5,
    limit: int = 15,
) -> dict[str, Any]:
    """Export a human-auditable institutional style guide of Wilson-verified conventions."""
    if limit < 0 or min_anchors < 1 or not 0.0 <= min_lcb <= 1.0:
        raise ValueError("limit must be nonnegative, min_anchors >= 1, and min_lcb in [0.0, 1.0]")
    template_rules: list[dict[str, Any]] = []
    for pat, bucket in inducer.museum_buckets(museum):
        if len(bucket) < min_anchors:
            continue
        uniq = sorted(bucket, key=lambda p: (p.anchors, p.rep.object_id))
        ref_anc = uniq[0].anchors
        b_lcb, b_rate, _, b_rule = inducer.best_endpoint(uniq, ref_anc, is_begin=True)
        e_lcb, e_rate, _, e_rule = inducer.best_endpoint(uniq, ref_anc, is_begin=False)
        lcb = min(b_lcb, e_lcb)
        if lcb < min_lcb:
            continue
        template_rules.append({
            "template": " ".join(pat),
            "distinct_anchors": len(uniq),
            "begin_rule": b_rule,
            "end_rule": e_rule,
            "agreement": round(min(b_rate, e_rate), 3),
            "wilson_lcb": round(lcb, 3),
            "example": uniq[len(uniq) // 2].rep.date_text,
        })
    template_rules.sort(key=lambda r: (-r["distinct_anchors"], -r["wilson_lcb"], r["template"]))

    event_policies: list[dict[str, Any]] = []
    for verb, rows in inducer.museum_events(museum):
        if len(rows) < 3:
            continue
        n = len(rows)
        modes = [
            ("primary", sum(r[0] for r in rows)),
            ("span", sum(r[1] for r in rows)),
            ("secondary", sum(r[2] for r in rows)),
        ]
        best_mode, k_best = max(modes, key=lambda item: item[1])
        lcb = wilson_lower(k_best, n)
        if lcb >= min_lcb:
            event_policies.append({
                "verb": verb,
                "policy": best_mode,
                "support": n,
                "agreement": round(k_best / n, 3),
                "wilson_lcb": round(lcb, 3),
            })

    return {
        "museum": museum,
        "min_lcb": min_lcb,
        "min_anchors": min_anchors,
        "total_template_rules": len(template_rules),
        "template_rules": template_rules[:limit],
        "event_policies": event_policies,
    }


def _trunc(text: str, width: int) -> str:
    return text[:width] + (".." if len(text) > width else "")


def format_audit_report(report: dict[str, Any]) -> str:
    """Render a compact, curator-friendly terminal table for an audit_catalogue report."""
    rows = [
        (
            f"{row['museum'].upper()} #{row['object_id']}"[:14],
            _trunc(row["date_text"], 26),
            f"[{row['stored'][0]}, {row['stored'][1]}]",
            f"[{row['induced'][0]}, {row['induced'][1]}]",
            f"{row['discrepancy_years']:,}y",
            f"{row['wilson_lcb']:.2f}",
        )
        for row in report["top_anomalies"]
    ]
    w_st = max([15, *(len(r[2]) for r in rows)])
    w_in = max([15, *(len(r[3]) for r in rows)])
    w_gap = max([5, *(len(r[4]) for r in rows)])
    header = f"{'Record':<14} {'Date Text':<28} {'Stored':<{w_st}} {'Induced':<{w_in}} {'Gap':>{w_gap}} {'LCB':>5}"
    lines = [
        f"ChronoAgent Audit — {report['anomalies_found']:,} anomalies "
        f"(checked {report['high_confidence_checked']:,}/{report['total_records']:,} at LCB>={report['min_lcb']:.2f}, "
        f"gap>={report['min_discrepancy']}y)",
        header,
        "─" * len(header),
    ]
    if not rows:
        lines.append("(no anomalies found)")
    for rec_id, text, stored, induced, gap, lcb in rows:
        lines.append(f"{rec_id:<14} {text:<28} {stored:<{w_st}} {induced:<{w_in}} {gap:>{w_gap}} {lcb:>5}")
    return "\n".join(lines)


def format_rules_report(report: dict[str, Any]) -> str:
    """Render a compact, curator-friendly terminal style card for export_museum_rules."""
    rows = [
        (
            _trunc(r["template"], 24),
            f"{r['distinct_anchors']:,}",
            r["begin_rule"],
            r["end_rule"],
            f"{100 * r['agreement']:.1f}%",
            f"{r['wilson_lcb']:.2f}",
            _trunc(r["example"], 24),
        )
        for r in report["template_rules"]
    ]
    w_tpl = max([24, *(len(r[0]) for r in rows)])
    w_anc = max([7, *(len(r[1]) for r in rows)])
    w_beg = max([8, *(len(r[2]) for r in rows)])
    w_end = max([8, *(len(r[3]) for r in rows)])
    header = f"{'Template':<{w_tpl}} {'Anchors':>{w_anc}} {'Begin':<{w_beg}} {'End':<{w_end}} {'Agree':>6} {'LCB':>5}  Example"
    lines = [
        f"ChronoAgent Style Guide — {report['museum'].upper()} "
        f"(LCB>={report['min_lcb']:.2f}, anchors>={report['min_anchors']})",
        header,
        "─" * len(header),
    ]
    if not rows:
        lines.append("(no template rules met thresholds)")
    for tpl, anc, beg, end, agr, lcb, ex in rows:
        lines.append(f"{tpl:<{w_tpl}} {anc:>{w_anc}} {beg:<{w_beg}} {end:<{w_end}} {agr:>6} {lcb:>5}  {ex}")
    if report["event_policies"]:
        lines.append("\nEvent Policies:")
        lines.extend(
            f"  {e['verb']:<10} -> {e['policy']:<9} (n={e['support']}, agree={100*e['agreement']:.1f}%, LCB={e['wilson_lcb']:.2f})"
            for e in report["event_policies"]
        )
    return "\n".join(lines)
