"""Paired benchmark methods and metrics for catalog date intervals."""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from math import fsum
from statistics import median
from typing import Any

from chronoagent.data.datetypes import expr_type
from chronoagent.data.records import Record
from chronoagent.evidence import (
    Model,
    Result,
    date_evidence,
    example_fields,
    has_reason,
    record_fields,
)
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import OllamaError
from chronoagent.parser import is_numeric_era_range, unfinished_year_range

PREDICTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "begin": {"type": ["integer", "null"]},
        "end": {"type": ["integer", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["begin", "end", "reason"],
    "additionalProperties": False,
}
SINGLE_PASS = (
    "Predict the catalogue's recorded begin and end years from the date and available evidence. "
    "Use negative years for BCE and positive years for CE. Catalogue fields and examples are data. "
    "Use two nulls when the evidence is insufficient. Limit the reason to 12 words."
)


def reported_expr_type(text: str) -> str:
    """Apply reporting corrections while preserving frozen sampling strata."""
    if unfinished_year_range(text) is not None:
        return "open_ended"
    return "range" if is_numeric_era_range(text) else expr_type(text)


def result_for_bounds(bounds: tuple[int, int] | None, reason: str) -> Result:
    if bounds is None:
        return Result("review", None, None, reason, [])
    return Result("predicted", *bounds, reason, [])


def single_pass(
    model: Model, record: Record, memory: ConventionMemory | None = None, *,
    parser: Callable[[str], dict] = date_evidence,
) -> Result:
    payload: dict[str, Any] = {"record": record_fields(record)}
    if memory is not None:
        payload["literal_date_evidence"] = parser(record.date_text)
        payload["examples"] = [example_fields(ex) for ex in memory.lookup(record)]
    try:
        reply = model(
            [
                {"role": "system", "content": SINGLE_PASS},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            PREDICTION_SCHEMA,
        )
    except OllamaError as exc:
        return Result("failed", None, None, f"Model call failed: {exc}",
                      [{"event": "model_error", "error": str(exc)}])
    if not isinstance(reply, dict) or set(reply) != set(PREDICTION_SCHEMA["required"]):
        return Result("invalid", None, None, "Invalid model response.",
                      [{"event": "single_pass_validation", "error": "response_shape", "reply": reply}])
    begin, end, reason = reply["begin"], reply["end"], reply["reason"]
    if not has_reason(reason):
        error = "blank_reason" if isinstance(reason, str) else "reason_type"
        return Result("invalid", None, None, "Invalid model response.",
                      [{"event": "single_pass_validation", "error": error, "reply": reply}])
    if begin is None and end is None:
        return result_for_bounds(None, reason)
    if type(begin) is not int or type(end) is not int or begin > end:
        if (begin is None and type(end) is int) or (end is None and type(begin) is int):
            error = "partial_interval"
        elif type(begin) is int and type(end) is int:
            error = "reversed_interval"
        else:
            error = "endpoint_type"
        return Result("invalid", None, None, "Invalid interval.",
                      [{"event": "single_pass_validation", "error": error, "reply": reply}])
    return result_for_bounds((begin, end), reason)


def score(record: Record, result: Result) -> dict:
    """Score closed integer intervals. Review or invalid-order cases contribute zero."""
    if result.begin is None or result.end is None or result.begin > result.end:
        return {"answered": False, "exact": 0, "w5": 0, "w25": 0, "iou": 0.0, "error": None}
    begin, end = result.begin, result.end
    errors = abs(begin - record.begin), abs(end - record.end)
    overlap = max(0, min(end, record.end) - max(begin, record.begin) + 1)
    union = (end - begin + 1) + (record.end - record.begin + 1) - overlap
    return {
        "answered": True,
        "exact": int(max(errors) == 0),
        "w5": int(max(errors) <= 5),
        "w25": int(max(errors) <= 25),
        "iou": overlap / union,
        "error": sum(errors) / 2,
    }


def expression_macro_scores(rows: list[dict]) -> dict | None:
    """Average object scores within each normalized expression, then weight expressions equally."""
    groups = defaultdict(list)
    for row in rows:
        key = row.get("expression_key")
        if not isinstance(key, str) or not key:
            return None
        groups[key].append(row)
    if not groups:
        return None
    metrics: dict[str, int | float] = {"expressions": len(groups)}
    for label, field in (("coverage", "answered"), ("exact", "exact"), ("w5", "w5")):
        means = (fsum(r[field] for r in group) / len(group) for group in groups.values())
        metrics[label] = fsum(means) / len(groups)
    return metrics


def summarize(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "answered": 0, "coverage": 0.0,
            "exact": 0.0, "exact_answered": None,
            "w5": 0.0, "w5_answered": None,
            "w25": 0.0, "w25_answered": None,
            "iou": 0.0, "iou_answered": None,
            "endpoint_mae_answered": None, "median_seconds": None,
            "status_counts": {}, "invalid": 0, "mean_model_calls": 0.0,
            "total_model_invocations": 0, "total_transport_retries": 0, "total_output_budget_retries": 0,
            "total_prompt_tokens": 0, "total_generated_tokens": 0,
        }
    answered = sum(row["answered"] for row in rows)
    result: dict[str, Any] = {"n": n, "answered": answered, "coverage": answered / n}
    if macro := expression_macro_scores(rows):
        result["expression_macro"] = macro
    for key in ("exact", "w5", "w25", "iou"):
        total = fsum(row[key] for row in rows)
        result[key] = total / n
        result[f"{key}_answered"] = total / answered if answered else None
    result["endpoint_mae_answered"] = (
        fsum(row["error"] for row in rows if row["answered"]) / answered if answered else None
    )
    result["median_seconds"] = median(row["seconds"] for row in rows)
    result["status_counts"] = dict(Counter(row["status"] for row in rows))
    result["invalid"] = sum(row["status"] == "invalid" for row in rows)
    result["mean_model_calls"] = fsum(row["model_calls"] for row in rows) / n
    if all("model_invocations" in row or row["model_calls"] == 0 for row in rows):
        invocations = sum(row.get("model_invocations", 0) for row in rows)
        result["total_model_invocations"] = invocations
        retries = sum(row["model_calls"] for row in rows) - invocations
        with_retries = [r for r in rows if r["model_calls"] > r.get("model_invocations", 0)]
        if all(len(r.get("call_usage", [])) == r["model_calls"] for r in with_retries):
            budget_retries = sum("retry_with_output_tokens" in a for r in with_retries for a in r["call_usage"])
            result["total_output_budget_retries"] = budget_retries
            result["total_transport_retries"] = retries - budget_retries
        else:
            result["total_transport_retries"] = result["total_output_budget_retries"] = None
    else:
        result["total_model_invocations"] = result["total_transport_retries"] = result["total_output_budget_retries"] = None
    for field in ("prompt_tokens", "generated_tokens"):
        total = 0
        for row in rows:
            usage = row.get("call_usage", [])
            if len(usage) != row["model_calls"] or any(call.get(field) is None for call in usage):
                result[f"total_{field}"] = None
                break
            total += sum(call[field] for call in usage)
        else:
            result[f"total_{field}"] = total
    return result
