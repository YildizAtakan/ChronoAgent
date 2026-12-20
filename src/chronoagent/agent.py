"""Single-agent date normalizer:
1. Stage 1 (adaptive mode): zero-LLM convention induction from museum memory.
2. Stage 2: run tools (parse_date, lookup_conventions) + attach context priors.
3. Stage 3: bounded ReAct loop where deterministic validate_bounds gives feedback on errors.
"""

import json
from collections.abc import Callable

from chronoagent.creators import CreatorIndex
from chronoagent.data.records import Record
from chronoagent.evidence import (
    DECISION_SCHEMA,
    PLAN_SCHEMA,
    SYSTEM,
    TOOLS,
    Model,
    Result,
    context_bounds,
    date_evidence,
    example_fields,
    has_reason,
    input_review,
    record_fields,
)
from chronoagent.induction import InducedConvention
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import OllamaError
from chronoagent.parser import open_bound, unfinished_year_range
from chronoagent.validator import validate_bounds

OPEN_BOUND_MIN_LCB = 0.58


def effective_min_lcb(date_text: str, min_lcb: float) -> float:
    """Use a stricter confidence threshold for open-ended dates like 'before 1929'."""
    if open_bound(date_text) or unfinished_year_range(date_text) is not None:
        return max(min_lcb, OPEN_BOUND_MIN_LCB)
    return min_lcb


def prior_summary(prior: InducedConvention, *, include_rules: bool = True) -> dict[str, object]:
    """Turn an induced convention into a compact JSON summary for the LLM."""
    summary: dict[str, object] = {
        "scope": prior.scope,
        "peer_count": prior.peer_count,
        "candidate_bounds": list(prior.bounds),
        "agreement": round(prior.agreement, 3),
        "wilson_lcb": round(prior.lcb, 3),
    }
    if include_rules:
        summary["rules"] = [prior.begin_rule, prior.end_rule]
    return summary


def induce_stage1(
    memory: ConventionMemory,
    record: Record,
    min_lcb: float,
    trace: list[dict],
) -> Result | None:
    """Try to solve the date with zero LLM calls using learned museum rules."""
    induced = memory.induce(record, min_lcb=effective_min_lcb(record.date_text, min_lcb))
    if induced is None:
        return None
    trace.append({
        "event": "convention_induction",
        "scope": induced.scope,
        "peer_count": induced.peer_count,
        "agreement": round(induced.agreement, 3),
        "lcb": round(induced.lcb, 3),
        "rules": [induced.begin_rule, induced.end_rule],
        "peers": [ex.object_id for ex in induced.examples],
    })
    trace.append({"event": "validation", "begin": induced.bounds[0], "end": induced.bounds[1], "error": None})
    reason = (
        f"Induced from {induced.peer_count} {induced.scope} peers "
        f"(95% Wilson LCB={induced.lcb:.2f}; {induced.begin_rule}, {induced.end_rule})."
    )
    return Result("predicted", induced.bounds[0], induced.bounds[1], reason, trace)


class ChronoAgent:
    """Single-agent museum date normalizer (Pure ReAct when adaptive=False, Hybrid when adaptive=True)."""

    def __init__(
        self,
        model: Model,
        memory: ConventionMemory,
        *,
        max_revisions: int = 2,
        adaptive: bool = False,
        min_lcb: float = 0.50,
        parser: Callable[[str], dict] = date_evidence,
        creators: CreatorIndex | None = None,
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be nonnegative")
        if not 0.0 <= min_lcb <= 1.0:
            raise ValueError("min_lcb must be in [0.0, 1.0]")
        self.model = model
        self.memory = memory
        self.max_revisions = max_revisions
        self.adaptive = adaptive
        self.min_lcb = min_lcb
        self.parser = parser
        self.creators = creators

    def _run_tool(self, name: str, record: Record, trace: list[dict]) -> object:
        """Execute one local deterministic tool and record it in the trace."""
        if name == "parse_date":
            obs: object = self.parser(record.date_text)
        elif name == "lookup_conventions":
            obs = [example_fields(ex) for ex in self.memory.lookup(record)]
        else:
            raise ValueError(f"Unknown tool: {name}")
        trace.append({"event": "tool", "name": name, "observation": obs})
        return obs

    def _plan_tools(self, record: Record, trace: list[dict]) -> list[str]:
        """In adaptive mode, run both tools directly; in Pure ReAct mode, ask the LLM which tools to run."""
        if self.adaptive:
            return ["parse_date", "lookup_conventions"]

        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Choose which tools to run for this record.\n" + json.dumps(record_fields(record))},
        ]
        try:
            reply = self.model(messages, PLAN_SCHEMA)
        except OllamaError as exc:
            trace.append({"event": "plan_error", "error": str(exc)})
            return list(TOOLS)

        if isinstance(reply, dict) and isinstance(reply.get("tools"), list):
            chosen = [t for t in dict.fromkeys(reply["tools"]) if t in TOOLS]
            trace.append({"event": "plan", "tools": chosen, "reason": str(reply.get("reason", ""))})
            return chosen
        trace.append({"event": "plan_fallback", "tools": list(TOOLS)})
        return list(TOOLS)

    @staticmethod
    def _validate_decision_reply(reply: object, unused_tools: set[str]) -> tuple[str | None, str | None]:
        """Check that the LLM's JSON decision has a valid action, reason, and integer years."""
        if not isinstance(reply, dict):
            return None, "Reply must be a JSON object."
        action = reply.get("action")
        if action not in {"predict", "review", *TOOLS}:
            return None, "Choose action 'predict', 'review', or an unused tool."
        if action in TOOLS and action not in unused_tools:
            return None, f"Tool '{action}' was already executed; predict or request review."
        if not has_reason(reply.get("reason")):
            return None, "Provide a concise non-empty reason."
        if action == "predict":
            begin, end = reply.get("begin"), reply.get("end")
            if type(begin) is not int or type(end) is not int:
                return None, "Provide integer 'begin' and 'end' years when action is 'predict'."
        return action, None

    def _gather_observations(
        self, record: Record, trace: list[dict], creator: dict[str, object]
    ) -> dict[str, object]:
        """Run planned tools and, in adaptive mode, attach soft prior + period/artist bounds."""
        observations: dict[str, object] = {
            tool: self._run_tool(tool, record, trace) for tool in self._plan_tools(record, trace)
        }
        if not self.adaptive:
            return observations

        if (prior := self.memory.soft_prior(record)) is not None:
            prior_obs = prior_summary(prior, include_rules=True)
            observations["convention_prior"] = prior_obs
            trace.append({"event": "soft_prior", **prior_obs})

        if period_bounds := {**self.memory.context_prior(record), **context_bounds(record)}:
            observations["context_bounds"] = period_bounds
            trace.append({"event": "context_bounds", "bounds": period_bounds})

        if creator:
            observations["creator_lifespan"] = creator
            trace.append({"event": "creator_lifespan", **creator})

        return observations

    def predict(self, record: Record) -> Result:
        """Predict [begin, end] years for a museum record, or flag it for human review."""
        creator = self.creators.lookup(record) if (self.adaptive and self.creators is not None) else {}
        if early := input_review(record, has_creator=bool(creator)):
            return early

        trace: list[dict] = []

        # Stage 1: Try zero-LLM rule induction first (adaptive mode only).
        if self.adaptive:
            if induced := induce_stage1(self.memory, record, self.min_lcb, trace):
                return induced

        # Stage 2: Run tools and build the initial LLM prompt.
        observations = self._gather_observations(record, trace, creator)
        prompt = (
            "Predict begin and end years, request an unused tool, or return 'review' if evidence is insufficient.\n"
            if set(TOOLS) - set(observations)
            else "Predict begin and end years, or return 'review' if evidence is insufficient.\n"
        )
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt + json.dumps({"record": record_fields(record), "observations": observations})},
        ]

        # Stage 3: Bounded ReAct loop — ask LLM, validate, and retry up to max_revisions times.
        revisions = 0
        while True:
            unused = set(TOOLS) - set(observations)
            schema = {
                **DECISION_SCHEMA,
                "properties": {
                    **DECISION_SCHEMA["properties"],
                    "action": {"enum": ["predict", "review", *sorted(unused)]},
                },
            }
            try:
                reply = self.model(messages, schema)
            except OllamaError as exc:
                trace.append({"event": "model_error", "error": str(exc)})
                return Result("failed", None, None, f"Model call failed: {exc}", trace)

            action, fmt_err = self._validate_decision_reply(reply, unused)
            if fmt_err:
                trace.append({"event": "format_error", "error": fmt_err})
                if revisions >= self.max_revisions:
                    return Result("failed", None, None, fmt_err, trace)
                revisions += 1
                messages.append({"role": "assistant", "content": json.dumps(reply)})
                messages.append({"role": "user", "content": f"Format error: {fmt_err} Please revise."})
                continue

            assert isinstance(reply, dict)
            reason = str(reply["reason"]).strip()

            # LLM asked to run an extra tool.
            if action in TOOLS:
                observations[action] = self._run_tool(action, record, trace)
                messages.append({"role": "assistant", "content": json.dumps(reply)})
                messages.append({"role": "user", "content": json.dumps({"tool": action, "observation": observations[action]})})
                continue

            # LLM chose to abstain and send to human review.
            if action == "review":
                trace.append({"event": "review", "reason": reason})
                return Result("review", None, None, reason, trace)

            # LLM proposed [begin, end] — check it with our deterministic validator.
            begin, end = int(reply["begin"]), int(reply["end"])
            val_err = validate_bounds(
                record.date_text,
                begin,
                end,
                context=context_bounds(record) if self.adaptive else None,
                creator=creator if self.adaptive else None,
            )
            trace.append({"event": "validation", "begin": begin, "end": end, "error": val_err})
            if val_err is None:
                return Result("predicted", begin, end, reason, trace)

            # Validator caught a mistake — send the error back so the LLM can fix it.
            trace.append({"event": "feedback", "error": val_err})
            if revisions >= self.max_revisions:
                return Result("review", None, None, f"Validation failed after revisions: {val_err}", trace)
            revisions += 1
            messages.append({"role": "assistant", "content": json.dumps(reply)})
            messages.append({"role": "user", "content": f"Validation error: {val_err} Revise your interval or return 'review'."})
