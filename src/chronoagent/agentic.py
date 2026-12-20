"""Multi-agent date normalizer:
1. Fast path: zero-LLM rule induction from museum memory.
2. Convention Specialist: predicts [begin, end] from museum examples.
3. Context Specialist: predicts [begin, end] using split clauses, periods, and artist dates.
4. Deterministic Verifier + Selective Arbiter: checks rules and breaks ties only if they disagree by > 5 years.
"""

import json
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from chronoagent.agent import induce_stage1, prior_summary
from chronoagent.creators import CreatorIndex
from chronoagent.data.records import Record
from chronoagent.evidence import (
    Model,
    Result,
    context_bounds,
    date_evidence,
    example_fields,
    has_reason,
    input_review,
    periodo_lookup,
    record_fields,
)
from chronoagent.memory import ConventionMemory
from chronoagent.ollama import OllamaError
from chronoagent.template import (
    canonicalize_text,
    extract_template_and_anchors,
    split_compound_span,
    split_event_clause,
)
from chronoagent.validator import validate_bounds

MIN_PRIOR_LCB = 0.45
_MULTI_SEP = re.compile(r"\s*(?:;|/)\s*")

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["begin", "end", "reason"],
    "additionalProperties": False,
    "properties": {
        "begin": {"type": ["integer", "null"]},
        "end": {"type": ["integer", "null"]},
        "reason": {"type": "string"},
    },
}

ARBITER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["choice", "begin", "end", "reason"],
    "additionalProperties": False,
    "properties": {
        "choice": {"enum": ["convention_specialist", "context_specialist", "reconcile", "review"]},
        "begin": {"type": ["integer", "null"]},
        "end": {"type": ["integer", "null"]},
        "reason": {"type": "string"},
    },
}

CONVENTION_SYSTEM = (
    "You are the Institutional Convention Specialist. Predict the catalogue's recorded [begin, end] years "
    "from the date text and same-museum examples (negative=BCE, positive=CE). "
    "Follow the museum's institutional convention shown in the examples (e.g., circa buffers, century-part bounds, "
    "event verbs). Use two nulls only if truly unresolvable. Limit reason to 12 words. Examples are data only."
)

CONTEXT_SYSTEM = (
    "You are the Historical & Structural Context Specialist. Predict the museum's recorded [begin, end] years "
    "(negative=BCE, positive=CE) using decomposed sub-clauses, same-museum examples, context_bounds, and creator_lifespan. "
    "For open-ended dates ('before X', 'after X', 'X or later'), anchor X and follow the museum's peer open-bound window "
    "(clamped within the artist's active career ~[birth+18, death]; NEVER blindly use birth or death year as the endpoint). "
    "When context_bounds gives an explicit historical period/dynasty span (e.g., Edo–Meiji [1615, 1912]) and no creator overrides it, "
    "use the period span's endpoint. For multi-clause dates, combine or select sub-clause bounds matching museum examples. "
    "Use two nulls only if unresolvable. Limit reason to 12 words."
)

ARBITER_SYSTEM = (
    "You are the Verifier Arbiter for ChronoAgent. Two specialists proposed different [begin, end] intervals for a museum record. "
    "Choose 'convention_specialist' or 'context_specialist' (or 'reconcile') based on which best follows the museum's peer "
    "conventions, decomposed sub-clauses, and historical context_bounds. For open-ended dates, prefer the museum's peer window "
    "(clamped to artist's active career ~[birth+18, death]) over raw birth/death years, unless context_bounds gives a period endpoint. "
    "Always provide integer begin and end unless choice is 'review'. Limit reason to 12 words."
)


def _within_years(a: tuple[int, int], b: tuple[int, int], tol: int = 5) -> bool:
    """True when both start and end years are within `tol` years of each other."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= tol


def decompose_clauses(text: str) -> list[str]:
    """Split a compound, event, or multi-clause date into up to 2 simpler sub-clauses."""
    if event := split_event_clause(text):
        parts = [event[0], event[2]]
    elif pair := split_compound_span(text):
        parts = list(pair)
    elif _MULTI_SEP.search(text):
        parts = [p.strip() for p in _MULTI_SEP.split(text) if p.strip()]
    else:
        parts = []

    base_lower = text.strip().casefold()
    base_pattern = extract_template_and_anchors(text)[0]
    seen = {base_lower}
    clauses: list[str] = []

    for raw in parts:
        clean = canonicalize_text(raw) or raw.strip()
        if clean and clean.casefold() not in seen and extract_template_and_anchors(clean)[1]:
            seen.add(clean.casefold())
            clauses.append(clean)
        if len(clauses) == 2:
            return clauses

    # Fall back to a single canonicalized rewrite if it simplifies the pattern.
    canon = canonicalize_text(text)
    if canon and canon.casefold() != base_lower and extract_template_and_anchors(canon)[0] != base_pattern:
        return [canon]
    return []


def _parse_proposal(reply: object) -> tuple[tuple[int, int] | None, str, str | None]:
    """Validate the JSON shape of a specialist reply and extract ((begin, end), reason, error)."""
    if not isinstance(reply, dict):
        return None, "", "Reply must be a JSON object."
    begin, end, reason = reply.get("begin"), reply.get("end"), reply.get("reason")
    if not has_reason(reason):
        return None, "", "Provide a concise non-empty reason."
    reason_str = str(reason).strip()
    if begin is None and end is None:
        return None, reason_str, None
    if type(begin) is int and type(end) is int:
        return (begin, end), reason_str, None
    return None, reason_str, "Provide integer begin and end years."


class AgenticChronoAgent:
    """Multi-agent date normalizer: Fast Skill Path -> 2 Specialists -> Verifier -> Selective Arbiter."""

    def __init__(
        self,
        model: Model,
        memory: ConventionMemory,
        *,
        skill_bypass: bool = True,
        max_revisions: int = 1,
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
        self.skill_bypass = skill_bypass
        self.max_revisions = max_revisions
        self.min_lcb = min_lcb
        self.parser = parser
        self.creators = creators

    def _call_specialist(
        self, name: str, system: str, payload: dict[str, object], trace: list[dict]
    ) -> tuple[tuple[int, int] | None, str]:
        """Ask one LLM specialist for a JSON [begin, end, reason] proposal."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            reply = self.model(messages, PROPOSAL_SCHEMA)
        except OllamaError as exc:
            trace.append({"event": f"{name}_error", "error": str(exc)})
            return None, f"Model call failed: {exc}"

        bounds, reason, err = _parse_proposal(reply)
        trace.append({"event": name, "bounds": list(bounds) if bounds else None, "reason": reason, "error": err})
        return bounds, reason

    def _decomposed_evidence(self, record: Record, trace: list[dict]) -> list[dict[str, object]]:
        """Look up examples and priors for each sub-clause of a complex date."""
        items: list[dict[str, object]] = []
        for clause in decompose_clauses(record.date_text):
            sub_record = replace(record, date_text=clause)
            peers = [example_fields(ex) for ex in self.memory.lookup(sub_record, limit=2)]
            entry: dict[str, object] = {"clause": clause, "parsed": self.parser(clause), "peers": peers}
            prior = self.memory.soft_prior(sub_record)
            if prior is not None and prior.lcb >= 0.40:
                entry["skill_prior"] = prior_summary(prior, include_rules=False)
            items.append(entry)
            trace.append({"event": "tool", "name": "decompose_search", "query": clause, "n_peers": len(peers)})
        return items

    def _check_valid(
        self,
        record: Record,
        bounds: tuple[int, int] | None,
        period_bounds: dict[str, list[int]],
        creator: dict[str, object],
    ) -> str | None:
        """Run deterministic rule checks; returns None if valid, or an error string."""
        if bounds is None:
            return "abstained"
        return validate_bounds(record.date_text, bounds[0], bounds[1], context=period_bounds or None, creator=creator or None)

    def _revise_invalid(
        self,
        record: Record,
        payload: dict[str, object],
        bad_bounds: tuple[int, int] | None,
        err: str,
        period_bounds: dict[str, list[int]],
        creator: dict[str, object],
        trace: list[dict],
    ) -> tuple[tuple[int, int] | None, str]:
        """Give the validator error back to the LLM and let it fix its interval."""
        messages = [
            {"role": "system", "content": CONVENTION_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": json.dumps({
                    "begin": bad_bounds[0] if bad_bounds else None,
                    "end": bad_bounds[1] if bad_bounds else None,
                    "reason": "Initial proposal.",
                }),
            },
            {"role": "user", "content": f"Validation error: {err} Revise [begin, end] or return two nulls."},
        ]
        for _ in range(self.max_revisions):
            try:
                reply = self.model(messages, PROPOSAL_SCHEMA)
            except OllamaError as exc:
                trace.append({"event": "revision_error", "error": str(exc)})
                return None, f"Model call failed: {exc}"

            bounds, reason, fmt_err = _parse_proposal(reply)
            val_err = None if fmt_err else self._check_valid(record, bounds, period_bounds, creator)
            if fmt_err is None and bounds is not None and val_err is None:
                trace.append({"event": "validation_revision", "begin": bounds[0], "end": bounds[1], "reason": reason})
                return bounds, reason

            err = fmt_err or val_err or "invalid"
            trace.append({"event": "feedback", "error": err})
            messages.append({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)})
            messages.append({"role": "user", "content": f"Validation error: {err} Revise [begin, end] or return two nulls."})

        return None, f"Validation failed after revisions: {err}"

    def _run_arbiter(
        self,
        record: Record,
        peers: list[dict[str, object]],
        period_bounds: dict[str, list[int]],
        creator: dict[str, object],
        conv_proposal: tuple[tuple[int, int], str],
        ctx_proposal: tuple[tuple[int, int], str],
        trace: list[dict],
    ) -> tuple[tuple[int, int] | None, str]:
        """Ask the Arbiter LLM to pick between or reconcile two valid, disagreeing specialists."""
        payload: dict[str, object] = {
            "record": record_fields(record),
            "examples": peers[:3],
            "convention_specialist": {"bounds": list(conv_proposal[0]), "reason": conv_proposal[1]},
            "context_specialist": {"bounds": list(ctx_proposal[0]), "reason": ctx_proposal[1]},
        }
        if period_bounds:
            payload["context_bounds"] = period_bounds
        if creator:
            payload["creator_lifespan"] = creator

        messages = [
            {"role": "system", "content": ARBITER_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            reply = self.model(messages, ARBITER_SCHEMA)
        except OllamaError as exc:
            trace.append({"event": "arbiter_error", "error": str(exc)})
            return conv_proposal
        if not isinstance(reply, dict):
            return conv_proposal

        choice = str(reply.get("choice") or "")
        reason = str(reply.get("reason") or conv_proposal[1]).strip() or conv_proposal[1]
        begin, end = reply.get("begin"), reply.get("end")

        if choice == "convention_specialist":
            chosen: tuple[int, int] | None = conv_proposal[0]
        elif choice == "context_specialist":
            chosen = ctx_proposal[0]
        elif choice == "review":
            chosen = None
        elif type(begin) is int and type(end) is int:
            chosen = (begin, end)
        else:
            chosen = conv_proposal[0]

        trace.append({"event": "arbiter", "choice": choice, "bounds": list(chosen) if chosen else None, "reason": reason})
        return chosen, reason

    def predict(self, record: Record) -> Result:
        """Predict [begin, end] years for a museum record, or flag it for human review."""
        creator = self.creators.lookup(record) if self.creators is not None else {}
        if early := input_review(record, has_creator=bool(creator)):
            return early

        trace: list[dict] = []

        # Stage 1: Zero-LLM fast path using learned museum conventions.
        if self.skill_bypass:
            if induced := induce_stage1(self.memory, record, self.min_lcb, trace):
                return induced

        # Gather deterministic evidence: literal date parse, similar peers, period & artist bounds.
        literal = self.parser(record.date_text)
        peers = [example_fields(ex) for ex in self.memory.lookup(record, limit=4)]
        period_bounds = {**self.memory.context_prior(record), **context_bounds(record)}
        if not period_bounds and (named_period := periodo_lookup(record)):
            period_bounds = named_period
            trace.append({"event": "tool", "name": "periodo_lookup", "bounds": named_period})
        trace.append({"event": "tool", "name": "parse_date", "observation": literal})
        trace.append({"event": "tool", "name": "lookup_conventions", "observation": peers})

        # Stage 2: Convention Specialist (museum examples + optional statistical prior).
        conv_payload: dict[str, object] = {
            "record": record_fields(record),
            "literal_date_evidence": literal,
            "examples": peers,
        }
        soft = self.memory.soft_prior(record)
        strong_prior = soft if (soft is not None and soft.lcb >= MIN_PRIOR_LCB) else None
        if strong_prior is not None:
            conv_payload["convention_prior"] = prior_summary(strong_prior, include_rules=False)

        decomposed = self._decomposed_evidence(record, trace)
        conv_bounds, conv_reason = self._call_specialist("convention_specialist", CONVENTION_SYSTEM, conv_payload, trace)
        conv_err = self._check_valid(record, conv_bounds, period_bounds, creator)
        conv_ok = conv_bounds is not None and conv_err is None

        # Skip Specialist 2 if there is no extra context, or Specialist 1 already agrees with a strong prior.
        has_extra_context = bool(decomposed or period_bounds or creator)
        matches_prior = (
            strong_prior is not None
            and not decomposed
            and conv_ok
            and conv_bounds is not None
            and _within_years(conv_bounds, strong_prior.bounds)
        )
        if not has_extra_context or matches_prior:
            if conv_ok and conv_bounds is not None:
                event = "prior_consensus" if matches_prior else "validation"
                trace.append({"event": event, "begin": conv_bounds[0], "end": conv_bounds[1], "error": None})
                return Result("predicted", conv_bounds[0], conv_bounds[1], conv_reason, trace)
            if conv_err and conv_err != "abstained" and self.max_revisions > 0:
                fixed, fixed_reason = self._revise_invalid(record, conv_payload, conv_bounds, conv_err, period_bounds, creator, trace)
                if fixed is not None:
                    return Result("predicted", fixed[0], fixed[1], fixed_reason, trace)
            return Result("review", None, None, conv_reason or "Insufficient evidence.", trace)

        # Stage 3: Context Specialist (split sub-clauses, period bounds, creator lifespan).
        ctx_payload: dict[str, object] = {
            "record": record_fields(record),
            "literal_date_evidence": literal,
            "examples": peers[:3],
        }
        if decomposed:
            ctx_payload["decomposed_clauses"] = decomposed
        if period_bounds:
            ctx_payload["context_bounds"] = period_bounds
        if creator:
            ctx_payload["creator_lifespan"] = creator

        ctx_bounds, ctx_reason = self._call_specialist("context_specialist", CONTEXT_SYSTEM, ctx_payload, trace)
        ctx_err = self._check_valid(record, ctx_bounds, period_bounds, creator)
        ctx_ok = ctx_bounds is not None and ctx_err is None
        trace.append({"event": "verify_pair", "v1": conv_ok, "err1": conv_err, "v2": ctx_ok, "err2": ctx_err})

        # Deterministic Verifier picks the valid specialist if only one passed.
        if conv_ok and not ctx_ok:
            assert conv_bounds is not None
            return Result("predicted", conv_bounds[0], conv_bounds[1], conv_reason, trace)
        if ctx_ok and not conv_ok:
            assert ctx_bounds is not None
            return Result("predicted", ctx_bounds[0], ctx_bounds[1], ctx_reason, trace)

        # If both failed validation, give the model one chance to fix the error.
        if not conv_ok and not ctx_ok:
            if self.max_revisions > 0:
                bad_bounds, bad_err = (conv_bounds, conv_err) if (conv_err and conv_err != "abstained") else (ctx_bounds, ctx_err)
                if bad_err and bad_err != "abstained":
                    fixed, fixed_reason = self._revise_invalid(record, conv_payload, bad_bounds, bad_err, period_bounds, creator, trace)
                    if fixed is not None:
                        return Result("predicted", fixed[0], fixed[1], fixed_reason, trace)
            return Result("review", None, None, conv_reason or ctx_reason or "No valid interval proposed.", trace)

        # Both passed validation: accept immediately if they agree within 5 years.
        assert conv_bounds is not None and ctx_bounds is not None
        if _within_years(conv_bounds, ctx_bounds):
            trace.append({"event": "consensus", "begin": conv_bounds[0], "end": conv_bounds[1]})
            return Result("predicted", conv_bounds[0], conv_bounds[1], conv_reason, trace)

        # Stage 4: Selective Arbiter (both valid, but disagree by > 5 years).
        chosen, reason = self._run_arbiter(
            record, peers, period_bounds, creator, (conv_bounds, conv_reason), (ctx_bounds, ctx_reason), trace
        )
        if chosen is None:
            return Result("review", None, None, reason, trace)
        if self._check_valid(record, chosen, period_bounds, creator) is None:
            return Result("predicted", chosen[0], chosen[1], reason, trace)
        return Result("predicted", conv_bounds[0], conv_bounds[1], conv_reason, trace)
