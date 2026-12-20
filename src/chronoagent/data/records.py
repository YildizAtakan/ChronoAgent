"""A common record schema for museum date data and loaders for each collection."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

csv.field_size_limit(10**9)

CONTEXT_FIELDS = ("culture", "period", "dynasty", "reign", "department")


@dataclass(frozen=True, slots=True)
class Record:
    museum: str
    object_id: str
    date_text: str
    begin: int
    end: int
    culture: str = ""
    period: str = ""
    dynasty: str = ""
    reign: str = ""
    department: str = ""
    creator_key: str = ""

    @property
    def context(self) -> str:
        """Context fields as one string, used for display and deduplication."""
        return "; ".join(f"{f}: {getattr(self, f)}" for f in CONTEXT_FIELDS if getattr(self, f))

    def dedup_key(self) -> tuple[str, str, str]:
        return (self.museum, self.date_text.strip().lower(), self.context.lower())

    def to_dict(self) -> dict:
        fields = asdict(self)
        if not self.creator_key:
            del fields["creator_key"]
        return fields

    @classmethod
    def from_dict(cls, d: dict) -> Record:
        bounds = {}
        for field in ("begin", "end"):
            year = _to_int(d[field])
            if year is None:
                raise ValueError(f"{field} must be a finite integer year")
            bounds[field] = year
        return cls(**{**d, **bounds})


def _to_int(value: object) -> int | None:
    """Read whole years exactly, including integral decimal and scientific notation."""
    if type(value) is int:
        return value
    if not isinstance(value, (str, Decimal, float)):
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation:
        return None
    if not number.is_finite() or number != number.to_integral_value():
        return None
    if not number:
        return 0
    # Scientific notation can expand beyond the runtime's integer-to-JSON limit.
    limit = sys.get_int_max_str_digits()
    if limit and number.adjusted() >= limit:
        return None
    return int(number)


def _make(museum: str, object_id: str, date_text: str, begin: str, end: str, **ctx: str) -> Record | None:
    b, e = _to_int(begin), _to_int(end)
    date_text = (date_text or "").strip()
    if not date_text or b is None or e is None:
        return None
    return Record(museum, str(object_id), date_text, b, e, **{k: (v or "").strip() for k, v in ctx.items()})


def load_met(path: Path) -> Iterator[Record]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rec = _make("met", row["Object ID"], row["Object Date"], row["Object Begin Date"],
                        row["Object End Date"], culture=row["Culture"], period=row["Period"],
                        dynasty=row["Dynasty"], reign=row["Reign"], department=row["Department"])
            if rec:
                yield rec


def load_cma(path: Path) -> Iterator[Record]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            # CMA has no separate period/dynasty fields; that information sits in `culture`.
            rec = _make("cma", row["id"], row["creation_date"], row["creation_date_earliest"],
                        row["creation_date_latest"], culture=row["culture"], department=row["department"])
            if rec:
                yield rec


def load_nga(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["accessioned"] != "1" or row["isvirtual"] == "1":
                continue
            record = _make(
                "nga", row["objectid"], row["displaydate"], row["beginyear"], row["endyear"],
                department=row["departmentabbr"],
            )
            if record:
                yield record


LOADERS = {"met": load_met, "cma": load_cma, "nga": load_nga}


def write_jsonl(records: Iterable[Record], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[Record]:
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(Record.from_dict(json.loads(line, parse_float=Decimal)))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}, line {number}: {exc}") from exc
    return records
