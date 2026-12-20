"""O(1) lookup of public biographical creator lifespans and active career spans."""

from __future__ import annotations

import json
from pathlib import Path

from chronoagent.data.records import Record


class CreatorIndex:
    """Fast O(1) lookup of biographical creator lifespans / active career spans."""

    def __init__(self, entries: dict[str, dict[str, object]] | None = None) -> None:
        self._entries = dict(entries or {})

    @classmethod
    def load(cls, path: Path) -> CreatorIndex:
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"Invalid creator index JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Creator index {path} must contain a JSON object")
        return cls(data)

    def lookup(self, record: Record) -> dict[str, object]:
        if not record.object_id:
            return {}
        return dict(self._entries.get(f"{record.museum}:{record.object_id}", {}))
