"""Append-only decision log: data/decisions/decision_log.jsonl (one DecisionLogEntry per line).

    from api.decision_log import append, read
    entry = append(DecisionCreate(user_id="AG-7224", case_id="CS-...", decision="reject", reason="..."))
    rows = read(case_id="CS-...")

JSONL is the source of truth (safe for concurrent appends from API + app); `export_parquet()` writes
data/decisions/decision_log.parquet for Layer 2 / audit queries (nba_snapshot stored as JSON text).
Override $C360_DECISIONS_DIR to redirect (tests).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from api.schemas import DecisionCreate, DecisionLogEntry

REPO = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def decisions_dir() -> Path:
    return Path(os.environ.get("C360_DECISIONS_DIR", REPO / "data" / "decisions"))


def log_path() -> Path:
    return decisions_dir() / "decision_log.jsonl"


def append(item: DecisionCreate | dict) -> DecisionLogEntry:
    data = item.model_dump() if isinstance(item, DecisionCreate) else dict(item)
    entry = DecisionLogEntry(**data)
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = entry.model_dump_json()
    with _LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return entry


def read(
    case_id: str | None = None,
    user_id: str | None = None,
    decision: str | None = None,
    stage: str | None = None,
    limit: int | None = 500,
) -> list[dict]:
    """Newest first."""
    path = log_path()
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if case_id and r.get("case_id") != case_id:
                continue
            if user_id and r.get("user_id") != user_id:
                continue
            if decision and r.get("decision") != decision:
                continue
            if stage and r.get("stage") != stage:
                continue
            rows.append(r)
    rows.reverse()
    return rows[:limit] if limit else rows


def get(decision_id: str) -> dict | None:
    for r in read(limit=None):
        if r.get("decision_id") == decision_id:
            return r
    return None


def export_parquet() -> Path | None:
    import pandas as pd

    rows = read(limit=None)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "nba_snapshot" in df:
        df["nba_snapshot"] = df["nba_snapshot"].map(lambda v: json.dumps(v) if v is not None else None)
    out = decisions_dir() / "decision_log.parquet"
    df.to_parquet(out, index=False)
    return out
