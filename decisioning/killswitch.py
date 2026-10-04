"""Kill-switch: serve the incumbent rules engine's action instead of the model's pick.

    from decisioning.killswitch import state, set_state
    set_state(True, user_id="model-risk-1", reason="calibration drift on early-stage cases")

When it is on, `recommend()` ranks the incumbent action (`collections_cases.nba_recommendation_last`) first. The
guardrail, the hardship safeguard and the monotone cap still apply, so a blocked or non-supportive incumbent
action is never served; the response says `model_version='killswitch:incumbent'` and `confidence_flag='low'`.
State lives in `data/decisions/killswitch.json`; every change is appended to `killswitch_log.jsonl` (who, when,
why). The environment variable `C360_KILLSWITCH=1` forces it on and `=0` forces it off (incident runbooks, tests,
and replay, which re-runs a logged decision in the mode it was made in).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _dir() -> Path:
    return Path(os.environ.get("C360_DATA_DIR", REPO / "data")) / "decisions"


def state() -> dict:
    env = os.environ.get("C360_KILLSWITCH")
    if env in ("1", "0"):  # explicit override: incident runbooks, tests, and replay of a logged decision
        return {"enabled": env == "1", "set_by": "env:C360_KILLSWITCH", "reason": "forced by environment"}
    p = _dir() / "killswitch.json"
    if not p.exists():
        return {"enabled": False}
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {"enabled": False}


def set_state(enabled: bool, user_id: str, reason: str) -> dict:
    if not reason or not reason.strip():
        raise ValueError("a reason is required to change the kill-switch")
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    rec = {"enabled": bool(enabled), "set_by": user_id, "reason": reason.strip(),
           "set_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}  # audit time (wall clock by design)
    (d / "killswitch.json").write_text(json.dumps(rec, indent=2))
    with (d / "killswitch_log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def history(limit: int = 50) -> list[dict]:
    p = _dir() / "killswitch_log.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows[::-1][:limit]
