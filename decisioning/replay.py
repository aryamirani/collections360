"""Decision replay: re-run a logged recommendation and check it comes out the same.

    from decisioning.replay import replay
    replay(entry)    # entry = a decision-log row (api.decision_log); Audit page, GET /replay/{decision_id}

The logged NBA snapshot carries what is needed to reproduce it: `case_id`, `as_of_date`, `model_version`
('<cure model>+<response model>', `killswitch:incumbent`, or None for the rule baseline), `rule_version` and
`feature_snapshot_id` (Layer 3 registry hash + as_of, plus a hash of the case context). Replay pins the logged
model versions, applies the kill-switch if it was on, and re-runs `recommend()` for the same case and as_of.

`match` is True when every decision field agrees: action, channel, timing, explanation, reasons, rule trace,
blocked actions, hardship card, approval, scores, expected value, rule version and feature snapshot. The ids and
timestamps of the new run (`recommendation_id`, `generated_at_utc`, `latency_ms`) are not compared. A mismatch
lists the fields that differ, e.g. after a data rebuild changed the case's feature snapshot.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date
from typing import Any

from api.schemas import AS_OF_DATE, NBAResponse

COMPARED = ["action", "channel", "timing", "explanation", "reasons", "rule_trace", "blocked_actions", "hardship",
            "requires_approval", "approval_reason", "scores", "expected_value_cad", "model_version", "rule_version",
            "feature_snapshot_id", "confidence_flag", "incumbent_action"]


def _norm(field: str, v: Any) -> Any:
    if field == "scores":
        return {k: round(float(x), 4) for k, x in (v or {}).items()}
    if field == "expected_value_cad":
        return None if v is None else round(float(v), 2)
    if field == "reasons":
        return [(r.get("code"), r.get("text")) for r in v or []]
    if field == "rule_trace":
        return [(r.get("rule_id"), r.get("outcome"), r.get("detail")) for r in v or []]
    if field == "blocked_actions":
        return sorted((b.get("action"), b.get("rule_id")) for b in v or [])
    return v


@contextmanager
def _replay_mode(model_version: str | None):
    from decisioning import nba, scorer

    old_kill = os.environ.get("C360_KILLSWITCH")
    try:
        if model_version and model_version.startswith("killswitch"):
            os.environ["C360_KILLSWITCH"] = "1"
            ok = True
        else:
            os.environ["C360_KILLSWITCH"] = "0"
            nba._FORCE_RULES = model_version is None
            ok = scorer.pin_versions(model_version)
        yield ok
    finally:
        scorer.unpin()
        nba._FORCE_RULES = False
        if old_kill is None:
            os.environ.pop("C360_KILLSWITCH", None)
        else:
            os.environ["C360_KILLSWITCH"] = old_kill


def replay_nba(logged: dict) -> dict:
    """Re-run one logged NBAResponse (dict) and compare."""
    from decisioning.nba import recommend

    if logged.get("is_placeholder"):
        return {"match": False, "note": "the logged card was the glue placeholder; there is no decision to replay"}
    case_id = logged["case_id"]
    as_of = date.fromisoformat(str(logged.get("as_of_date") or AS_OF_DATE)[:10])
    mv = logged.get("model_version")
    with _replay_mode(mv) as ok:
        if not ok:
            return {"match": False, "note": f"model version {mv} is not available on this machine"}
        new = recommend(case_id, as_of)
    new_d = new.model_dump(mode="json")
    diffs = [f for f in COMPARED if _norm(f, logged.get(f)) != _norm(f, new_d.get(f))]
    return {"match": not diffs, "differences": diffs, "checked_fields": COMPARED, "nba": new_d,
            "logged_model_version": mv, "replayed_model_version": new.model_version,
            "feature_snapshot_match": logged.get("feature_snapshot_id") == new.feature_snapshot_id}


def replay(entry: dict) -> dict:
    """Plug point for the Audit page and GET /replay/{decision_id}: a decision-log row -> replay result."""
    snap = entry.get("nba_snapshot")
    if not snap:
        return {"match": False, "note": "this decision has no logged recommendation snapshot (e.g. a plan approval)"}
    if isinstance(snap, str):
        import json

        snap = json.loads(snap)
    return replay_nba(NBAResponse.model_validate(snap).model_dump(mode="json"))


def replay_sample(case_ids: list[str]) -> dict:
    """Audit check: recommend -> replay for each case; the share that matches (PLAN §9: 100%)."""
    from decisioning.nba import recommend

    res = [replay_nba(recommend(c).model_dump(mode="json")) for c in case_ids]
    n = len(res)
    return {"cases": n, "matched": sum(r["match"] for r in res),
            "match_rate": (sum(r["match"] for r in res) / n) if n else None,
            "mismatches": [(c, r.get("differences") or r.get("note")) for c, r in zip(case_ids, res, strict=True)
                           if not r["match"]]}
