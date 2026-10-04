"""Team-lead view of the nightly plan: what each team will do today, and whether it may go out.

    from decisioning.plan import nightly_plan
    rows = nightly_plan("WIN-MID-2")     # list of dicts, one per open case of the team (Team lead page, GET /plan/nightly)

Reads the plan written by `make nba` (`decisioning.nightly`). If it has not been built, the team's open cases are
decided on the fly with the same code (a few seconds for one team) so the page still works.

Approval gate (organiser rule: a human can review anything that affects a customer): automated messages (SMS, email, push, letter)
stay `pending_team_lead` until the team lead accepts the team's plan (`plan_id = PLAN-<team>-<yyyymmdd>`) in the
decision log; a "send back" keeps them held. Items that need a supervisor stay `awaiting_supervisor` until a
supervisor decision for that case exists. Calls are `ready_for_agent`: the agent accepts, changes or rejects each
one on the NBA card.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import pandas as pd

from api.schemas import AS_OF_DATE
from decisioning.nightly import MESSAGE_CHANNELS, plan_path

SHOW = ["plan_id", "case_id", "agent_id", "queue", "current_dpd", "total_overdue", "planned_action", "action_label",
        "planned_channel", "day", "start_local", "end_local", "time_zone", "p_response", "expected_value_cad",
        "cost_cad", "allocation", "capacity_note", "review_status", "approval_status", "requires_approval",
        "approval_reason", "hardship_safeguard", "routed_by", "explanation", "incumbent_action", "model_version",
        "rule_version", "feature_snapshot_id"]


def plan_id(team_id: str, as_of: date = AS_OF_DATE) -> str:
    return f"PLAN-{team_id}-{as_of:%Y%m%d}"


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def full_plan(as_of: date = AS_OF_DATE) -> pd.DataFrame | None:
    p = plan_path(as_of)
    if not p.exists():
        return None
    return _load(str(p), p.stat().st_mtime)


@lru_cache(maxsize=16)
def _team_on_the_fly(team_id: str, as_of: date) -> pd.DataFrame:
    from decisioning import nightly
    from decisioning.context import _src, connect, paths

    con = connect()
    try:
        ids = [r[0] for r in con.execute(f"SELECT case_id FROM {_src(paths()['case_360'])} "
                                         "WHERE is_open AND assigned_team = ? ORDER BY case_id", [team_id]).fetchall()]
    finally:
        con.close()
    if not ids:
        return pd.DataFrame()
    plan = nightly.decide_all(ids, as_of, workers=1, verbose=False).merge(nightly._teams(ids), on="case_id")
    cap = nightly.capacity(as_of)
    # one team on its own: global channel capacity is not shared out, team call capacity applies
    plan = nightly.allocate(plan, {**cap, "call_band": {}, "message": {}})
    plan.insert(0, "plan_id", plan_id(team_id, as_of))
    return plan


def approval_state(team_id: str, as_of: date = AS_OF_DATE) -> dict:
    """Latest team-lead decision on the team's plan, from the decision log."""
    from api import decision_log

    pid = plan_id(team_id, as_of)
    rows = [r for r in decision_log.read(stage="team_lead", limit=None) if r.get("plan_id") == pid]
    if not rows:
        return {"plan_id": pid, "status": "pending", "decision": None}
    last = rows[0]  # newest first
    return {"plan_id": pid, "status": "approved" if last["decision"] == "accept" else "sent_back",
            "decision": last["decision"], "by": last.get("user_id"), "at": last.get("logged_at_utc"),
            "reason": last.get("reason")}


def _supervisor_decided(case_ids: set[str]) -> dict[tuple[str, str], str]:
    """Latest supervisor decision per (case_id, subject_type): the same key as the supervisor queue."""
    from api import decision_log

    out: dict[tuple[str, str], str] = {}
    for r in decision_log.read(stage="supervisor", limit=None):  # newest first: keep the latest per item
        key = (r.get("case_id"), r.get("subject_type"))
        if key[0] in case_ids and key not in out:
            out[key] = r["decision"]
    return out


def team_plan(team_id: str, as_of: date = AS_OF_DATE) -> pd.DataFrame:
    full = full_plan(as_of)
    df = full[full["team_id"] == team_id].copy() if full is not None else _team_on_the_fly(team_id, as_of).copy()
    if df.empty:
        return df
    state = approval_state(team_id, as_of)
    sup = _supervisor_decided(set(df["case_id"]))

    def status(r) -> str:
        if r["review_status"] == "deferred":
            return "deferred"  # over capacity today: nothing to release
        if r["review_status"] == "awaiting_supervisor":
            from decisioning.review import approval_type

            d = sup.get((r["case_id"], approval_type(r["planned_action"], bool(r.get("hardship_safeguard")))))
            return {"accept": "supervisor_approved", "modify": "supervisor_approved_with_changes",
                    "reject": "supervisor_declined"}.get(d, "awaiting_supervisor")
        if r["review_status"] == "pending_team_lead" or r["planned_channel"] in MESSAGE_CHANNELS:
            return {"approved": "approved_to_send", "sent_back": "held_sent_back"}.get(state["status"],
                                                                                     "held_until_team_lead")
        return r["review_status"]

    df["approval_status"] = df.apply(status, axis=1)
    order = {"awaiting_supervisor": 0, "held_until_team_lead": 1, "ready_for_agent": 2}
    df = df.assign(_o=df["approval_status"].map(order).fillna(3)).sort_values(
        ["_o", "expected_value_cad", "case_id"], ascending=[True, False, True]).drop(columns="_o")
    return df[[c for c in SHOW if c in df]]


def nightly_plan(team_id: str | None) -> list[dict]:
    """Plug point for the Team lead page and GET /plan/nightly."""
    if not team_id:
        return []
    df = team_plan(team_id)
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def summary(team_id: str, as_of: date = AS_OF_DATE) -> dict:
    df = team_plan(team_id, as_of)
    if df.empty:
        return {"plan_id": plan_id(team_id, as_of), "items": 0}
    return {
        "plan_id": plan_id(team_id, as_of), "items": len(df), "approval": approval_state(team_id, as_of),
        "by_channel": df["planned_channel"].value_counts().to_dict(),
        "by_status": df["approval_status"].value_counts().to_dict(),
        "messages_held": int(((df["approval_status"] == "held_until_team_lead")
                              & df["planned_channel"].isin(MESSAGE_CHANNELS)).sum()),
        "calls": int((df["planned_channel"] == "call").sum()),
        "expected_value_cad": round(float(df["expected_value_cad"].fillna(0).clip(lower=0).sum()), 2),
        "cost_cad": round(float(df["cost_cad"].fillna(0).sum()), 2),
        "deferred": int((df["allocation"] == "deferred_capacity").sum()),
        "hardship": int(df["hardship_safeguard"].fillna(False).sum()),
    }
