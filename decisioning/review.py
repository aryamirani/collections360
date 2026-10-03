"""Supervisor approval queue: hardship plans, settlements, legal referrals and stop-contact decisions.

    from decisioning.review import supervisor_queue
    items = supervisor_queue()      # Supervisor page, GET /approvals/supervisor

Two sources:
- the nightly plan: every case whose recommendation needs a supervisor (`requires_approval='supervisor'`):
  a hardship programme whose approver is the hardship specialist (HS-APPROVAL-01), stop contact (cease),
  a text cease request to verify (GR-CEASE-REVIEW-01), settlements and legal referrals;
- agent changes on the NBA card: an agent who modifies a recommendation into an action that needs a supervisor
  (for example a settlement) creates a queue item too.
Items already decided by a supervisor in the decision log are left out. `approval_type` is one of the decision
log's subject types (hardship_plan / settlement / legal_referral / stop_contact; anything else is `nba`).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from api.schemas import AS_OF_DATE
from decisioning.actions import ACTIONS

APPROVAL_TYPE = {"offer_hardship_plan": "hardship_plan", "offer_settlement": "settlement",
                 "legal_referral": "legal_referral", "stop_contact": "stop_contact"}
SUPERVISOR_ACTIONS = {a for a, s in ACTIONS.items() if s.approval == "supervisor"}


def approval_type(action: str | None, hardship: bool = False) -> str:
    t = APPROVAL_TYPE.get(action or "")
    if t:
        return t
    return "hardship_plan" if hardship else "nba"


def _decided() -> set[tuple[str, str]]:
    from api import decision_log

    return {(r.get("case_id"), r.get("subject_type")) for r in decision_log.read(stage="supervisor", limit=None)}


def _from_plan(as_of: date) -> list[dict]:
    from decisioning.plan import full_plan

    plan = full_plan(as_of)
    if plan is None:
        return []
    q = plan[plan["requires_approval"] == "supervisor"]
    out = []
    for r in q.astype(object).where(pd.notna(q), None).to_dict("records"):
        out.append({
            "approval_type": approval_type(r["planned_action"], bool(r.get("hardship_safeguard"))),
            "case_id": r["case_id"], "action": r["planned_action"], "action_label": r["action_label"],
            "queue": r.get("queue"), "current_dpd": r.get("current_dpd"), "total_overdue": r.get("total_overdue"),
            "assigned_agent_id": r.get("agent_id"), "team_id": r.get("team_id"),
            "approval_reason": r.get("approval_reason"), "hardship": bool(r.get("hardship_safeguard")),
            "explanation": r.get("explanation"), "source": "nightly_plan", "plan_id": r.get("plan_id"),
            "model_version": r.get("model_version"), "rule_version": r.get("rule_version"),
        })
    return out


def _from_agent_changes() -> list[dict]:
    from api import decision_log

    out = []
    for r in decision_log.read(stage="agent", decision="modify", limit=None):
        if r.get("final_action") in SUPERVISOR_ACTIONS:
            out.append({
                "approval_type": approval_type(r["final_action"]), "case_id": r.get("case_id"),
                "action": r["final_action"], "action_label": ACTIONS[r["final_action"]].label,
                "assigned_agent_id": r.get("user_id"), "approval_reason": f"agent proposed: {r.get('reason')}",
                "hardship": r.get("reason_code") == "hardship", "source": "agent_change",
                "recommendation_id": r.get("recommendation_id"), "decision_id": r.get("decision_id"),
                "model_version": r.get("model_version"), "rule_version": r.get("rule_version"),
            })
    return out


def supervisor_queue(as_of: date = AS_OF_DATE) -> list[dict]:
    """Open items needing a supervisor: agent changes first, then hardship, then the largest balances."""
    done = _decided()
    items = [i for i in _from_agent_changes() + _from_plan(as_of)
             if (i["case_id"], i["approval_type"]) not in done]
    seen, out = set(), []
    for i in items:
        key = (i["case_id"], i["approval_type"])
        if key not in seen:
            seen.add(key)
            out.append(i)
    out.sort(key=lambda i: (i["source"] != "agent_change", not i.get("hardship"),
                            -(float(i.get("total_overdue") or 0)), i["case_id"]))
    return out
