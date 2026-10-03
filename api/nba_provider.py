"""Where /nba/{case_id} and the agent desktop get a recommendation.

TODO(Shardul): implement `decisioning/nba.py` with

    def recommend(case_id: str, as_of: datetime.date = AS_OF_DATE) -> api.schemas.NBAResponse

It is picked up automatically (no change here needed). Until it exists, `get_nba()` returns a clearly
marked PLACEHOLDER fixture (is_placeholder=True) so the UI, decision log and review flow can be built and
demoed end to end. The same pattern is used for the nightly plan (`decisioning.plan.nightly_plan(team_id)`),
the supervisor queue (`decisioning.review.supervisor_queue()`) and replay (`decisioning.replay.replay(entry)`).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from api.schemas import (
    AS_OF_DATE,
    AlternativeAction,
    BlockedAction,
    ContactWindow,
    HardshipInfo,
    NBAResponse,
    ReasonCode,
    RuleTraceItem,
)


def _optional(module: str, attr: str) -> Callable | None:
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return None
    return getattr(mod, attr, None)


def decisioning_available() -> bool:
    return _optional("decisioning.nba", "recommend") is not None


def get_nba(case_id: str, context: dict[str, Any] | None = None) -> NBAResponse:
    """Real Layer 4 recommendation if available, else the placeholder fixture."""
    recommend = _optional("decisioning.nba", "recommend")
    if recommend is not None:
        res = recommend(case_id, as_of=AS_OF_DATE)
        return res if isinstance(res, NBAResponse) else NBAResponse.model_validate(res)
    return placeholder_nba(case_id, context or {})


def placeholder_nba(case_id: str, ctx: dict[str, Any]) -> NBAResponse:
    """TODO(Shardul): fixture only. Shape is real; numbers and wording are illustrative, not model output."""
    hardship = bool(ctx.get("hardship_flag"))
    tz = ctx.get("time_zone") or "America/Toronto"
    if hardship:
        action, channel = "refer_hardship_specialist", "call"
        explanation = ("PLACEHOLDER: financial hardship is recorded on this case, so only supportive options are "
                       "shown and the case goes to a hardship specialist.")
    else:
        action, channel = "call_evening", "call"
        explanation = ("PLACEHOLDER: a broken promise last month and evening answers in the past 90 days make an "
                       "evening call the most likely way to reach the customer and agree a payment.")
    return NBAResponse(
        recommendation_id=f"REC-PLACEHOLDER-{case_id}",
        case_id=case_id,
        golden_customer_id=ctx.get("golden_customer_id"),
        action=action,
        channel=channel,
        timing=ContactWindow(day=None, start_local="18:00", end_local="20:00", time_zone=tz),
        explanation=explanation,
        reasons=[
            ReasonCode(code="R_BROKEN_PTP", text="Broke a promise to pay in the last 90 days", feature="broken_ptp_90d"),
            ReasonCode(code="R_EVENING_RPC", text="Answered evening calls more often than daytime calls",
                       feature="rpc_rate_evening_90d"),
            ReasonCode(code="R_DPD_RISING", text="Days past due rose from 12 to 38 in a month", feature="worst_dpd"),
        ],
        rule_trace=[
            RuleTraceItem(rule_id="GR-CEASE", description="No cease, stay or deceased flag", outcome="pass",
                          columns_read=["contact_restrictions"]),
            RuleTraceItem(rule_id="GR-CONSENT", description="Call consent on file", outcome="pass",
                          columns_read=["consent_call", "consent_autodialer"]),
            RuleTraceItem(rule_id="GR-HOURS", description="Inside permitted calling hours", outcome="pass",
                          columns_read=["permitted_call_start_local", "permitted_call_end_local", "time_zone"]),
            RuleTraceItem(rule_id="GR-CAP7D", description="Under 3 call attempts in 7 days", outcome="pass",
                          columns_read=["contact_cap_7d", "contacts_last_7d"]),
        ],
        blocked_actions=[BlockedAction(action="sms_payment_link", rule_id="GR-CONSENT",
                                       reason="PLACEHOLDER: example of a blocked option")],
        alternatives=[
            AlternativeAction(action="sms_payment_link", channel="sms",
                              why_not="PLACEHOLDER: lower expected recovery than a call for this customer"),
            AlternativeAction(action="no_contact_wait", channel="none",
                              why_not="PLACEHOLDER: risk of rolling to the next bucket before payday"),
        ],
        hardship=HardshipInfo(flag=hardship, source=ctx.get("hardship_source"), safeguard_applied=hardship,
                              specialist_routing=hardship),
        scores={"p_cure": 0.42, "p_roll": 0.21, "p_ptp_kept": 0.55, "p_contact": 0.37},
        expected_value_cad=None,
        confidence_flag="low",
        requires_approval="supervisor" if hardship else "none",
        incumbent_action=ctx.get("nba_recommendation_last"),
        model_version="placeholder",
        rule_version="placeholder",
        is_placeholder=True,
    )


def nightly_plan(team_id: str | None) -> tuple[list[dict], bool]:
    """TODO(Shardul): decisioning.plan.nightly_plan(team_id) -> list of planned contacts. Returns (rows, is_real)."""
    fn = _optional("decisioning.plan", "nightly_plan")
    if fn is not None:
        return [r if isinstance(r, dict) else r.model_dump() for r in fn(team_id)], True
    return [], False


def supervisor_queue() -> tuple[list[dict], bool]:
    """TODO(Shardul): decisioning.review.supervisor_queue() -> items needing supervisor approval."""
    fn = _optional("decisioning.review", "supervisor_queue")
    if fn is not None:
        return [r if isinstance(r, dict) else r.model_dump() for r in fn()], True
    return [], False


def replay(entry: dict) -> dict:
    """TODO(Shardul): decisioning.replay.replay(entry) re-runs the logged recommendation from its feature
    snapshot and model/rule versions and returns {'nba': NBAResponse, 'match': bool}."""
    fn = _optional("decisioning.replay", "replay")
    if fn is None:
        return {"available": False, "logged": entry.get("nba_snapshot"),
                "note": "Replay arrives with Layer 4 (decisioning.replay.replay)."}
    out = fn(entry)
    if isinstance(out, dict):
        return {"available": True, **out}
    return {"available": True, "result": out}
