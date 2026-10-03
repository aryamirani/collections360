"""Team lead: approve the nightly contact plan before any SMS or email; review agent overrides."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import common
import pandas as pd
import streamlit as st

from api import decision_log, nba_provider, services
from api.schemas import AS_OF_DATE, DecisionCreate

ctx = common.page("Team lead", "Nothing goes to a customer by SMS or email until the team lead approves the "
                  "nightly plan.", allowed_roles=("team_lead", "supervisor"))
role, scope = ctx["role"], ctx["scope"]
team = ctx.get("team_id") or st.selectbox("Team", services.teams() or ["-"])
plan_id = f"PLAN-{team}-{AS_OF_DATE:%Y%m%d}"

st.subheader(f"Nightly plan · {team}")
rows, real = nba_provider.nightly_plan(team)
if real:
    plan = pd.DataFrame(rows)
else:
    common.placeholder("Layer 4, Shardul", "the optimised nightly plan comes from "
                       "<code>decisioning.plan.nightly_plan(team_id)</code>. Shown below: the incumbent schedule "
                       "for this team's open cases, so the approval flow can be exercised.")
    try:
        wl = services.worklist(role, {"team_id": team} if role == "team_lead" else scope, limit=500)
        if role == "supervisor" and "assigned_team" in wl:
            wl = wl[wl["assigned_team"] == team]
        plan = wl[[c for c in ("case_id", "assigned_agent_id", "current_bucket", "current_dpd",
                               "next_scheduled_action", "nba_recommendation_last") if c in wl]]
        plan = plan[plan.get("next_scheduled_action").notna()] if "next_scheduled_action" in plan else plan
    except services.DataNotReady as e:
        plan = pd.DataFrame()
        common.empty_state("No plan data", str(e))

if len(plan):
    c = st.columns(3)
    c[0].metric("Planned contacts", len(plan))
    if "next_scheduled_action" in plan:
        vc = plan["next_scheduled_action"].value_counts()
        c[1].metric("SMS / email", int(vc.filter(like="sms").sum() + vc.filter(like="email").sum()))
        c[2].metric("Calls", int(vc.filter(like="call").sum()))
    st.dataframe(plan, hide_index=True, height=300, width="stretch")

prior = decision_log.read(stage="team_lead", limit=None)
prior = [r for r in prior if r.get("plan_id") == plan_id]
if prior:
    last = prior[0]
    st.info(f"Plan {plan_id}: **{last['decision']}** by {last['user_id']} at {last['logged_at_utc'][:19]} UTC"
            + (f" ({last['reason']})" if last.get("reason") else ""))

with st.form("plan-approval"):
    decision = st.radio("Decision", ["accept", "reject"], horizontal=True,
                        format_func=lambda d: {"accept": "Approve plan", "reject": "Send back"}[d])
    reason = st.text_input("Reason (required to send back)")
    if st.form_submit_button("Record approval", type="primary", disabled=not len(plan)):
        try:
            e = decision_log.append(DecisionCreate(
                stage="team_lead", role=role, user_id=f"lead-{team}", subject_type="nightly_plan", plan_id=plan_id,
                decision=decision, reason=reason or None, is_placeholder_recommendation=not real, source="app"))
            st.success(f"Logged {e.decision_id}.")
        except ValueError as err:
            st.error(str(err))

st.subheader("Agent overrides to review")
ov = [r for r in decision_log.read(limit=None) if r.get("is_override") and r.get("stage") == "agent"]
if ov:
    st.dataframe(pd.DataFrame(ov)[["logged_at_utc", "user_id", "case_id", "decision", "recommended_action",
                                   "final_action", "reason_code", "reason"]], hide_index=True, width="stretch")
else:
    st.caption("No overrides logged yet.")
