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

st.subheader(f"Nightly plan · {team} · {AS_OF_DATE:%a %d %b %Y}")
with st.spinner("Loading the plan ..."):
    rows, real = nba_provider.nightly_plan(team)
if real:
    plan = pd.DataFrame(rows)
    if plan.empty:
        common.empty_state("No open cases for this team", "Pick another team in the sidebar.")
else:
    common.placeholder("Layer 4", "the optimised nightly plan comes from "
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

if real and len(plan):
    held = plan["approval_status"].eq("held_until_team_lead") & plan["planned_channel"].isin(
        ["sms", "email", "push", "letter"])
    c = st.columns(5)
    c[0].metric("Cases", f"{len(plan):,}")
    c[1].metric("Calls", int(plan["planned_channel"].eq("call").sum()), help="agents act on each call on the NBA card")
    c[2].metric("Held for you", int(held.sum()), help="SMS / email / push / letters waiting for your approval")
    c[3].metric("Supervisor", int(plan["approval_status"].eq("awaiting_supervisor").sum()))
    c[4].metric("Value", f"${plan['expected_value_cad'].fillna(0).clip(lower=0).sum():,.0f}",
                help="expected recovery net of contact cost (models)")
    st.caption("Ranked by expected value under today's channel capacity and the team's agent shifts (greedy). "
               "Cases over capacity fall back to their next allowed action or are deferred. Hardship cases only "
               "get supportive options, and routing (representative, dispute, stop contact) needs no contact.")
    f = st.columns(3)
    ch = f[0].multiselect("Channel", sorted(plan["planned_channel"].dropna().unique()))
    stt = f[1].multiselect("Status", sorted(plan["approval_status"].dropna().unique()))
    only_h = f[2].toggle("Hardship cases only")
    v = plan
    if ch:
        v = v[v["planned_channel"].isin(ch)]
    if stt:
        v = v[v["approval_status"].isin(stt)]
    if only_h:
        v = v[v["hardship_safeguard"].fillna(False).astype(bool)]
    show = ["case_id", "agent_id", "action_label", "planned_channel", "start_local", "end_local", "time_zone",
            "p_response", "expected_value_cad", "approval_status", "allocation", "capacity_note", "current_dpd",
            "total_overdue", "incumbent_action"]
    sel = st.dataframe(v[[x for x in show if x in v]], hide_index=True, height=320, width="stretch",
                       on_select="rerun", selection_mode="single-row",
                       column_config={"p_response": st.column_config.ProgressColumn("P(response)", format="%.2f",
                                                                                    min_value=0, max_value=0.5),
                                      "expected_value_cad": st.column_config.NumberColumn("Value (CAD)",
                                                                                          format="$%.0f")})
    if sel.selection.rows:
        item = v.iloc[sel.selection.rows[0]]
        common.html(f"<div class='c360-card'><b>{item['case_id']}</b> · {item['action_label']}"
                    f"<p style='margin:6px 0 0 0'>{item['explanation']}</p></div>")
elif len(plan):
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
    st.markdown(f"**Approve plan `{plan_id}`**: releases the held SMS / email / push / letters for sending. "
                "Calls stay with the agents; supervisor items stay with the supervisor.")
    decision = st.radio("Decision", ["accept", "reject"], horizontal=True,
                        format_func=lambda d: {"accept": "Approve plan", "reject": "Send back"}[d])
    reason = st.text_input("Reason (required to send back)")
    if st.form_submit_button("Record approval", type="primary", disabled=not len(plan)):
        try:
            mv = plan["model_version"].dropna().iloc[0] if real and "model_version" in plan and \
                plan["model_version"].notna().any() else None
            e = decision_log.append(DecisionCreate(
                stage="team_lead", role=role, user_id=f"lead-{team}", subject_type="nightly_plan", plan_id=plan_id,
                decision=decision, reason=reason or None, model_version=mv, is_placeholder_recommendation=not real,
                source="app"))
            st.success(f"Logged {e.decision_id}. Message items now: "
                       f"{'approved to send' if decision == 'accept' else 'held (sent back)'}.")
        except ValueError as err:
            st.error(str(err))

st.subheader("Agent overrides to review")
ov = [r for r in decision_log.read(limit=None) if r.get("is_override") and r.get("stage") == "agent"]
if ov:
    st.dataframe(pd.DataFrame(ov)[["logged_at_utc", "user_id", "case_id", "decision", "recommended_action",
                                   "final_action", "reason_code", "reason"]], hide_index=True, width="stretch")
else:
    st.caption("No overrides logged yet.")
