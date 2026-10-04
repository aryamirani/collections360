"""Supervisor: approve specialist-level hardship programmes, settlements, legal referrals and stop-contact decisions."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import common
import pandas as pd
import streamlit as st

from api import decision_log, nba_provider, services
from api.schemas import DecisionCreate

ctx = common.page("Supervisor approvals", "Hardship programmes approved at specialist level, settlements, legal "
                  "referrals and stop-contact need a supervisor before they reach the customer.",
                  allowed_roles=("supervisor",))
role = ctx["role"]

with st.spinner("Loading the queue ..."):
    rows, real = nba_provider.supervisor_queue()
if real:
    q = pd.DataFrame(rows)
else:
    common.placeholder("Layer 4", "the approval queue comes from "
                       "<code>decisioning.review.supervisor_queue()</code>. Shown below: open cases with financial "
                       "hardship recorded, as hardship-plan approvals, so the flow can be exercised.")
    try:
        wl = services.worklist(role, {}, limit=1000)
        q = wl[wl["hardship_flag"].astype(str).str.lower() == "true"] if "hardship_flag" in wl else wl.head(0)
        q = q.assign(approval_type="hardship_plan")
    except services.DataNotReady as e:
        q = pd.DataFrame()
        common.empty_state("No queue data", str(e))

if real and q.empty:
    common.empty_state("Nothing awaiting approval", "Items arrive from the nightly plan (`make nba`) and when an "
                       "agent changes a recommendation into a settlement, legal referral or stop contact.")

if len(q):
    c = st.columns(4)
    c[0].metric("Awaiting approval", len(q))
    if "approval_type" in q:
        vc = q["approval_type"].value_counts()
        c[1].metric("Hardship plans", int(vc.get("hardship_plan", 0)))
        c[2].metric("Stop contact", int(vc.get("stop_contact", 0)))
        c[3].metric("Settlement / legal", int(vc.get("settlement", 0) + vc.get("legal_referral", 0)))
    kinds = sorted(q["approval_type"].dropna().unique()) if "approval_type" in q else []
    pick = st.multiselect("Type", kinds)
    v = q[q["approval_type"].isin(pick)] if pick else q
    show = [c for c in ("approval_type", "case_id", "action_label", "source", "queue", "current_dpd", "total_overdue",
                        "assigned_agent_id", "approval_reason") if c in v]
    sel = st.dataframe(v[show], hide_index=True, height=260, width="stretch", on_select="rerun",
                       selection_mode="single-row")
    idx = sel.selection.rows[0] if sel.selection.rows else 0
    item = v.iloc[idx]
    st.markdown(f"**Selected:** `{item['case_id']}` · {item.get('approval_type', 'approval')}"
                + (f" · {item['action_label']}" if item.get("action_label") else ""))
    if item.get("explanation"):
        common.html(f"<div class='c360-card'>{item['explanation']}</div>")
    if item.get("approval_reason"):
        st.caption(f"Why it needs you: {item['approval_reason']}")
    with st.form("sup-approval"):
        decision = st.radio("Decision", ["accept", "modify", "reject"], horizontal=True,
                            format_func=lambda d: {"accept": "Approve", "modify": "Approve with changes",
                                                   "reject": "Decline"}[d])
        final = st.text_input("Changed plan (if approving with changes)")
        reason = st.text_area("Reason", height=70)
        if st.form_submit_button("Record decision", type="primary"):
            try:
                e = decision_log.append(DecisionCreate(
                    stage="supervisor", role=role, user_id="supervisor-demo",
                    subject_type=str(item.get("approval_type", "hardship_plan")), case_id=str(item["case_id"]),
                    decision=decision, reason=reason or None, final_action=final or None,
                    recommended_action=item.get("action"), model_version=item.get("model_version"),
                    rule_version=item.get("rule_version"), is_placeholder_recommendation=not real, source="app"))
                st.success(f"Logged {e.decision_id}.")
            except ValueError as err:
                st.error(str(err))

st.subheader("Recent supervisor decisions")
hist = decision_log.read(stage="supervisor", limit=50)
if hist:
    st.dataframe(pd.DataFrame(hist)[["logged_at_utc", "subject_type", "case_id", "decision", "final_action", "reason"]],
                 hide_index=True, width="stretch")
else:
    st.caption("None yet.")
