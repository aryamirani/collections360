"""Supervisor: approve hardship plans, settlements, legal referrals and stop-contact decisions."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import common
import pandas as pd
import streamlit as st

from api import decision_log, nba_provider, services
from api.schemas import DecisionCreate

ctx = common.page("Supervisor approvals", "Hardship plans, settlements, legal referrals and stop-contact need a "
                  "supervisor before they reach the customer.", allowed_roles=("supervisor",))
role = ctx["role"]

rows, real = nba_provider.supervisor_queue()
if real:
    q = pd.DataFrame(rows)
else:
    common.placeholder("Layer 4, Shardul", "the approval queue comes from "
                       "<code>decisioning.review.supervisor_queue()</code>. Shown below: open cases with financial "
                       "hardship recorded, as hardship-plan approvals, so the flow can be exercised.")
    try:
        wl = services.worklist(role, {}, limit=1000)
        q = wl[wl["hardship_flag"].astype(str).str.lower() == "true"] if "hardship_flag" in wl else wl.head(0)
        q = q.assign(approval_type="hardship_plan")
    except services.DataNotReady as e:
        q = pd.DataFrame()
        common.empty_state("No queue data", str(e))

if len(q):
    st.metric("Awaiting approval", len(q))
    show = [c for c in ("approval_type", "case_id", "queue", "current_bucket", "current_dpd", "total_overdue",
                        "assigned_agent_id") if c in q]
    sel = st.dataframe(q[show], hide_index=True, height=260, width="stretch", on_select="rerun",
                       selection_mode="single-row")
    idx = sel.selection.rows[0] if sel.selection.rows else 0
    item = q.iloc[idx]
    st.markdown(f"**Selected:** `{item['case_id']}` · {item.get('approval_type', 'approval')}")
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
                    is_placeholder_recommendation=not real, source="app"))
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
