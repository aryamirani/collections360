"""Agent desktop: worklist, customer 360, NBA card, accept / modify / reject."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import common
import streamlit as st
from components import render_c360, render_nba, review_form

from api import nba_provider, services

ctx = common.page("Agent desktop", "Your queue, one customer view across all five systems, and the next best "
                  "action with its reasons.", allowed_roles=("agent", "team_lead", "supervisor"))
role, scope = ctx["role"], ctx["scope"]


@st.cache_data(ttl=120, show_spinner="Loading worklist")
def load_worklist(role: str, scope_items: tuple) -> object:
    return services.worklist(role, dict(scope_items), limit=300)


try:
    wl = load_worklist(role, tuple(sorted(scope.items())))
except services.DataNotReady as e:
    common.empty_state("Worklist not available yet", f"{e}. Build silver first: `make silver`.")
    wl = None

case_id = None
top = st.columns([3, 2])
with top[0]:
    if wl is not None and len(wl):
        st.markdown(f"**Open cases** ({len(wl)} shown, worst first)")
        cols = [c for c in ("case_id", "queue", "current_bucket", "current_dpd", "total_overdue", "hardship_flag",
                            "current_ptp_due_date", "next_scheduled_action", "assigned_agent_id") if c in wl]
        sel = st.dataframe(wl[cols], hide_index=True, height=230, width="stretch", on_select="rerun",
                           selection_mode="single-row", key="worklist")
        rows = sel.selection.rows if sel and hasattr(sel, "selection") else []
        case_id = wl.iloc[rows[0]]["case_id"] if rows else wl.iloc[0]["case_id"]
    elif wl is not None:
        common.empty_state("No open cases in this queue", "Pick another agent in the sidebar.")
with top[1]:
    st.markdown("**Look up a customer**")
    q = st.text_input("Golden ID, CRM ID, source key or case ID", placeholder=common.DEMO_CUSTOMER,
                      label_visibility="collapsed")
    st.caption(f"Demo: `{common.DEMO_CUSTOMER}` has keys in all five systems.")

gid = None
if q:
    gid = services.resolve_golden_id(q)
    case_id = q if q.startswith("CS-") else None  # otherwise taken from the customer's open case below
    if not gid:
        st.error(f"No golden customer found for {q!r}.")
elif case_id:
    gid = services.golden_id_for_case(case_id)

st.divider()
left, right = st.columns([3, 2], gap="large")
view = None
with left:
    st.subheader("Customer 360")
    if gid:
        try:
            view = services.get_c360(gid, role=role, scope=scope).model_dump(mode="json")
        except services.DataNotReady as e:
            common.empty_state("Customer 360 not built yet", f"{e}. Run `make identity` (and `make gold`).")
        except services.NotVisible as e:
            st.warning(str(e), icon=":material/lock:")
        if view:
            render_c360(view)
            case_id = case_id or view.get("open_case_id")
    else:
        common.empty_state("Pick a case", "Select a case in the worklist or look up a customer.")

with right:
    st.subheader("Next best action")
    if case_id:
        st.caption(f"Case `{case_id}`")
        nba = nba_provider.get_nba(case_id, services.case_context(case_id))
        render_nba(nba)
        review_form(nba, user_id=ctx.get("agent_id") or f"{role}-demo", role=role,
                    stage="agent" if role == "agent" else role)
    else:
        common.empty_state("No open case", "This customer has no open collections case.")
