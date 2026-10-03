"""Audit: decision log, replay, governance tags, fairness and monitoring (model risk, read-only)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import json

import common
import pandas as pd
import streamlit as st

from api import decision_log, nba_provider, services
from governance.tags import load_tags
from governance.views import ROLES, role_policy

ctx = common.page("Audit and governance", "Every recommendation and human decision is logged and can be replayed. "
                  "Read-only.", allowed_roles=("model_risk", "supervisor"))

tab_log, tab_gov, tab_fair = st.tabs(["Decision log", "Governance", "Fairness and monitoring"])

with tab_log:
    rows = decision_log.read(limit=None)
    if not rows:
        common.empty_state("No decisions logged yet", "Decisions appear here when agents, team leads or supervisors "
                           "act on a recommendation (Agent desktop).")
    else:
        df = pd.DataFrame(rows)
        c = st.columns(4)
        c[0].metric("Decisions", len(df))
        c[1].metric("Accepted", f"{(df['decision'] == 'accept').mean():.0%}")
        c[2].metric("Overrides", f"{df['is_override'].mean():.0%}")
        c[3].metric("On placeholder NBA", f"{df['is_placeholder_recommendation'].mean():.0%}")
        f = st.columns(3)
        stage = f[0].selectbox("Stage", ["(all)"] + sorted(df["stage"].dropna().unique()))
        dec = f[1].selectbox("Decision", ["(all)", "accept", "modify", "reject"])
        user = f[2].text_input("User")
        v = df
        if stage != "(all)":
            v = v[v["stage"] == stage]
        if dec != "(all)":
            v = v[v["decision"] == dec]
        if user:
            v = v[v["user_id"].str.contains(user, case=False, na=False)]
        cols = ["decision_id", "logged_at_utc", "stage", "user_id", "subject_type", "case_id", "decision",
                "recommended_action", "final_action", "reason_code", "reason"]
        sel = st.dataframe(v[[c for c in cols if c in v]], hide_index=True, height=280, width="stretch",
                           on_select="rerun", selection_mode="single-row")
        if sel.selection.rows:
            entry = v.iloc[sel.selection.rows[0]].to_dict()
            st.markdown(f"**{entry['decision_id']}**")
            a, b = st.columns(2)
            with a:
                st.caption("Logged recommendation (snapshot)")
                snap = entry.get("nba_snapshot")
                st.json(snap if isinstance(snap, dict) else {}, expanded=False)
            with b:
                st.caption("Replay")
                if st.button("Replay this decision"):
                    res = nba_provider.replay(entry)
                    if not res.get("available"):
                        common.placeholder("Layer 4, Shardul", "replay re-runs the logged features through the "
                                           "logged model and rule versions (<code>decisioning.replay.replay</code>).")
                    st.json(json.loads(json.dumps(res, default=str)), expanded=False)
        if st.button("Export decision log to Parquet"):
            out = decision_log.export_parquet()
            st.success(f"Wrote {out}")

with tab_gov:
    tags = load_tags()
    s = tags["summary"]
    c = st.columns(5)
    c[0].metric("Columns tagged", f"{s['columns']:,}")
    c[1].metric("Direct PII", s["by_tag"]["Direct PII"])
    c[2].metric("Protected", s["by_tag"]["Protected attribute"])
    c[3].metric("Proxies", s["proxy"])
    c[4].metric("Blocked from decisions", s["blocked_from_decisions"])
    st.markdown("**Protected grounds and the columns that carry them** (never in decisions; CI test "
                "`tests/test_governance.py` blocks the build)")
    st.dataframe(pd.DataFrame([{"ground": g, "columns": len(cols), "examples": ", ".join(cols[:4])}
                               for g, cols in tags["protected_grounds"].items()]), hide_index=True, width="stretch")
    st.markdown("**Role access matrix**")
    st.dataframe(pd.DataFrame([{"role": r, **{k: v for k, v in role_policy(r)["columns"].items()},
                                "proxy": role_policy(r).get("proxy"), "rows": role_policy(r).get("row_scope"),
                                "aggregates only": role_policy(r).get("aggregate_only")} for r in ROLES]),
                 hide_index=True, width="stretch")
    dq = services.dq_summary(50)
    if dq is not None:
        st.markdown("**Data-quality issue register** (top rows)")
        st.dataframe(dq, hide_index=True, width="stretch")

with tab_fair:
    common.placeholder("Layer 4 / glue", "fairness (Fairlearn parity of recommended action intensity across "
                       "protected grounds, offline only), calibration and drift monitoring, and the kill-switch back "
                       "to the incumbent strategy arrive with the models.")
    st.markdown("- Protected attributes are read only here, in aggregate, by model risk (`governance/roles.yaml`).\n"
                "- Hardship can only lower pressure: Layer 4's monotone counterfactual test.\n"
                "- Kill-switch: falls back to `collections_cases.nba_recommendation_last` (the incumbent engine).")
