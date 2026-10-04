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
                        common.placeholder("Layer 4", "replay re-runs the logged features through the "
                                           "logged model and rule versions (<code>decisioning.replay.replay</code>).")
                    elif "match" in res:
                        (st.success if res["match"] else st.warning)(
                            "Replay matches the logged decision." if res["match"] else
                            f"Replay differs: {res.get('differences') or res.get('note')}")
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
    from decisioning import killswitch
    from models.registry import models_dir

    st.markdown("**Kill-switch.** Serve the incumbent engine's action instead of the model's pick. The guardrail, "
                "the hardship safeguard and the monotone cap still apply.")
    ks = killswitch.state()
    k = st.columns([1, 3])
    k[0].metric("Kill-switch", "ON" if ks.get("enabled") else "off")
    if ks.get("set_by"):
        k[1].caption(f"Last change by {ks.get('set_by')} at {ks.get('set_at_utc', '')}: {ks.get('reason', '')}")
    with st.form("killswitch"):
        reason = st.text_input("Reason (required)")
        label = "Turn OFF (back to model ranking)" if ks.get("enabled") else "Turn ON (serve the incumbent)"
        if st.form_submit_button(label, type="primary"):
            try:
                killswitch.set_state(not ks.get("enabled"), f"{ctx['role']}-demo", reason)
                st.success("Kill-switch updated; the next recommendation uses it.")
            except ValueError as err:
                st.error(str(err))
    hist = killswitch.history(10)
    if hist:
        st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch")

    def _meta(name: str) -> dict | None:
        p = models_dir() / name / "current.json"
        if not p.exists():
            return None
        v = json.loads(p.read_text())["version"]
        return json.loads((models_dir() / name / v / "meta.json").read_text())

    def _eval(m: dict) -> tuple[str, dict]:
        """The model's out-of-sample evaluation: v1 models keep a `test` split; v2 keeps snapshot hold-outs
        (latest first), with this model's own scores under its version key."""
        mt = m.get("metrics") or {}
        if "test" in mt:
            return "test", mt["test"]
        hold = mt.get("holdouts") or {}
        if hold:
            snap = max(hold)
            h = hold[snap]
            mine = h.get("v2") or next((v for k, v in h.items() if isinstance(v, dict) and "auc" in v
                                        and k != "v1"), None) or h.get("v1") or {}
            return f"hold-out {snap}", mine
        return "valid", mt.get("valid") or {}

    cure, resp = _meta("cure_30d"), _meta("contact_response")
    st.markdown("**Models in service** (`docs/model_card.md`)")
    if cure is None:
        common.empty_state("No trained models", "Run `make train`; until then the rule baseline serves.")
    else:
        rows = []
        for m in (cure, resp):
            if m:
                label, t = _eval(m)
                rows.append({"model": m["name"], "version": m["version"], "evaluated on": label,
                             "AUC": t.get("auc"), "Brier": t.get("brier"),
                             "Brier (base rate)": t.get("brier_base_rate"), "ECE": t.get("ece"),
                             "features": len(m["features"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        label, t = _eval(cure)
        cal = pd.DataFrame(t.get("calibration") or [])
        if len(cal):
            try:
                import plotly.graph_objects as go

                fig = go.Figure([go.Scatter(x=cal["p_mean"], y=cal["observed"], mode="lines+markers", name=label),
                                 go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                                            line={"dash": "dot", "color": "#999"})])
                fig.update_layout(height=280, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                                  title=f"P(cure within 30 days): calibration ({label})", xaxis_title="predicted",
                                  yaxis_title="observed")
                st.plotly_chart(fig, width="stretch")
            except ImportError:
                st.dataframe(cal, hide_index=True)
        closed = (cure.get("metrics") or {}).get("test_closed_by_snapshot")
        if closed:
            st.caption("Test AUC needs context: many test-month cases are still open (cure = 0) and the features "
                       f"separate that open book; among cases closed by 28 Sep the AUC is {closed['auc']}.")
        else:
            st.caption("Evaluated on a snapshot-style hold-out: cases open at the hold-out date, scored mid-case the "
                       "way they are served (see `docs/model_card.md`).")

    fair_p = models_dir() / "fairness.json"
    st.markdown("**Fairness** (offline, model risk view, aggregates only; `docs/fairness_report.md`)")
    if ctx["role"] != "model_risk":  # protected-group results are for model risk only (governance/roles.yaml)
        st.caption("Results by protected group are shown to the model risk role only.")
    elif fair_p.exists():
        fr = json.loads(fair_p.read_text())["decisions"]
        if fr.get("available"):
            st.dataframe(pd.DataFrame([{"attribute": a["label"], **a["gaps"]} for a in fr["attributes"].values()
                                       if a["gaps"]]), hide_index=True, width="stretch")
            st.caption("pressure_gap = largest minus smallest group mean pressure (0-5); DI ratio = smallest group "
                       "share of high-pressure recommendations / largest (< 0.8 flagged). Incumbent shown alongside.")
    else:
        common.empty_state("Fairness check not run", "Run `make fairness` (after `make nba`).")

    bt_p = models_dir() / "backtest.json"
    st.markdown("**Backtest vs the incumbent** (`docs/backtest_report.md`)")
    if bt_p.exists():
        bt = json.loads(bt_p.read_text())
        a, b = bt.get("book", {}), bt.get("off_policy", {})
        c = st.columns(4)
        if a.get("available"):
            c[0].metric("Incumbent recs breaking a rule today", f"{a['incumbent_blocked_today']:,}",
                        f"{a['incumbent_blocked_share']:.1%} of cases", delta_color="off")
            c[1].metric("Hardship cases: mean pressure", a["hardship_our_pressure"],
                        f"incumbent {a['hardship_incumbent_pressure']}", delta_color="off")
        if b.get("available"):
            c[2].metric("Response rate per contact", f"{b['collections360']['response_rate_dr']:.1%}",
                        f"{b['lift']['response_rate_pts'] * 100:+.1f} pts vs incumbent")
            c[3].metric("Recovery per contact", f"${b['collections360']['recovery_per_contact_cad_dr']:.2f}",
                        f"{b['lift']['net_per_contact_cad']:+.2f} CAD net vs incumbent")
    else:
        common.empty_state("Backtest not run", "Run `make backtest` (after `make nba`).")

    st.markdown("**Replay check**: re-run fresh recommendations from their logged versions; every field must match.")
    if st.button("Replay 10 open cases"):
        from decisioning.replay import replay_sample

        try:
            ids = services.worklist("supervisor", {}, limit=10)["case_id"].tolist()
            res = replay_sample(ids)
            (st.success if res["matched"] == res["cases"] else st.warning)(
                f"Replay matched {res['matched']} of {res['cases']} recommendations field by field.")
            st.json(res, expanded=False)
        except Exception as err:  # noqa: BLE001  demo button: show the error, never crash the page
            st.error(str(err))
    st.markdown("- Protected attributes are read only here, in aggregate, by model risk (`governance/roles.yaml`).\n"
                "- Hardship can only lower pressure: `tests/test_decisioning_monotone.py` (synthetic, 2,695 pairs) and "
                "`tests/test_decisioning_data.py` (real cases with the models ranking).\n"
                "- Kill-switch falls back to `collections_cases.nba_recommendation_last` (the incumbent engine).")
