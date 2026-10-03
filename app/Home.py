"""Collections360 home: pipeline status and where each role works.  Run: make app"""

from __future__ import annotations

import common
import duckdb
import streamlit as st

from api import nba_provider, services
from governance.views import qliteral

ctx = common.page("Collections360", "One customer view and a Next Best Action, with reasons, for collections agents. "
                  "Maple Bank synthetic data, snapshot 28 Sep 2026.")

status = services.data_status()
p = services.paths()


@st.cache_data(ttl=300, show_spinner=False)
def headline() -> dict:
    out = {}
    con = services.connect()
    try:
        if p["golden_summary"].exists():
            q = f"read_parquet({qliteral(str(p['golden_summary']))})"
            out["golden"], out["five"], out["records"] = con.execute(
                f"SELECT count(*), count(*) FILTER (n_systems = 5), sum(n_records) FROM {q}").fetchone()
        if p["steward_queue"].exists():
            out["steward"] = services.steward_stats().get("total", 0)
        if p["silver_cases"].exists():
            q = f"read_parquet({qliteral(str(p['silver_cases']))})"
            out["open_cases"] = con.execute(f"SELECT count(*) FROM {q} WHERE case_status = 'open'").fetchone()[0]
    except duckdb.Error:
        pass
    return out


h = headline()
c = st.columns(4)
c[0].metric("Golden customers", f"{h['golden']:,}" if "golden" in h else "not built")
c[1].metric("In all 5 source systems", f"{h['five']:,}" if "five" in h else "-")
c[2].metric("Open collections cases", f"{h['open_cases']:,}" if "open_cases" in h else "not built")
c[3].metric("Matches awaiting a steward", f"{h['steward']:,}" if "steward" in h else "not built")

st.subheader("Pipeline status")


def layer_row(name: str, ok: bool, detail: str, owner: str) -> str:
    return (f"<tr><td>{name}</td><td>{common.chip('ready', 'good') if ok else common.chip('pending', 'warn')}</td>"
            f"<td class='c360-muted'>{detail}</td><td class='c360-muted'>{owner}</td></tr>")


try:
    import insight  # noqa: F401

    l2 = True
except Exception:
    l2 = False

rows = [
    layer_row("Layer 1 · Silver (dbt)", status["silver_cases"], "data/silver/*.parquet", "Arya"),
    layer_row("Layer 1 · Identity resolution", status["golden_summary"], "data/identity/ crosswalk, steward queue", "Arya"),
    layer_row("Layer 1 · Gold C360", status["gold_c360"],
              "data/gold/c360_customer.parquet (until built, the C360 panel uses identity + silver)", "Arya"),
    layer_row("Layer 1 · DQ register", status["dq_issues"], "data/dq/dq_issues.parquet", "Arya"),
    layer_row("Layer 2 · Q&A (insight.answer)", l2, "scope guard, NL to SQL, document RAG", "Arya"),
    layer_row("Layer 3 · Feature store", status["feature_list"],
              "features/feature_list.yaml, offline training set, online SQLite store, text insights", "Naman"),
    layer_row("Layer 4 · NBA and review", nba_provider.decisioning_available(),
              "guardrail, hardship safeguard, models (make train), nightly plan (make nba), review, replay", "Shardul"),
    layer_row("Decision log", status["decision_log"], "data/decisions/decision_log.jsonl", "shared"),
]
common.html("<table style='width:100%;font-size:0.9rem'><tr><th align=left>Component</th><th align=left>Status</th>"
            "<th align=left>Output</th><th align=left>Owner</th></tr>" + "".join(rows) + "</table>")

st.subheader("Where each role works")
cols = st.columns(3)
pages = [
    ("Agent desktop", "agent, team lead, supervisor", "Worklist, customer 360 with match confidence and lineage, "
     "NBA card with reasons, accept / modify / reject with a reason."),
    ("Team lead", "team lead, supervisor", "Approve the nightly contact plan before any SMS or email; review overrides."),
    ("Supervisor", "supervisor", "Approve hardship plans, settlements, legal referrals and stop-contact."),
    ("Data steward", "data steward", "Review uncertain identity matches side by side; labels feed back to matching."),
    ("Analyst", "analyst, strategy analyst, model risk", "Ask in plain English; see the intent, SQL, sources and freshness. "
     "Out-of-scope questions are refused with a reason."),
    ("Audit", "model risk, supervisor", "Decision log, replay, governance tags and fairness."),
]
for i, (name, who, what) in enumerate(pages):
    with cols[i % 3]:
        common.html(f"<div class='c360-card'><h4>{name}</h4><div class='c360-muted'>{who}</div>"
                    f"<div style='font-size:0.88rem;margin-top:6px'>{what}</div></div>")

st.caption(f"Demo customer with keys in all five systems: `{common.DEMO_CUSTOMER}` (CRM EUH-5504). "
           "Governance: protected attributes and proxies never reach a decision (CI test), PII is masked per role.")
