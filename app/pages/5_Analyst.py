"""Analyst: plain-English questions -> answer card (intent chips, answer, SQL, sources, freshness, refusals)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import json

import common
import pandas as pd
import streamlit as st

from api.schemas import answer_card_to_dict

ctx = common.page("Ask the data", "Plain-English questions over the golden C360 and policies. You see how the "
                  "question was read, the SQL or documents used, and how fresh the data is.",
                  allowed_roles=("analyst", "strategy_analyst", "model_risk", "supervisor", "agent", "team_lead"))
role = ctx["role"]

try:
    import insight
    from insight import config as icfg
except Exception as e:  # Layer 2 not importable
    insight = None
    common.empty_state("Q&A not available yet", f"Layer 2 (`insight.answer`) could not be imported: {e}")
    st.stop()

EXAMPLES = [
    "How many collections cases are open today, by current bucket?",
    "What was the promise-kept rate for promises due in August 2026?",
    "How many call attempts can we make on a mid-stage account in a week?",
    "What is the hardship rate of cases opened in 2026, by primary product?",
    "List the gender and marital status of customers who broke a promise last month.",
]

ss = st.session_state
ss.setdefault("ask_q", "")
ex = st.columns(len(EXAMPLES))
for i, e in enumerate(EXAMPLES):
    if ex[i].button(e[:38] + ("..." if len(e) > 38 else ""), key=f"ex{i}", help=e, width="stretch"):
        ss["ask_q"] = e
with st.form("ask"):
    q = st.text_input("Question", value=ss["ask_q"], placeholder="e.g. What share of September 2026 outbound calls "
                      "were outside permitted hours, by province?")
    has_key = bool(getattr(icfg, "has_api_key", lambda: False)())
    use_llm = st.toggle("Use the LLM (otherwise rules and certified metrics only)", value=has_key, disabled=not has_key)
    go = st.form_submit_button("Ask", type="primary")


@st.cache_data(ttl=600, show_spinner="Thinking")
def run(question: str, role: str, use_llm: bool, agent_id: str | None, team_id: str | None) -> dict:
    return answer_card_to_dict(insight.answer(question, role=role, use_llm=use_llm, agent_id=agent_id,
                                              team_id=team_id))


if go and q.strip():
    ss["ask_q"] = q
    try:
        ss["card"] = run(q.strip(), role, use_llm, ctx.get("agent_id"), ctx.get("team_id"))
    except Exception as e:
        st.error(f"Layer 2 error: {e}")
card = ss.get("card")
if not card:
    st.stop()


def render(card: dict) -> None:
    if card.get("refused"):
        st.error(f"**Refused** ({card.get('refusal_category') or 'out of scope'}): {card.get('refusal_reason') or ''}",
                 icon=":material/block:")
        if card.get("guard_trace"):
            st.caption("Scope guard: " + " → ".join(card["guard_trace"]))
        return
    it = card.get("intent") or {}
    chips = [common.chip(f"route: {card.get('route')}", "info")]
    if it.get("metric"):
        chips.append(common.chip(f"metric: {it['metric']}" + (" (certified)" if it.get("certified") else ""), "good"))
    for f in it.get("filters") or []:
        chips.append(common.chip(f"{f.get('column')} {f.get('op')} {f.get('value')}"))
    for d in it.get("dimensions") or []:
        chips.append(common.chip(f"by {d}"))
    if it.get("time"):
        t = it["time"]
        chips.append(common.chip(f"time: {t.get('label') or (str(t.get('start')) + ' to ' + str(t.get('end')))}"))
    common.html("<div style='margin-bottom:8px'>" + "".join(chips) + "</div>")

    st.markdown(f"### {card.get('answer_text') or ''}")
    if card.get("summary"):
        st.markdown(card["summary"])
    if card.get("rows"):
        st.dataframe(pd.DataFrame(card["rows"], columns=card.get("columns") or None), hide_index=True, width="stretch")
        if card.get("truncated"):
            st.caption(f"Showing part of {card.get('row_count')} rows.")
    for cv in card.get("caveats") or []:
        st.caption(f"Note: {cv}")
    c1, c2 = st.columns(2)
    with c1:
        if card.get("sql"):
            with st.expander("SQL", expanded=True):
                st.code(card["sql"], language="sql")
    with c2:
        if card.get("sources"):
            with st.expander("Sources", expanded=True):
                for s in card["sources"]:
                    ver = f" v{s['version']}" if s.get("version") else ""
                    st.markdown(f"- **{s.get('ref')}**{ver} {s.get('title') or ''}")
                    if s.get("snippet"):
                        st.caption(s["snippet"][:300])
        if card.get("freshness"):
            st.caption("Freshness: " + ", ".join(f"{k}: {v}" for k, v in card["freshness"].items()))
    if it and hasattr(insight, "recompile"):
        with st.expander("Edit how the question was read (recompiles without the LLM)"):
            txt = st.text_area("Intent (JSON)", json.dumps(it, indent=2, default=str), height=200)
            if st.button("Recompile"):
                try:
                    from insight.models import AnswerCard

                    obj = AnswerCard.model_validate({**card, "intent": json.loads(txt)})
                    ss["card"] = answer_card_to_dict(insight.recompile(obj))
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not recompile: {e}")
    if card.get("followups"):
        st.caption("Follow-ups: " + " · ".join(card["followups"]))
    if card.get("timings_ms"):
        st.caption("Timings (ms): " + ", ".join(f"{k} {v}" for k, v in card["timings_ms"].items()))


render(card)
