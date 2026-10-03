"""Data steward: review uncertain identity matches side by side; decisions are saved as labels."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (common, components)

import common
import pandas as pd
import streamlit as st

from api import services
from api.schemas import StewardDecisionCreate

ctx = common.page("Match review", "Uncertain identity links (probability 0.70-0.95, or blocked by a guard). "
                  "Your decisions are saved to data/identity/steward_decisions.parquet and feed back to matching.",
                  allowed_roles=("data_steward",))

stats = services.steward_stats()
if not stats:
    common.empty_state("Steward queue not built yet", "Run identity resolution: `make identity`.")
    st.stop()

c = st.columns(4)
c[0].metric("Items in queue", f"{stats['total']:,}")
c[1].metric("Reviewed", f"{stats['decided']:,}")
c[2].metric("Same person", stats["by_decision"].get("same_person", 0))
c[3].metric("Different people", stats["by_decision"].get("different_people", 0))

reasons = ["(all)"] + list(stats["by_reason"])
f1, f2 = st.columns([2, 1])
reason = f1.selectbox("Reason", reasons, format_func=lambda r: r if r == "(all)" else
                      f"{r.replace('_', ' ')} ({stats['by_reason'][r]:,})")
status = f2.selectbox("Show", ["open", "all"])


@st.cache_data(ttl=30, show_spinner=False)
def load(reason: str | None, status: str, n_decided: int) -> pd.DataFrame:
    return services.steward_queue(status=status, reason=reason, limit=200)


q = load(None if reason == "(all)" else reason, status, stats["decided"])
if not len(q):
    st.success("Nothing left to review for this filter.")
    st.stop()

ss = st.session_state
ss.setdefault("steward_pos", 0)
ss["steward_pos"] = min(ss["steward_pos"], len(q) - 1)
nav = st.columns([1, 1, 6])
if nav[0].button("Previous", disabled=ss["steward_pos"] == 0):
    ss["steward_pos"] -= 1
    st.rerun()
if nav[1].button("Next", disabled=ss["steward_pos"] >= len(q) - 1):
    ss["steward_pos"] += 1
    st.rerun()
it = q.iloc[ss["steward_pos"]]
nav[2].caption(f"Item {ss['steward_pos'] + 1} of {len(q)} shown · `{it['steward_item_id']}`")

p = it.get("match_probability")
common.html(
    f"<div class='c360-card'><b>{it.get('system_l')}</b> {it.get('record_id_l')} &nbsp;vs&nbsp; "
    f"<b>{it.get('system_r')}</b> {it.get('record_id_r')}<br>"
    f"{common.chip(f'probability {p:.3f}', common.confidence_kind(p))}{common.chip(str(it.get('reason')), 'warn')}"
    f"{common.chip('rule: ' + str(it.get('rule')))}"
    f"<p style='margin:8px 0 0 0'>{it.get('what_differs') or ''}</p>"
    + (f"<p class='c360-muted'>{it.get('evidence')}</p>" if it.get("evidence") else "")
    + (f"<p class='c360-muted'>LLM note: {it.get('llm_note')}</p>" if it.get("llm_note") else "")
    + "</div>")

fields = ["name", "dob", "phone", "postal"]
levels = {"name": "level_given", "dob": "level_dob", "phone": "level_phone", "postal": "level_postal"}
side = pd.DataFrame({
    "field": fields,
    "left": [it.get(f"{f}_l") for f in fields],
    "right": [it.get(f"{f}_r") for f in fields],
    "comparison": [it.get(f"{levels[f]}_label") for f in fields],
})
st.dataframe(side.astype(str).replace({"None": "", "NaT": "", "nan": ""}), hide_index=True, width="stretch")
lv = {k.replace("level_", "").replace("_label", ""): it[k] for k in it.index
      if k.startswith("level_") and k.endswith("_label") and isinstance(it[k], str)}
if lv:
    st.caption("All comparison levels: " + " · ".join(f"{k}: {v}" for k, v in lv.items()))
st.caption(f"Golden IDs today: left `{it.get('golden_l')}`, right `{it.get('golden_r')}`")

with st.form(f"steward-{it['steward_item_id']}"):
    note = st.text_input("Note (optional)")
    b = st.columns(3)
    same = b[0].form_submit_button("Same person", type="primary")
    diff = b[1].form_submit_button("Different people")
    unsure = b[2].form_submit_button("Unsure, skip")
choice = "same_person" if same else "different_people" if diff else "unsure" if unsure else None
if choice:
    services.record_steward_decision(StewardDecisionCreate(steward_item_id=it["steward_item_id"], decision=choice,
                                                           reviewer="steward-demo", note=note or None))
    st.toast(f"Saved: {choice.replace('_', ' ')}")
    load.clear()
    st.rerun()

with st.expander("Recent decisions"):
    d = services.steward_decisions()
    if len(d):
        st.dataframe(d.sort_values("decided_at_utc", ascending=False).head(50), hide_index=True, width="stretch")
    else:
        st.caption("None yet.")
