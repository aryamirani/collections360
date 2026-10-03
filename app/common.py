"""Shared Streamlit helpers: path bootstrap, page chrome, role selector, cards and empty states.

Every page starts with:

    import common
    ctx = common.page("Agent desktop", allowed_roles=("agent", "team_lead", "supervisor"))

`ctx` is {"role", "scope", "agent_id", "team_id"}. Data comes from api.services / api.decision_log /
api.nba_provider directly (same code and secure views as the FastAPI app), so the UI works without the API.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd
import streamlit as st

from api import services
from api.schemas import AS_OF_DATE
from governance.views import ROLES, role_policy

ROLE_LABELS = {r: role_policy(r)["label"] for r in ROLES}
DEMO_CUSTOMER = "GC-00002938E115"  # keys in all five source systems (CRM EUH-5504)

CSS = """
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .c360-sub {color: #5b6472; font-size: 0.9rem; margin-top: -0.6rem; margin-bottom: 0.8rem;}
  .c360-card {border: 1px solid #e3e7ee; border-radius: 10px; padding: 14px 16px; background: #ffffff;
              margin-bottom: 12px;}
  .c360-card h4 {margin: 0 0 6px 0; font-size: 0.95rem; color: #1d2733;}
  .c360-muted {color: #6b7480; font-size: 0.85rem;}
  .chip {display: inline-block; padding: 2px 9px; margin: 2px 4px 2px 0; border-radius: 999px; font-size: 0.78rem;
         border: 1px solid #d5dbe5; background: #f5f7fa; color: #2b3542; white-space: nowrap;}
  .chip-good {background: #e8f5ee; border-color: #b7e0c8; color: #1e6b3f;}
  .chip-warn {background: #fff6e5; border-color: #f3d9a4; color: #8a5a00;}
  .chip-bad {background: #fdecec; border-color: #f2c0c0; color: #9b1c1c;}
  .chip-info {background: #e9f1fb; border-color: #bcd3f0; color: #1d4f8c;}
  .placeholder {border: 1px dashed #c9a227; background: #fffbea; color: #6b5300; border-radius: 8px;
                padding: 8px 12px; font-size: 0.85rem; margin-bottom: 10px;}
  .kv {display: grid; grid-template-columns: 160px 1fr; row-gap: 3px; font-size: 0.88rem;}
  .kv div:nth-child(odd) {color: #6b7480;}
  [data-testid="stMetricValue"] {font-size: 1.35rem;}
</style>
"""


def chip(text: str, kind: str = "") -> str:
    cls = f"chip chip-{kind}" if kind else "chip"
    return f'<span class="{cls}">{text}</span>'


def chips(items, kind: str = "") -> str:
    return "".join(chip(str(i), kind) for i in items)


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def placeholder(owner: str, what: str) -> None:
    html(f'<div class="placeholder"><b>Placeholder ({owner})</b>: {what}</div>')


def empty_state(title: str, how: str) -> None:
    st.info(f"**{title}**\n\n{how}", icon=":material/hourglass_empty:")


def confidence_kind(p: float | None) -> str:
    if p is None:
        return ""
    return "good" if p >= 0.95 else ("warn" if p >= 0.70 else "bad")


@st.cache_data(ttl=600, show_spinner=False)
def agents() -> pd.DataFrame:
    return pd.DataFrame(services.agents_with_open_cases())


def _sidebar() -> dict:
    ss = st.session_state
    ss.setdefault("_role", "agent")
    with st.sidebar:
        st.markdown("### Collections360")
        st.caption(f"As of {AS_OF_DATE:%d %b %Y} (release snapshot)")
        role = st.selectbox("Signed in as", ROLES, index=ROLES.index(ss["_role"]),
                            format_func=lambda r: ROLE_LABELS[r], key="role_widget")
        ss["_role"] = role
        pol = role_policy(role)
        scope: dict = {}
        ag = agents()
        if pol.get("row_scope") == "own_queue":
            opts = ag["agent_id"].tolist() if len(ag) else []
            ss.setdefault("_agent_id", "AG-7224" if "AG-7224" in opts else (opts[0] if opts else ""))
            if opts:
                idx = opts.index(ss["_agent_id"]) if ss["_agent_id"] in opts else 0
                ss["_agent_id"] = st.selectbox("Agent ID", opts, index=idx, key="agent_widget",
                                               help="Demo sign-in: agents with open cases, busiest first")
            else:
                ss["_agent_id"] = st.text_input("Agent ID", ss["_agent_id"])
            scope["agent_id"] = ss["_agent_id"]
        if pol.get("row_scope") == "own_team":
            opts = services.teams()
            ss.setdefault("_team_id", opts[0] if opts else "")
            if opts:
                idx = opts.index(ss["_team_id"]) if ss["_team_id"] in opts else 0
                ss["_team_id"] = st.selectbox("Team", opts, index=idx, key="team_widget")
            else:
                ss["_team_id"] = st.text_input("Team ID", ss["_team_id"])
            scope["team_id"] = ss["_team_id"]
        with st.expander("What this role can see", expanded=False):
            cols = pol["columns"]
            st.markdown(
                f"- Direct PII: **{cols['Direct PII']}**\n- Quasi-identifiers: **{cols['Quasi-identifier']}**\n"
                f"- Protected attributes: **{cols['Protected attribute']}**\n- Proxies: **{pol.get('proxy', 'drop')}**\n"
                f"- Hardship (Restricted): **{cols['Restricted']}**\n- Rows: **{pol.get('row_scope')}**"
                + ("\n- Aggregates only" if pol.get("aggregate_only") else ""))
            st.caption(pol["description"])
    return {"role": role, "scope": scope, "agent_id": scope.get("agent_id"), "team_id": scope.get("team_id")}


def page(title: str, subtitle: str = "", allowed_roles: tuple[str, ...] | None = None, icon: str = "") -> dict:
    st.set_page_config(page_title=f"{title} · Collections360", layout="wide", page_icon=icon or None)
    html(CSS)
    ctx = _sidebar()
    st.title(title)
    if subtitle:
        html(f'<div class="c360-sub">{subtitle}</div>')
    if allowed_roles and ctx["role"] not in allowed_roles:
        st.warning(f"This page is for: {', '.join(ROLE_LABELS[r] for r in allowed_roles)}. "
                   f"Switch role in the sidebar.", icon=":material/lock:")
        st.stop()
    return ctx


def df_clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(object).where(df.notna(), None)
