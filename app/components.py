"""Reusable panels: customer 360, NBA card, review form."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from common import chip, chips, confidence_kind, html, placeholder

from api import decision_log
from api.schemas import ACTION_CATALOGUE, REASON_CODES, DecisionCreate, NBAResponse

SYSTEMS = ["crm", "cards", "lending", "core", "collections"]
SYSTEM_LABELS = {"crm": "CRM", "cards": "Cards", "lending": "Lending", "core": "Core banking", "collections": "Collections"}


def _money(v) -> str:
    try:
        return f"${float(v):,.2f}"
    except (TypeError, ValueError):
        return "-"


def render_c360(v: dict) -> None:
    conf = v.get("min_match_confidence")
    name = v.get("full_name") or "(name hidden for this role)"
    served = v.get("served_from")
    head = (f"<div class='c360-card'><div style='display:flex;justify-content:space-between;align-items:baseline'>"
            f"<div><span style='font-size:1.25rem;font-weight:600'>{name}</span> "
            f"<span class='c360-muted'>&nbsp;{v['golden_customer_id']}</span></div>"
            f"<div>{chip(f'match confidence {conf:.3f}' if conf is not None else 'match confidence -', confidence_kind(conf))}"
            f"{chip(v.get('match_status') or '', 'info') if v.get('match_status') else ''}</div></div>")
    linked = {sk["system"] for sk in v.get("source_keys", [])}
    head += "<div style='margin-top:8px'>" + "".join(
        chip(("&#10003; " if s in linked else "&#8211; ") + SYSTEM_LABELS[s], "good" if s in linked else "")
        for s in SYSTEMS) + "</div>"
    restr = v.get("contact_restrictions") or []
    head += "<div style='margin-top:6px'>" + (chips(restr, "bad") if restr else chip("no contact restrictions", "good"))
    if v.get("hardship_flag"):
        head += chip(f"financial hardship ({v.get('hardship_source') or 'recorded'})", "warn")
    if v.get("national_id_conflict"):
        head += chip("national ID conflict", "bad")
    if v.get("open_steward_items"):
        head += chip(f"{v['open_steward_items']} link(s) awaiting steward", "warn")
    head += "</div>"
    if served == "identity_fallback":
        head += ("<div class='c360-muted' style='margin-top:6px'>Assembled from identity resolution + silver "
                 "(gold C360 not built yet).</div>")
    html(head + "</div>")

    m = st.columns(4)
    m[0].metric("Worst DPD", v.get("worst_dpd") if v.get("worst_dpd") is not None else "-",
                help="Max days past due; bucket recomputed from DPD")
    m[1].metric("Bucket", v.get("worst_dpd_bucket") or "-")
    m[2].metric("Overdue", _money(v.get("total_overdue_cad")))
    m[3].metric("Exposure", _money(v.get("total_exposure_cad")))

    left, right = st.columns(2)
    with left:
        kv = {
            "Open case": v.get("open_case_id"),
            "Phone": v.get("primary_phone_e164"),
            "Email": v.get("email"),
            "Date of birth": v.get("date_of_birth"),
            "Province": v.get("province_code"),
            "Language": v.get("preferred_language"),
            "Calling hours": (f"{v.get('permitted_call_start_local')}-{v.get('permitted_call_end_local')} "
                              f"{v.get('time_zone') or ''}") if v.get("permitted_call_start_local") else None,
            "Open promise": (f"{_money(v.get('open_ptp_amount'))} due {v.get('open_ptp_due_date')}"
                             if v.get("open_ptp_amount") else None),
        }
        html("<div class='kv'>" + "".join(f"<div>{k}</div><div>{val if val not in (None, '') else '-'}</div>"
                                          for k, val in kv.items()) + "</div>")
    with right:
        consents = [k for k in ("consent_call", "consent_call_mobile", "consent_autodialer", "consent_sms",
                                "consent_email", "consent_push", "voicemail_permitted") if k in v]
        if consents:
            html("<div class='c360-muted'>Consents (most restrictive across linked records)</div>" + "".join(
                chip(k.replace("consent_", "").replace("_", " "), "good" if v[k] else "bad") for k in consents))

    with st.expander(f"Source keys ({len(v.get('source_keys', []))}) and match confidence"):
        sk = pd.DataFrame(v.get("source_keys", []))
        if len(sk):
            st.dataframe(sk[[c for c in ("system", "source_key", "match_confidence", "match_rule", "is_anchor",
                                         "linked_at") if c in sk]], hide_index=True, width="stretch")
    with st.expander("Field lineage"):
        lin = v.get("field_lineage") or {}
        if lin:
            st.dataframe(pd.DataFrame([{"field": k, **(val if isinstance(val, dict) else {"source": val})}
                                       for k, val in lin.items()]), hide_index=True, width="stretch")
        else:
            st.caption("No lineage recorded.")
    with st.expander("Governance: hidden for this role"):
        st.markdown(f"**Masked:** {', '.join(v.get('masked_fields') or []) or 'none'}")
        st.markdown(f"**Not shown:** {', '.join(v.get('dropped_fields') or []) or 'none'}")
        st.caption("Protected attributes and proxies (gender, marital status, citizenship, household, newcomer, "
                   "accessibility, vulnerability, accent, age, FSA geography) are never shown to operational roles "
                   "and never used in decisions.")


def _md(text: str) -> str:
    """Escape dollar signs so Streamlit markdown does not read amounts as LaTeX."""
    return str(text).replace("$", "\\$")


def render_nba(nba: NBAResponse) -> None:
    if nba.is_placeholder:
        placeholder("Layer 4, Shardul", "fixture recommendation. The real one comes from "
                    "<code>decisioning.nba.recommend(case_id)</code>; the review flow below is real and logged.")
    act = ACTION_CATALOGUE.get(nba.action, {})
    timing = ""
    if nba.timing.start_local:
        timing = f"{nba.timing.start_local}-{nba.timing.end_local} {nba.timing.time_zone or ''}"
    approval = chip(f"needs {nba.requires_approval.replace('_', ' ')} approval", "warn") \
        if nba.requires_approval != "none" else ""
    html(f"<div class='c360-card'><div class='c360-muted'>Next best action</div>"
         f"<div style='font-size:1.3rem;font-weight:600;margin:2px 0'>{nba.action.replace('_', ' ').capitalize()}</div>"
         f"{chip(nba.channel)}{chip(timing) if timing else ''}"
         f"{chip('confidence ' + nba.confidence_flag, 'good' if nba.confidence_flag == 'high' else 'warn')}"
         f"{chip('pressure ' + str(act.get('pressure', '?')))}{approval}"
         f"<p style='margin:10px 0 4px 0'>{nba.explanation}</p></div>")
    if nba.model_version and nba.model_version.startswith("killswitch"):
        st.error("Kill-switch on: this is the incumbent engine's action (policy rules still applied). Model "
                 "ranking is paused by model risk (Audit page).", icon=":material/power_settings_new:")
    if nba.reasons:
        st.markdown("**Why**")
        for r in nba.reasons:
            st.markdown(f"- {_md(r.text)}")
    if nba.hardship.flag:
        q = f' "{nba.hardship.evidence_quote}"' if nba.hardship.evidence_quote else ""
        st.warning(f"Financial hardship ({nba.hardship.source or 'recorded'}).{q} Supportive options only; "
                   f"{'routed to a hardship specialist.' if nba.hardship.specialist_routing else ''}",
                   icon=":material/support:")
    c1, c2 = st.columns(2)
    with c1, st.expander(f"Rules checked ({len(nba.rule_trace)})"):
        for r in nba.rule_trace:
            st.markdown(f"- `{r.rule_id}` {_md(r.description)}: **{r.outcome}**")
        for b in nba.blocked_actions:
            st.markdown(f"- Blocked `{b.action}` by `{b.rule_id}`: {_md(b.reason)}")
    with c2, st.expander(f"Why not ...? ({len(nba.alternatives)})"):
        for a in nba.alternatives:
            st.markdown(f"- **{a.action.replace('_', ' ')}**: {_md(a.why_not)}")
    meta = [f"{k} {v:.2f}" for k, v in nba.scores.items()]
    if nba.expected_value_cad is not None:
        meta.append(f"expected value ${nba.expected_value_cad:,.0f} net of cost")
    if nba.incumbent_action:
        meta.append(f"incumbent: {nba.incumbent_action}")
    meta.append(f"model: {nba.model_version or 'rule baseline'}")
    if nba.latency_ms is not None:
        meta.append(f"{nba.latency_ms} ms")
    st.caption(_md(" · ".join(meta)))


def review_form(nba: NBAResponse, user_id: str, role: str, stage: str = "agent", key: str = "review") -> None:
    with st.form(key=f"{key}-{nba.recommendation_id}", border=True):
        st.markdown("**Your decision**")
        decision = st.radio("Decision", ["accept", "modify", "reject"], horizontal=True, label_visibility="collapsed",
                            format_func=str.capitalize)
        actions = list(ACTION_CATALOGUE)
        final = st.selectbox("If modifying: action instead", actions,
                             index=actions.index(nba.action) if nba.action in actions else 0)
        rc = st.selectbox("Reason code", ["(none)"] + REASON_CODES)
        reason = st.text_area("Reason (required to modify or reject)", height=70)
        ok = st.form_submit_button("Log decision", type="primary")
    if ok:
        try:
            entry = decision_log.append(DecisionCreate(
                stage=stage, role=role, user_id=user_id or "unknown", case_id=nba.case_id,
                golden_customer_id=nba.golden_customer_id, recommendation_id=nba.recommendation_id,
                decision=decision, reason_code=None if rc == "(none)" else rc, reason=reason or None,
                recommended_action=nba.action, recommended_channel=nba.channel,
                final_action=final if decision == "modify" else (nba.action if decision == "accept" else None),
                final_channel=ACTION_CATALOGUE.get(final, {}).get("channel") if decision == "modify" else None,
                model_version=nba.model_version, rule_version=nba.rule_version,
                feature_snapshot_id=nba.feature_snapshot_id, nba_snapshot=json.loads(nba.model_dump_json()),
                is_placeholder_recommendation=nba.is_placeholder, source="app"))
            st.success(f"Logged {entry.decision} as {entry.decision_id}.", icon=":material/task_alt:")
        except ValueError as e:
            st.error(str(e).split("\n")[-1] if "\n" in str(e) else str(e))
    hist = decision_log.read(case_id=nba.case_id, limit=10)
    if hist:
        st.caption("Decisions on this case")
        st.dataframe(pd.DataFrame(hist)[["logged_at_utc", "user_id", "stage", "decision", "recommended_action",
                                         "final_action", "reason"]], hide_index=True, width="stretch")
