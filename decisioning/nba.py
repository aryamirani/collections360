"""Next best action: guardrail -> hardship safeguard -> score allowed actions -> pick -> explain.

    from decisioning.nba import recommend
    nba = recommend("CS-2026-629664")          # api.schemas.NBAResponse, as of 2026-09-28

`api/nba_provider.get_nba()` imports `recommend` automatically, so `/nba/{case_id}` and the agent desktop card use
it with no other change.

Part 1 (this file) is a RULE-ONLY BASELINE (`model_version=None`): `score_actions` ranks the allowed actions by a
deterministic "least pressure that is sufficient" heuristic over stage, DPD, promises and contact history.
Part 2 swaps the scorer for model-based value scoring through the seam

    register_scorer(fn)    # fn(ctx, allowed: list[AllowedAction]) -> list[ScoredAction], best first

Everything around the scorer stays: routing (stay / representative / dispute ...) always wins, the safeguard
has already removed non-supportive actions, and the hardship pick is capped at the pressure of the pick the same
case would get with every hardship signal off (`decide(..)` computes that counterfactual), so a hardship signal
can never raise the recommended pressure, whatever the scorer does.
"""

from __future__ import annotations

import hashlib
import json
import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from api.schemas import AS_OF_DATE, AlternativeAction, NBAResponse, ReasonCode
from decisioning.actions import ACTIONS, ROUTE_ACTIONS, action_cost, max_approval
from decisioning.guardrail import (
    AllowedAction,
    GuardrailResult,
    Window,
    default_now_local,
    evaluate,
    load_case_context,
)
from decisioning.safeguard import SafeguardResult
from decisioning.safeguard import apply as apply_safeguard
from decisioning.timing import LOOKBACK_DAYS, best_slot, day_type, rpc_by_hour, worst_slot

BASELINE_METHOD = "rule_heuristic"
HARDSHIP_KEYS_OFF = {"case_hardship_flag": False, "customer_hardship_flag": False, "hardship_program_active": False,
                     "payroll_delay_days": 0, "nsf_count_mtd": 0, "text_insight": None}
PREFERRED_CHANNEL = {"sms": "sms", "email": "email", "app": "push", "phone": "call"}
AUTO_PICK_EXCLUDED = {"offer_settlement", "legal_referral", "final_demand_letter"}  # alternatives, never auto-picked
EXPECTED = ["call_evening", "call_daytime", "sms_payment_link", "email_payment_link", "push_reminder",
            "offer_payment_plan", "refer_hardship_specialist", "offer_hardship_plan", "escalate_senior_agent",
            "send_letter", "offer_settlement", "legal_referral", "no_contact_wait"]


# ------------------------------------------------------------------------------------------- scoring seam


@dataclass
class ScoredAction:
    action: str
    channel: str
    window: Window
    pressure: int
    score: float  # higher is better
    cost_cad: float = 0.0
    expected_value_cad: float | None = None  # part 2: expected recovery - cost - friction
    p_success: float | None = None  # part 2: P(cure | action)
    method: str = BASELINE_METHOD
    rationale: str = ""
    reasons: list[ReasonCode] = field(default_factory=list)


@dataclass
class Target:
    pressure: int
    code: str
    text: str
    feature: str | None = None
    value: Any = None


def _as_of(ctx: dict) -> date:
    v = ctx.get("as_of_date") or AS_OF_DATE
    return v.date() if isinstance(v, datetime) else v


def _ptp_due(ctx: dict) -> date | None:
    v = ctx.get("current_ptp_due_date")
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, str):
        try:
            return date.fromisoformat(v[:10])
        except ValueError:
            return None
    return v


def stage_target(ctx: dict) -> Target:
    """The least pressure that is likely to be sufficient for this case (baseline heuristic)."""
    as_of = _as_of(ctx)
    due = _ptp_due(ctx)
    dpd = ctx.get("current_dpd")
    dpd = int(dpd) if dpd is not None else None
    if due and due >= as_of and (ctx.get("promises_open") or ctx.get("current_ptp_amount")):
        days = (due - as_of).days
        amt = ctx.get("current_ptp_amount")
        amt_txt = f"${float(amt):,.0f} " if amt else ""
        if days <= 2:
            return Target(1, "R_PTP_DUE_SOON", f"A {amt_txt}promise to pay is due on {due:%d %b}: a reminder is due "
                          "before that date (PRC-COLL-010 §3.2)", "current_ptp_due_date", str(due))
        return Target(0, "R_PTP_OPEN", f"The customer promised to pay {amt_txt}by {due:%d %b} and that promise is "
                      "still open, so no contact is needed yet", "current_ptp_due_date", str(due))
    if dpd is None:
        stage = str(ctx.get("queue") or "")
        dpd = {"early_stage": 15, "mid_stage": 45, "late_stage": 120}.get(stage, 45)
    if dpd <= 30:
        if (ctx.get("digital_nudges_14d") or 0) >= 2 and not ctx.get("digital_engaged_14d"):
            return Target(2, "R_DIGITAL_IGNORED", f"{dpd} days past due and {ctx.get('digital_nudges_14d')} digital "
                          "reminders in 14 days had no response", "digital_nudges_14d", ctx.get("digital_nudges_14d"))
        return Target(1, "R_EARLY_DIGITAL", f"Only {dpd} days past due (early stage): a self-serve payment link is "
                      "usually enough", "current_dpd", dpd)
    if dpd <= 90:
        broken = int(ctx.get("broken_ptp_90d") or ctx.get("promises_broken") or 0)
        if broken:
            return Target(3, "R_BROKEN_PTP", f"{dpd} days past due and {broken} broken promise(s): an agent call is "
                          "needed to agree a realistic plan", "broken_ptp_90d", broken)
        return Target(3, "R_MID_CALL", f"{dpd} days past due (mid stage): an agent call is the least pressure that "
                      "usually works", "current_dpd", dpd)
    return Target(4, "R_LATE_SENIOR", f"{dpd} days past due (late stage): a senior agent should call before any "
                  "legal step", "current_dpd", dpd)


def _channel_pref(ctx: dict, a: AllowedAction) -> int:
    """0 = matches the customer's stated preference (channel, or evening/daytime window), 1 = neutral."""
    pref = PREFERRED_CHANNEL.get(str(ctx.get("preferred_channel") or "").lower())
    if pref and a.channel == pref and a.action not in ("call_daytime", "call_evening"):
        return 0
    start = ctx.get("preferred_contact_window_start")
    if start and a.action in ("call_daytime", "call_evening"):
        return 0 if (a.action == "call_evening") == (str(start) >= "17:00") else 1
    if pref and a.channel == pref:
        return 0
    return 1


def _timed(a: AllowedAction, rates: dict) -> tuple[Window, float, ReasonCode | None]:
    """Narrow a call window to the best learned 2-hour slot; returns (window, bonus, reason)."""
    w = a.window
    if a.channel != "call" or not rates or not (w and w.day and w.start_local and w.end_local):
        return w, 0.0, None
    slot = best_slot(rates, w.day, w.start_local, w.end_local)
    table = rates.get(day_type(w.day)) or {}
    if not slot or not table:
        return w, 0.0, None
    avg = sum(r * n for r, n in table.values()) / sum(n for _, n in table.values())
    worst = worst_slot(rates, w.day)
    when = "weekends" if day_type(w.day) == "weekend" else "weekdays"
    text = f"Calls at {slot[0]}-{slot[1]} reach the customer {slot[2]:.0%} of the time on {when}"
    if worst and worst[0] != slot[0]:
        text += f", against {worst[2]:.0%} at {worst[0]}-{worst[1]}"
    text += f" (right-party contact by local hour, last {LOOKBACK_DAYS} days of calls)"
    reason = ReasonCode(code="R_BEST_HOUR", text=text, feature="rpc_rate_by_local_hour", value=round(slot[2], 3))
    return Window(w.day, slot[0], slot[1], w.time_zone), 4.0 * (slot[2] - avg), reason


def heuristic_scores(ctx: dict, allowed: list[AllowedAction]) -> list[ScoredAction]:
    """Baseline scorer: least pressure that is sufficient, then preferred channel, then cheapest channel."""
    hardship = bool(ctx.get("_hardship_active"))
    tgt = ctx.get("_target") or stage_target(ctx)
    as_of = _as_of(ctx).isoformat()
    out = []
    for a in allowed:
        s = ACTIONS[a.action]
        if a.action in ROUTE_ACTIONS or a.action in AUTO_PICK_EXCLUDED:
            continue
        if s.agent_skill == "hardship" and not hardship:
            continue  # hardship-skilled calls are for hardship cases
        cost = action_cost(a.action, as_of)
        gap = a.pressure - tgt.pressure
        if 0 <= gap <= 1:
            base, why = 100 - 10 * gap, "least pressure that is sufficient"
        elif gap > 1:
            base, why = 40 - 10 * gap, "more pressure than the case needs"
        else:
            base, why = 60 + 10 * gap, "less pressure than the case needs (the stronger options are not allowed)"
        bonus = 0.0
        if hardship and a.action == "offer_hardship_plan" and ctx.get("_eligible_programs") \
                and not ctx.get("hardship_program_offered"):
            bonus += 3
        if hardship and a.action == "refer_hardship_specialist":
            bonus += 2
        bonus += 2 * (1 - _channel_pref(ctx, a))
        window, tbonus, treason = _timed(a, ctx.get("_rpc_rates") or {})
        score = base + bonus + tbonus - min(cost, 5.0) / 5.0
        out.append(ScoredAction(a.action, a.channel, window, a.pressure, round(score, 3), cost, None, None,
                                BASELINE_METHOD, why, [treason] if treason else []))
    out.sort(key=lambda x: (-x.score, x.pressure, x.cost_cad, x.action))
    return out


_SCORER: Callable[[dict, list[AllowedAction]], list[ScoredAction]] = heuristic_scores


def register_scorer(fn: Callable[[dict, list[AllowedAction]], list[ScoredAction]] | None) -> None:
    """Part 2 hook: replace the baseline scorer (None restores the heuristic)."""
    global _SCORER
    _SCORER = fn or heuristic_scores


def score_actions(ctx: dict, allowed: list[AllowedAction]) -> list[ScoredAction]:
    """Rank the allowed (post-guardrail, post-safeguard) actions, best first. Pluggable via register_scorer.

    With the default scorer, a context that carries the case's Layer 3 feature row (`_features`, set by
    `recommend`) is ranked by the trained models (`decisioning.scorer`); without features or models (synthetic
    tests, CI, fresh clone) the rule baseline ranks it. The kill-switch forces the incumbent's action first."""
    if ctx.get("_killswitch"):
        return incumbent_scores(ctx, allowed)
    if _SCORER is heuristic_scores and ctx.get("_features"):
        from decisioning.scorer import model_scores

        scored = model_scores(ctx, allowed)
        if scored is not None:
            return scored
    return _SCORER(ctx, allowed)


# incumbent rules-engine recommendations (collections_cases.nba_recommendation_last) -> our action keys
INCUMBENT_ACTION = {"call_evening": "call_evening", "call_daytime": "call_daytime", "call": "call_daytime",
                    "sms_payment_link": "sms_payment_link", "sms_reminder": "sms_reminder",
                    "email_payment_link": "email_payment_link", "email_reminder": "email_payment_link",
                    "push_reminder": "push_reminder", "push": "push_reminder", "letter": "send_letter",
                    "send_letter": "send_letter", "final_demand_letter": "final_demand_letter",
                    "offer_payment_plan": "offer_payment_plan", "payment_plan": "offer_payment_plan",
                    "offer_settlement": "offer_settlement", "settlement": "offer_settlement",
                    "escalate_senior_agent": "escalate_senior_agent", "senior_agent_escalation":
                    "escalate_senior_agent", "legal_referral": "legal_referral", "legal_handoff": "legal_referral",
                    "refer_hardship_specialist": "refer_hardship_specialist", "hardship_review":
                    "offer_hardship_plan", "no_contact_wait": "no_contact_wait", "wait": "no_contact_wait",
                    "outbound_call": "call_daytime", "agent_call": "call_daytime"}


def incumbent_action_key(value: Any) -> str | None:
    """The incumbent engine's recommendation as one of our action keys (identity for keys we already use)."""
    v = str(value or "")
    return INCUMBENT_ACTION.get(v) or (v if v in ACTIONS else None)


def incumbent_scores(ctx: dict, allowed: list[AllowedAction]) -> list[ScoredAction]:
    """Kill-switch scorer: the incumbent engine's action when policy still allows it, else the rule baseline.
    The guardrail, the safeguard and the monotone cap still apply around it."""
    base = heuristic_scores(ctx, allowed)
    inc = incumbent_action_key(ctx.get("incumbent_action") or ctx.get("nba_recommendation_last"))
    spec = ACTIONS.get(inc) if inc else None
    if spec is None or inc in ROUTE_ACTIONS or inc in AUTO_PICK_EXCLUDED \
            or (spec.agent_skill == "hardship" and not ctx.get("_hardship_active")):
        return base  # never auto-picked by the baseline either (e.g. a hardship plan without hardship)
    allowed_keys = {a.action: a for a in allowed}
    if inc in allowed_keys and inc not in [s.action for s in base]:
        a = allowed_keys[inc]
        base.append(ScoredAction(a.action, a.channel, a.window, a.pressure, 0.0, action_cost(a.action),
                                 method="incumbent", rationale="incumbent rules engine (kill-switch)"))
    for s in base:
        if s.action == inc:
            s.score, s.method, s.rationale = 1000.0, "incumbent", "incumbent rules engine (kill-switch on)"
    base.sort(key=lambda x: (-x.score, x.pressure, x.cost_cad, x.action))
    return base


# ------------------------------------------------------------------------------------------- decision


@dataclass
class Decision:
    ctx: dict
    guardrail: GuardrailResult
    safeguard: SafeguardResult
    target: Target
    chosen: ScoredAction
    scored: list[ScoredAction]
    routed_by: str | None
    counterfactual_pressure: int | None
    requires_approval: str
    approval_reasons: list[str]


def _wait(g: GuardrailResult, rationale: str) -> ScoredAction:
    a = g.get("no_contact_wait")
    w = a.window if a else Window(day=g.now_local.date(), time_zone=g.time_zone)
    return ScoredAction("no_contact_wait", "none", w, 0, 0.0, 0.0, rationale=rationale)


def decide(ctx: dict, now_local: datetime | None = None, text_insight: dict | None = None,
           programs: Any = None, rpc_rates: dict | None = None, _counterfactual: bool = False) -> Decision:
    """Decision for a context: guardrail -> safeguard -> score -> pick. No data access when `programs` and
    `rpc_rates` are given (recommend() passes the real ones; tests pass synthetic ones)."""
    now_local = now_local or default_now_local(ctx)
    g = evaluate(ctx, None, now_local)
    sg = apply_safeguard(ctx, g, text_insight=text_insight, programs=programs)
    tgt = stage_target(ctx)
    routed_by = None

    if not ctx.get("is_open", True):
        chosen = _wait(g, f"the case is closed ({ctx.get('case_status') or 'closed'})")
        scored = [chosen]
    elif g.routes:
        route, routed_by = g.routes[0]
        a = g.get(route)
        chosen = ScoredAction(route, "none", a.window if a else Window(day=g.now_local.date()), 0, 100.0,
                              rationale=f"routed by {routed_by}")
        scored = [chosen]
    else:
        sctx = {**ctx, "_hardship_active": sg.active, "_target": tgt, "_rpc_rates": rpc_rates or {},
                "_eligible_programs": [p.program_id for p in sg.eligible_programs]}
        if sg.active:  # supportive target: offer help, unless a live promise means no contact is needed
            sctx["_target"] = Target(0 if tgt.pressure == 0 else 1, "R_HARDSHIP", "Financial hardship: "
                                     + (sg.summary() or "recorded"), "hardship_flag", True)
        scored = sorted(score_actions(sctx, sg.allowed), key=lambda x: -x.score)  # stable: ties keep scorer order
        chosen = scored[0] if scored else _wait(g, "no contact action is allowed")

    cf = None
    if sg.active and not _counterfactual and not routed_by:
        off = {**ctx, **HARDSHIP_KEYS_OFF}
        cf = decide(off, now_local, text_insight={}, programs=programs, rpc_rates=rpc_rates,
                    _counterfactual=True).chosen.pressure
        if chosen.pressure > cf:  # monotone guard: hardship never raises the recommended pressure
            capped = [s for s in scored if s.pressure <= cf]
            chosen = capped[0] if capped else _wait(g, "hardship: no supportive contact at or below the "
                                                       "pressure the case would otherwise get")

    spec = ACTIONS[chosen.action]
    levels, why = [], []
    if chosen.action == "offer_hardship_plan":  # the programme's approver, never below the action's own level
        levels += [sg.approval, spec.approval if not sg.active else "none"]
        why.append(sg.approval_reason or "hardship plan")
    elif spec.approval != "none":
        levels.append(spec.approval)
        why.append(f"{spec.approval.replace('_', ' ')}s approve {spec.label.lower()} decisions")
    gl, greasons = g.approval_for(chosen.action)
    if gl != "none":
        levels.append(gl)
        why += greasons
    if sg.active:
        levels.append(sg.approval)
        if sg.approval_reason and sg.approval_reason not in why:
            why.append(sg.approval_reason)
    return Decision(ctx, g, sg, tgt, chosen, scored, routed_by, cf, max_approval(*levels), why)


# ------------------------------------------------------------------------------------------- explanation


ROUTE_TEXT = {
    "route_to_representative": "All contact goes through the customer's representative",
    "stop_contact": "Stop collection contact",
    "dispute_investigation": "Pause payment requests and investigate",
}


def _when(w: Window, channel: str = "call") -> str:
    if not w or not w.day or channel == "none":
        return ""
    s = f" on {w.day:%a %d %b}"
    if w.start_local:
        s += f", {w.start_local}-{w.end_local} customer time"
    return s


def _fired_rules_text(d: Decision, limit: int = 3) -> str:
    seen, parts = set(), []
    for b in d.guardrail.blocked + d.safeguard.blocked:
        key = b.rule_id
        if key in seen or key.startswith("HS-"):  # hardship rules are explained in their own sentence
            continue
        seen.add(key)
        parts.append(f"{b.reason.rstrip('.')} ({b.rule_id}, {b.citation.split(' (')[0]})")
        if len(parts) >= limit:
            break
    return "; ".join(parts)


def explain(d: Decision) -> str:
    c, spec, sg, g = d.chosen, ACTIONS[d.chosen.action], d.safeguard, d.guardrail
    lines = []
    if d.routed_by:
        rule = next(t for t in g.trace if t.rule_id == d.routed_by)
        block = next((b for b in g.blocked if b.rule_id == d.routed_by), None)
        reason = block.reason if block else rule.description
        lines.append(f"{ROUTE_TEXT.get(c.action, spec.label)}: {reason.rstrip('.')} ({d.routed_by}, "
                     f"{rule.citation.split(' (')[0]}).")
    elif not d.ctx.get("is_open", True):
        lines.append(f"No action: the case is closed ({d.ctx.get('case_status') or 'closed'}).")
    else:
        best = next((r for r in c.reasons if r.code == "R_BEST_HOUR"), None)
        lines.append(f"{spec.label}{_when(c.window, c.channel)}"
                     + (f", the hours when calls are answered most ({best.value:.0%} right-party contact)"
                        if best else "") + ".")
        if sg.active:
            progs = ", ".join(p.program_id for p in sg.eligible_programs[:3])
            if c.action == "no_contact_wait" and d.target.pressure == 0:
                lines.append(d.target.text + ".")
            lines.append(f"Financial hardship ({sg.summary() or 'recorded'}), so only supportive options are offered "
                         "(POL-COLL-004 §4.2). " + ("At the next contact, a" if c.channel == "none" else "A")
                         + "cknowledge it and " + (f"offer an eligible option ({progs}) " if progs else
                                                   "review the hardship options ")
                         + "before any payment request; the case goes to the hardship specialist queue.")
            for lever in sg.levers:
                lines.append(lever[0].upper() + lever[1:] + ".")
        else:
            lines.append(d.target.text + ".")
        if c.action in ("call_daytime", "call_evening", "escalate_senior_agent", "refer_hardship_specialist",
                        "offer_hardship_plan", "offer_payment_plan"):
            mods = [m for m in (g.get(c.action).modifications if g.get(c.action) else [])
                    if not m.startswith("earliest") and m != "serve in French"]  # French: own sentence below
            if mods:
                lines.append("On the call: " + "; ".join(dict.fromkeys(mods)) + ".")
    fired = _fired_rules_text(d)
    if fired and not d.routed_by:
        lines.append(f"Policy limits applied: {fired}.")
    if g.service_language == "FR":
        lines.append("Serve in French (POL-COLL-001 §5.5).")
    if d.requires_approval != "none":
        first = d.approval_reasons[0] if d.approval_reasons else ""
        lines.append(f"Needs {d.requires_approval.replace('_', ' ')} approval" + (f" ({first})." if first else "."))
    return " ".join(lines)


def _model_reasons(d: Decision) -> list[ReasonCode]:
    """Model value comparison + top-3 TreeSHAP reasons for the chosen action (empty on the rule path)."""
    if d.routed_by or not d.ctx.get("_features") or d.ctx.get("_killswitch"):
        return []
    from decisioning import scorer

    if not scorer.models_available():
        return []
    out = []
    v = scorer.value_reason(d.chosen, d.scored)
    if v is not None:
        out.append(v)
    return out + scorer.shap_reasons_for(d.ctx, d.chosen.action, d.chosen.window, k=3)


def _reasons(d: Decision) -> list[ReasonCode]:
    model = _model_reasons(d)
    if model:  # policy reason first (route / hardship / stage), then the model's value and its top-3 drivers
        policy = _rule_reasons(d)
        keep = [r for r in policy if r.code in ("R_HARDSHIP", "R_PTP_OPEN", "R_PTP_DUE_SOON")
                or r.code.startswith("R_ROUTE")][:1] or policy[:1]
        return (keep + model)[:5]
    return _rule_reasons(d)


def _rule_reasons(d: Decision) -> list[ReasonCode]:
    out: list[ReasonCode] = []
    if d.routed_by:
        t = next(t for t in d.guardrail.trace if t.rule_id == d.routed_by)
        out.append(ReasonCode(code=f"R_ROUTE_{d.routed_by.replace('-', '_')}", text=t.description,
                              feature=t.columns_read[0].split(".")[-1] if t.columns_read else None, value=t.detail))
    if d.safeguard.active:
        out.append(ReasonCode(code="R_HARDSHIP", text=f"Financial hardship: {d.safeguard.summary() or 'recorded'}",
                              feature="hardship_flag", value=True))
    tg = d.target
    if d.safeguard.active and not d.routed_by and d.safeguard.eligible_programs:
        progs = d.safeguard.eligible_programs
        out.append(ReasonCode(code="R_HARDSHIP_OPTIONS", text="Eligible hardship options: " + ", ".join(
            f"{p.program_id} ({p.name})" for p in progs[:3]), feature="hardship_programs",
            value=[p.program_id for p in progs]))
    if not d.routed_by and (not d.safeguard.active or tg.pressure == 0):
        out.append(ReasonCode(code=tg.code, text=tg.text, feature=tg.feature, value=tg.value))
    out += [r for r in d.chosen.reasons if r.code not in {x.code for x in out}]
    rpc = d.ctx.get("rpc_30d")
    if rpc is not None and not d.routed_by and len(out) < 3:
        out.append(ReasonCode(code="R_RPC_30D", text=f"{rpc} right-party contact(s) in the last 30 days",
                              feature="rpc_30d", value=rpc))
    return out[:3]


def _alternatives(d: Decision, limit: int = 6) -> list[AlternativeAction]:
    chosen = d.chosen.action
    scored = {s.action: s for s in d.scored}
    blocks: dict[str, tuple[str, str]] = {}
    for b in d.guardrail.blocked + d.safeguard.blocked:
        blocks.setdefault(b.action, (b.rule_id, f"Blocked by {b.rule_id}: {b.reason} ({b.citation.split(' (')[0]})"))
    open_ptp = d.target.code == "R_PTP_OPEN"
    allowed_alts, blocked_alts, seen = [], [], set()
    for a in EXPECTED:
        if a == chosen or a not in ACTIONS:
            continue
        spec = ACTIONS[a]
        if a in blocks:
            rid, why = blocks[a]
            if (rid, spec.channel) in seen:
                continue
            if any(r == rid for r, _ in seen):  # same rule already explained in full above
                why = f"Blocked by {rid} as well ({spec.channel} is covered by the same rule)."
            seen.add((rid, spec.channel))
            blocked_alts.append(AlternativeAction(action=a, channel=spec.channel, why_not=why))
            continue
        if d.routed_by:
            why = f"The case is routed by {d.routed_by}: {ROUTE_TEXT.get(chosen, chosen).lower()} comes first."
        elif a in scored:
            s = scored[a]
            if s.pressure > d.chosen.pressure:
                if open_ptp:
                    head = d.target.text.split(", so")[0]
                    why = f"Not needed yet: {head[0].lower()}{head[1:]}."
                elif d.counterfactual_pressure is not None and s.pressure > d.counterfactual_pressure:
                    why = "Hardship can lower pressure, never raise it: this would be more contact than the case " \
                          "would get without hardship."
                else:
                    why = f"More pressure ({s.pressure}) than needed: {chosen.replace('_', ' ')} " \
                          f"(pressure {d.chosen.pressure}) is enough here."
            elif s.pressure < d.chosen.pressure:
                why = f"Less likely to work: {d.target.text.split(':')[0]}."
            else:
                why = f"Same pressure; {chosen.replace('_', ' ')} fits the customer's preferred channel or costs less."
        elif a in AUTO_PICK_EXCLUDED:
            why = "Not recommended automatically" + (f": needs {spec.approval.replace('_', ' ')} approval and is"
                                                     if spec.approval != "none" else ": it is") \
                + " kept for later in the case."
        elif spec.agent_skill == "hardship":
            why = "No financial hardship signal on this case."
        elif a == "no_contact_wait":
            why = "Waiting would let the arrears grow while a lighter contact is allowed."
        else:
            continue
        ev = scored[a].expected_value_cad if a in scored else None
        if ev is not None and a in scored and scored[a].p_success is not None and not d.routed_by \
                and d.chosen.method.startswith("model_ev"):
            why += f" Model: {scored[a].p_success:.0%} response, ~${ev:,.0f} net of cost."
        allowed_alts.append(AlternativeAction(action=a, channel=spec.channel, expected_value_cad=ev, why_not=why))
    keep_allowed = allowed_alts[: max(2, limit - len(blocked_alts))]
    return (keep_allowed + blocked_alts)[:limit]


def _snapshot_id(ctx: dict) -> str:
    """Layer 3 feature snapshot (registry hash + as_of) when the model path ran, plus a hash of the case context."""
    keep = {k: v for k, v in ctx.items() if not k.startswith("_")}
    blob = json.dumps(keep, sort_keys=True, default=str).encode()
    cid = f"ctx-{hashlib.sha256(blob).hexdigest()[:12]}"
    fs = (ctx.get("_features") or {}).get("feature_snapshot_id")
    return f"{fs}|{cid}" if fs else cid


def _model_info(d: Decision) -> tuple[str | None, dict[str, float], str]:
    """(model_version, scores, confidence_flag) for the response."""
    if d.ctx.get("_killswitch"):
        return "killswitch:incumbent", {}, "low"
    if not d.ctx.get("_features"):
        return None, {}, "high" if d.routed_by or not d.ctx.get("is_open", True) else "low"
    from decisioning import scorer

    version = scorer.model_version()
    if version is None:
        return None, {}, "low"
    scores = scorer.scores_for(d.ctx, d.chosen, d.scored)
    if d.routed_by or d.chosen.p_success is not None or d.chosen.action == "no_contact_wait":
        conf = "high"
    else:
        conf = "low"  # chosen action has no response history (e.g. a letter): the model could not value it
    return version, scores, conf


def to_response(d: Decision, latency_ms: int | None = None) -> NBAResponse:
    c = d.chosen
    model_version, scores, confidence = _model_info(d)
    return NBAResponse(
        case_id=str(d.ctx.get("case_id")),
        golden_customer_id=d.ctx.get("golden_customer_id"),
        as_of_date=_as_of(d.ctx),
        action=c.action,
        channel=c.channel,
        timing=c.window.to_contact_window(),
        explanation=explain(d),
        reasons=_reasons(d),
        rule_trace=d.guardrail.rule_trace_items() + [t.to_item() for t in d.safeguard.trace],
        blocked_actions=d.guardrail.blocked_action_items() + [b.to_blocked_action() for b in d.safeguard.blocked],
        alternatives=_alternatives(d),
        hardship=d.safeguard.hardship_info(),
        scores=scores,
        expected_value_cad=c.expected_value_cad,
        confidence_flag=confidence,
        requires_approval=d.requires_approval,
        approval_reason="; ".join(dict.fromkeys(d.approval_reasons)) or None,
        incumbent_action=d.ctx.get("incumbent_action") or d.ctx.get("nba_recommendation_last"),
        model_version=model_version,
        rule_version=f"contact {d.guardrail.rule_version}; hardship {d.safeguard.rule_version}",
        feature_snapshot_id=_snapshot_id(d.ctx),
        latency_ms=latency_ms,
        is_placeholder=False,
    )


def recommend(case_id: str, as_of: date = AS_OF_DATE) -> NBAResponse:
    """Recommendation for a case (the /nba/{case_id} plug point): model-ranked when the Layer 3 online store and
    the trained models exist, else the rule-only baseline; the incumbent's action when the kill-switch is on."""
    t0 = _time.perf_counter()
    ctx = load_case_context(case_id, as_of)
    if ctx is None:
        # Not in gold (gold not built, or a case only the silver/identity fallback knows): serve the glue's
        # clearly marked placeholder (is_placeholder=True) rather than a made-up decision.
        try:
            from api import nba_provider, services

            sctx = services.case_context(case_id)
        except Exception:  # noqa: BLE001  degraded mode only; never fail the card
            sctx = {}
        if sctx:
            return nba_provider.placeholder_nba(case_id, sctx)
        return NBAResponse(case_id=case_id, action="no_contact_wait", channel="none", confidence_flag="low",
                           explanation=f"No recommendation: case {case_id} is not in gold case_360 as of {as_of}.",
                           model_version=None, is_placeholder=False)
    ctx["_features"] = None if _FORCE_RULES else online_features(case_id, as_of)
    if killswitch_on():
        ctx["_killswitch"] = True
    d = decide(ctx, rpc_rates=rpc_by_hour(as_of))
    return to_response(d, latency_ms=int((_time.perf_counter() - t0) * 1000))


_FORCE_RULES = False  # replay of a decision the rule baseline made (model_version=None)


def online_features(case_id: str, as_of: date = AS_OF_DATE) -> dict | None:
    """The case's Layer 3 online-store row when it is for this as_of (None: not an open case / store not built)."""
    try:
        from features.online import get_online_features

        row = get_online_features(case_id)
    except Exception:  # noqa: BLE001  store not built: the rule baseline serves
        return None
    if not row or str(row.get("as_of_date"))[:10] != as_of.isoformat():
        return None
    return row


def killswitch_on() -> bool:
    from decisioning.killswitch import state

    return bool(state().get("enabled"))
