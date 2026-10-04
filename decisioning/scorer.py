"""Model-based value scoring for the NBA (Layer 4 part 2), plugged in behind `nba.score_actions`.

For each action the guardrail and the hardship safeguard still allow:

    p_response(a) = P(the customer responds | action a, case features)      models.response (S-learner)
    value(a)      = p_response(a) x overdue x P(the promise is kept)         expected recovery (CAD)
    net(a)        = value(a) - unit cost(a) - friction(a)                   ranks the actions
    friction(a)   = FRICTION_SHARE x overdue x max(0, pressure(a) - stage target)

The friction is the price of contact pressure above what the case needs (the stage target of the rule baseline,
`nba.stage_target`): a stronger action has to earn its extra pressure in expected recovery. Calls are timed by the
learned slot (`decisioning.timing`), and the action fed to the model follows that window (17:00 or later ->
`call_evening`).

What stays rule-led: routing always wins, the safeguard has already removed non-supportive actions, a live
promise means wait (PRC-COLL-010 §3.2), hardship cases keep the supportive heuristic order, and `nba.decide` caps
any hardship pick at the pressure of the same case without hardship. The model only ranks inside that space.

Features are the Layer 3 online-store row of the case (`ctx["_features"]`, as of 2026-09-28): the same registry
that built the training rows. With no features or no trained model, `model_scores` returns None and the rule
baseline is used (CI, fresh clone).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from api.schemas import ReasonCode
from decisioning.actions import ACTIONS, ROUTE_ACTIONS, action_cost

RESPONSE_MODEL = "contact_response"
CURE_MODEL = "cure_30d"
FRICTION_SHARE = 0.05  # of the overdue amount, per pressure step above the stage target
DEFAULT_KEEP_RATE = 0.6  # promise kept rate when the customer has no resolved promise yet
MODEL_METHOD = "model_ev"

# Actions without their own history: scored with the closest modelled contact (a call is a call; the action's own
# pressure, cost and approval still apply). Letters record no response, so they get no model value.
PROXY = {"refer_hardship_specialist": "call", "offer_hardship_plan": "call", "offer_payment_plan": "call",
         "escalate_senior_agent": "call", "offer_settlement": "call", "call_daytime": "call",
         "call_evening": "call"}


_PINNED: dict[str, str] = {}  # model name -> version, set by replay (decisioning.replay) to re-run a logged decision


def _models():
    from models.registry import load_model

    return (load_model(RESPONSE_MODEL, _PINNED.get(RESPONSE_MODEL)),
            load_model(CURE_MODEL, _PINNED.get(CURE_MODEL)))


def pin_versions(model_version: str | None) -> bool:
    """Pin the models named in a logged `model_version` ('<cure>+<response>'); False if one is not on disk."""
    from models.registry import model_path

    _PINNED.clear()
    if not model_version:
        return True
    parts = dict(zip((CURE_MODEL, RESPONSE_MODEL), model_version.split("+"), strict=False))
    if any(model_path(n, v) is None for n, v in parts.items()):
        return False
    _PINNED.update(parts)
    return True


def unpin() -> None:
    _PINNED.clear()


def models_available() -> bool:
    r, c = _models()
    return r is not None and c is not None


def model_version() -> str | None:
    r, c = _models()
    if r is None or c is None:
        return None
    return f"{c.version}+{r.version}"


def _num(v: Any, default: float | None = None) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if np.isnan(f) else f


def model_action(action: str, window) -> str | None:
    """The modelled action a candidate is scored as (None = not modelled)."""
    if PROXY.get(action) == "call":
        start = getattr(window, "start_local", None) or ""
        return "call_evening" if start >= "17:00" else "call_daytime"
    if action in ("sms_payment_link", "sms_reminder", "email_payment_link", "push_reminder"):
        return action
    return None


def overdue(ctx: dict) -> float:
    f = ctx.get("_features") or {}
    return max(_num(ctx.get("total_overdue"), None) or _num(f.get("case_overdue_asof"), 0.0) or 0.0, 0.0)


def keep_rate(ctx: dict) -> float:
    return _num((ctx.get("_features") or {}).get("ptp_kept_ratio"), DEFAULT_KEEP_RATE)


def weekend(ctx: dict, window) -> int:
    day = getattr(window, "day", None)
    return int(day.weekday() >= 5) if day else 0


def p_response(ctx: dict, rows: list[tuple[str, int]]) -> np.ndarray:
    """P(response) for (modelled action, weekend) pairs, from the case's online feature row."""
    resp, _ = _models()
    feats = ctx.get("_features") or {}
    return resp.predict([{**feats, "action": a, "weekend": w} for a, w in rows])


def cure_row(ctx: dict) -> dict:
    """The cure model's input: the online-store row plus the case age at as_of (`days_since_open`, used by the
    multi-decision-point model v2; a model that does not list it ignores it)."""
    from models.registry import DERIVED

    feats = ctx.get("_features") or {}
    if not feats:
        return {}
    row = {**feats, "case_open_date": ctx.get("case_open_date")}
    row["days_since_open"] = DERIVED["days_since_open"](row)
    return row


def p_cure(ctx: dict) -> float | None:
    _, cure = _models()
    feats = cure_row(ctx)
    if cure is None or not feats:
        return None
    return float(cure.predict(feats)[0])


def model_scores(ctx: dict, allowed: list) -> list | None:
    """Scored actions (best first) or None when the model path does not apply (no features / no model)."""
    if not ctx.get("_features") or not models_available():
        return None
    from decisioning.nba import ScoredAction, heuristic_scores

    base = heuristic_scores(ctx, allowed)  # candidate set, learned call windows, policy reasons
    if not base:
        return base
    tgt = ctx.get("_target")
    target = tgt.pressure if tgt is not None else 1
    od, keep = overdue(ctx), keep_rate(ctx)
    keys = [(model_action(s.action, s.window), weekend(ctx, s.window)) for s in base]
    modelled = [(i, k) for i, k in enumerate(keys) if k[0]]
    probs = dict(zip([i for i, _ in modelled], p_response(ctx, [k for _, k in modelled]), strict=True)) \
        if modelled else {}
    policy_led = bool(ctx.get("_hardship_active")) or target == 0
    out = []
    for i, s in enumerate(base):
        p = probs.get(i)
        cost = action_cost(s.action, str(ctx.get("as_of_date") or "")[:10] or None) if s.action in ACTIONS else 0.0
        friction = FRICTION_SHARE * od * max(0, s.pressure - target)
        value = (p or 0.0) * od * keep
        net = value - cost - friction
        if policy_led:  # hardship / live promise: keep the supportive heuristic order, report the model's view
            score, method = s.score, f"{s.method}+model_view"
        else:
            score, method = round(net, 4), MODEL_METHOD
        why = (f"{p:.0%} chance of a promise or payment (model), ~${value:,.0f} expected at ${cost:,.2f}"
               + (f", minus ${friction:,.0f} for {s.pressure - target} step(s) of extra pressure" if friction else "")
               if p is not None else "no response history for this action type")
        out.append(ScoredAction(s.action, s.channel, s.window, s.pressure, score, cost,
                                round(value - cost, 2) if p is not None else None,
                                round(float(p), 4) if p is not None else None, method, why, list(s.reasons)))
    if not policy_led:  # actions with no model value rank by the heuristic, below every modelled one
        floor = min((x.score for x in out if x.p_success is not None), default=0.0) - 1
        out = [x if x.p_success is not None else _replace_score(x, floor - (100 - x.score) / 1000) for x in out]
    out.sort(key=lambda x: (-x.score, x.pressure, x.cost_cad, x.action))
    return out


def _replace_score(s, score: float):
    s.score = round(score, 4)
    return s


# ------------------------------------------------------------------------------------------- explanation


def value_reason(chosen, scored: list) -> ReasonCode | None:
    """'SMS link: 11% response (~$33) at $0.01, against a call: 14% (~$42) at $2.40' style comparison."""
    if chosen.p_success is None:
        return None
    others = [s for s in scored if s.action != chosen.action and s.p_success is not None
              and ACTIONS[s.action].channel != ACTIONS[chosen.action].channel]
    text = (f"{ACTIONS[chosen.action].label}: {chosen.p_success:.0%} chance of a promise or payment "
            f"(~${(chosen.expected_value_cad or 0) + chosen.cost_cad:,.0f} expected) at ${chosen.cost_cad:,.2f}")
    if others:
        o = max(others, key=lambda s: s.p_success)
        text += (f", against {ACTIONS[o.action].label.lower()}: {o.p_success:.0%} at ${o.cost_cad:,.2f}")
    return ReasonCode(code="R_MODEL_VALUE", text=text, feature="p_response", value=chosen.p_success)


def shap_reasons_for(ctx: dict, action: str, window, k: int = 3) -> list[ReasonCode]:
    """Top-k TreeSHAP contributions of the response model for the chosen action, in plain English."""
    from decisioning.explain import shap_reasons

    resp, cure = _models()
    feats = ctx.get("_features") or {}
    if not feats or resp is None:
        return []
    ma = model_action(action, window)
    if ma is None:  # not a modelled contact (wait, letter): explain the case with the cure model instead
        if cure is None:
            return []
        feats = cure_row(ctx)
        c = cure.contributions(feats).iloc[0].to_dict()
    else:
        c = resp.contributions({**feats, "action": ma, "weekend": weekend(ctx, window)}).iloc[0].to_dict()
    c = {f: v for f, v in c.items() if f not in ("action", "weekend")}
    return shap_reasons(c, feats, k=k)


def scores_for(ctx: dict, chosen, scored: list) -> dict[str, float]:
    out: dict[str, float] = {}
    days = _num(ctx.get("days_in_collections"), None)
    _, cure = _models()
    mid_case = bool(cure is not None and cure.meta.get("decision_points") == "multi")  # v2: trained mid-case too
    # v1's label is a cure within 30 days of OPEN, so it is shown only on young cases; v2 predicts from any as_of
    pc = p_cure(ctx) if mid_case or (days is not None and days <= 30) else None
    if pc is not None:
        out["p_cure_30d"] = round(pc, 4)
    if chosen.p_success is not None:
        out["p_response"] = chosen.p_success
    calls = [s.p_success for s in scored if ACTIONS[s.action].channel == "call" and s.p_success is not None]
    if calls:
        out["p_response_best_call"] = round(max(calls), 4)
    digital = [s.p_success for s in scored if ACTIONS[s.action].channel in ("sms", "email", "push")
               and s.p_success is not None]
    if digital:
        out["p_response_best_digital"] = round(max(digital), 4)
    return out


def is_routing(action: str) -> bool:
    return action in ROUTE_ACTIONS
