"""Policy guardrail: deterministic, versioned contact rules (no AI). Runs first in every decision.

    from decisioning.guardrail import evaluate, load_case_context
    ctx = load_case_context("CS-2026-629664")
    res = evaluate(ctx)                       # all actions are candidates, now = as_of 09:00 customer-local
    res.allowed      -> [AllowedAction(action, channel, window, modifications)]
    res.blocked      -> [Block(action, rule_id, rule_version, citation, columns, reason)]
    res.trace        -> [TraceEntry(...)]  one per rule, in rule order (pass / blocked / modified / not_applicable)
    res.routes       -> [(route_action, rule_id)]  e.g. route_to_representative, dispute_investigation

The rules, their citations, the columns they read and their effects live in
`governance/policy_rules/contact_rules.yaml` (owner Compliance, `rule_version`). This module holds one
evaluator per rule `kind`; tests check every YAML rule has an evaluator, every rule fires in a synthetic
context, and no rule reads a protected/proxy column.

Missing values are read the most restrictive way: a missing consent is "no consent".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from api.schemas import AS_OF_DATE, BlockedAction, ContactWindow, RuleTraceItem
from decisioning.actions import ACTIONS, ROUTE_ACTIONS, all_actions
from decisioning.context import (  # noqa: F401  (re-exported)
    load_case_context,
    make_context,
    normalise_province,
)

REPO = Path(__file__).resolve().parents[1]
RULES_PATH = REPO / "governance" / "policy_rules" / "contact_rules.yaml"


# ----------------------------------------------------------------------------------------------- rule book


@dataclass(frozen=True)
class RuleBook:
    rule_set: str
    rule_version: str
    owner: str
    defaults: dict
    provincial: dict
    holidays: frozenset[date]
    rules: tuple[dict, ...]

    def rule(self, rule_id: str) -> dict:
        for r in self.rules:
            if r["id"] == rule_id:
                return r
        raise KeyError(rule_id)


@lru_cache(maxsize=8)
def load_rules(path: str | None = None) -> RuleBook:
    raw = yaml.safe_load(Path(path or RULES_PATH).read_text(encoding="utf-8"))
    return RuleBook(
        rule_set=raw["rule_set"],
        rule_version=str(raw["rule_version"]),
        owner=raw["owner"],
        defaults=raw.get("defaults", {}),
        provincial=raw.get("provincial_rule_sets", {}),
        holidays=frozenset(date.fromisoformat(str(d)) for d in raw.get("stat_holidays", [])),
        rules=tuple(raw["rules"]),
    )


def citation_text(rule: dict) -> str:
    c = rule.get("citation") or {}
    s = f"{c.get('doc_id', '?')} {c.get('section', '')}".strip()
    if c.get("version"):
        s += f" (v{c['version']})"
    extra = rule.get("also_cites")
    if extra:
        s += f"; {extra.get('doc_id')} {extra.get('section', '')}".rstrip()
    return s


# ----------------------------------------------------------------------------------------------- results


@dataclass
class Window:
    day: date | None = None
    start_local: str | None = None
    end_local: str | None = None
    time_zone: str | None = None

    def to_contact_window(self) -> ContactWindow:
        return ContactWindow(day=self.day, start_local=self.start_local, end_local=self.end_local,
                             time_zone=self.time_zone)

    def label(self) -> str:
        if self.day is None:
            return "no contact"
        s = self.day.strftime("%a %d %b")
        if self.start_local:
            s += f" {self.start_local}-{self.end_local}"
        return s


@dataclass
class AllowedAction:
    action: str
    channel: str
    pressure: int
    window: Window
    modifications: list[str] = field(default_factory=list)


@dataclass
class Block:
    action: str
    rule_id: str
    rule_version: str
    citation: str
    columns: list[str]
    reason: str

    def to_blocked_action(self) -> BlockedAction:
        return BlockedAction(action=self.action, rule_id=self.rule_id, reason=f"{self.reason} ({self.citation})")


@dataclass
class TraceEntry:
    rule_id: str
    rule_version: str
    description: str
    outcome: str  # pass / blocked / modified / not_applicable
    columns_read: list[str]
    detail: str
    citation: str
    effect: str

    def to_item(self) -> RuleTraceItem:
        return RuleTraceItem(rule_id=self.rule_id, rule_version=self.rule_version, description=self.description,
                             outcome=self.outcome, columns_read=self.columns_read,
                             detail=f"{self.citation}: {self.detail}" if self.detail else self.citation)


@dataclass
class GuardrailResult:
    rule_set: str
    rule_version: str
    now_local: datetime
    time_zone: str
    service_language: str
    allowed: list[AllowedAction]
    blocked: list[Block]
    trace: list[TraceEntry]
    routes: list[tuple[str, str]]
    approvals: list[dict]  # {level, rule_id, actions, reason}

    def allowed_actions(self) -> list[str]:
        return [a.action for a in self.allowed]

    def get(self, action: str) -> AllowedAction | None:
        return next((a for a in self.allowed if a.action == action), None)

    def is_allowed(self, action: str) -> bool:
        return self.get(action) is not None

    def blocks_for(self, action: str) -> list[Block]:
        return [b for b in self.blocked if b.action == action]

    def max_pressure(self) -> int:
        return max((a.pressure for a in self.allowed), default=0)

    def fired(self) -> list[TraceEntry]:
        return [t for t in self.trace if t.outcome in ("blocked", "modified")]

    def rule_trace_items(self) -> list[RuleTraceItem]:
        return [t.to_item() for t in self.trace]

    def blocked_action_items(self, first_only: bool = True) -> list[BlockedAction]:
        seen, out = set(), []
        for b in self.blocked:
            if first_only and b.action in seen:
                continue
            seen.add(b.action)
            out.append(b.to_blocked_action())
        return out

    def approval_for(self, action: str) -> tuple[str, list[str]]:
        """Highest approval level the guardrail requires for `action`, with the reasons."""
        from decisioning.actions import max_approval

        level, reasons = "none", []
        for ap in self.approvals:
            if action in ap["actions"]:
                level = max_approval(level, ap["level"])
                reasons.append(ap["reason"])
        return level, reasons


# ----------------------------------------------------------------------------------------------- helpers


def _truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "t", "1", "y", "yes")
    return bool(v) if v is not None else False


def _consent(v: Any) -> bool:
    """Consent is given only when explicitly true (missing = no consent, most restrictive)."""
    return v is not None and _truthy(v)


def _hhmm(v: Any, default: str) -> time:
    try:
        h, m = str(v).strip()[:5].split(":")
        return time(int(h), int(m))
    except (ValueError, AttributeError):
        h, m = default.split(":")
        return time(int(h), int(m))


def _fmt(t: time) -> str:
    return f"{t.hour:02d}:{t.minute:02d}"


def _parse_scope(scope: str) -> tuple[str, list[str]]:
    scope = str(scope).strip()
    if ":" in scope:
        kind, rest = scope.split(":", 1)
        items = [x.strip() for x in rest.strip().strip("[]").split(",") if x.strip()]
        return kind.strip(), items
    return scope, []


def scope_actions(scope: str, candidates: Iterable[str]) -> list[str]:
    kind, items = _parse_scope(scope)
    out = []
    for a in candidates:
        s = ACTIONS.get(a)
        if s is None:
            continue
        if kind == "any":
            hit = True
        elif kind == "all_collection":
            hit = s.kind != "internal"
        elif kind == "customer_contact":
            hit = s.customer_contact
        elif kind == "payment_ask":
            hit = s.asks_payment
        elif kind == "counts_toward_cap":
            hit = s.counts_toward_cap
        elif kind == "channels":
            hit = s.channel in items
        elif kind == "actions":
            hit = a in items
        else:
            raise ValueError(f"unknown scope {scope!r}")
        if hit:
            out.append(a)
    return out


def resolve_time_zone(ctx: dict, rb: RuleBook | None = None) -> str:
    """Customer's own zone; invalid or missing -> by (normalised) province -> America/Toronto."""
    tz = ctx.get("time_zone")
    if tz:
        try:
            ZoneInfo(str(tz))
        except (ValueError, KeyError, OSError):
            tz = None
        else:
            return str(tz)
    rb = rb or load_rules()
    return rb.defaults.get("time_zone_by_province", {}).get(province(ctx) or "", "America/Toronto")


def province(ctx: dict) -> str | None:
    return normalise_province(ctx.get("province_code"), ctx.get("contact_rule_set"))


def default_now_local(ctx: dict, rb: RuleBook | None = None) -> datetime:
    """Decision time: the as-of day at `decision_time_local` (09:00) in the customer's own time zone."""
    rb = rb or load_rules()
    as_of = ctx.get("as_of_date") or AS_OF_DATE
    if isinstance(as_of, datetime):
        as_of = as_of.date()
    t = _hhmm(rb.defaults.get("decision_time_local", "09:00"), "09:00")
    return datetime.combine(as_of, t)


def _local_naive(now_local: datetime, tz: str) -> datetime:
    if now_local.tzinfo is not None:
        return now_local.astimezone(ZoneInfo(tz)).replace(tzinfo=None)
    return now_local


# ----------------------------------------------------------------------------------------------- evaluators
# Each evaluator returns an Eval. Blocks/modifications are keyed by action.


@dataclass
class Eval:
    outcome: str = "pass"
    detail: str = ""
    blocks: dict[str, str] = field(default_factory=dict)
    mods: dict[str, str] = field(default_factory=dict)
    route: str | None = None
    approval: dict | None = None
    deferred: bool = False  # time rules: outcome filled after the window computation


Evaluator = Callable[[dict, dict, list[str], datetime, RuleBook, dict], Eval]
EVALUATORS: dict[str, Evaluator] = {}


def evaluator(kind: str):
    def deco(fn: Evaluator) -> Evaluator:
        EVALUATORS[kind] = fn
        return fn
    return deco


def _restriction_hits(rule: dict, ctx: dict) -> list[str]:
    when = rule.get("when") or {}
    hits = []
    restr = {str(r).lower() for r in (ctx.get("contact_restrictions") or [])}
    for r in when.get("restrictions_any", []):
        if r in restr:
            hits.append(f"contact_restrictions has '{r}'")
    for f in when.get("flags_any", []):
        if _truthy(ctx.get(f)):
            hits.append(f"{f}=true")
    if when.get("case_status_in") and ctx.get("case_status") in when["case_status_in"]:
        hits.append(f"case_status='{ctx.get('case_status')}'")
    for k, v in (when.get("field_equals") or {}).items():
        if ctx.get(k) is not None and str(ctx.get(k)).lower() == str(v).lower():
            hits.append(f"{k}='{v}'")
    return hits


@evaluator("restriction")
def _eval_restriction(rule, ctx, cands, now, rb, state) -> Eval:
    hits = _restriction_hits(rule, ctx)
    if not hits:
        when = rule.get("when") or {}
        looked = [*when.get("restrictions_any", []), *when.get("flags_any", []), *when.get("field_equals", {})]
        return Eval("pass", "none on file: " + ", ".join(looked))
    eff = rule["effect"]
    detail = "; ".join(hits)
    if eff["type"] == "require_approval":
        acts = scope_actions(eff.get("scope", "customer_contact"), cands)
        note = eff.get("note") or f"{eff['approval'].replace('_', ' ')} approval"
        return Eval("modified", f"{detail}: {eff['approval'].replace('_', ' ')} approval needed for customer contact",
                    mods={a: note for a in acts},
                    approval={"level": eff["approval"], "actions": acts, "reason": rule["reason"]},
                    route=eff.get("route_to"))
    acts = scope_actions(eff["scope"], cands)
    return Eval("blocked", detail, blocks={a: rule["reason"] for a in acts}, route=eff.get("route_to"))


@evaluator("consent")
def _eval_consent(rule, ctx, cands, now, rb, state) -> Eval:
    eff = rule["effect"]
    acts = scope_actions(eff["scope"], cands)
    why = []
    if not _consent(ctx.get(rule["consent"])):
        why.append(f"{rule['consent']}={ctx.get(rule['consent'])}")
    mob = rule.get("mobile_consent")
    if mob and str(ctx.get("primary_phone_type") or "").lower() == "mobile" and not _consent(ctx.get(mob)):
        why.append(f"{mob}={ctx.get(mob)} and primary_phone_type='mobile'")
    unreach = rule.get("unreachable_flag")
    if unreach and _truthy(ctx.get(unreach)):
        why.append(f"{unreach}=true")
    if not why:
        return Eval("pass", f"{rule['consent']}=true")
    if not acts:
        return Eval("not_applicable", "; ".join(why) + " (no candidate on this channel)")
    return Eval("blocked", "; ".join(why), blocks={a: rule["reason"] for a in acts})


@evaluator("autodialer")
def _eval_autodialer(rule, ctx, cands, now, rb, state) -> Eval:
    if _consent(ctx.get(rule["consent"])):
        return Eval("pass", f"{rule['consent']}=true")
    acts = scope_actions("channels:[call]", cands)
    mod = rule["effect"]["modification"]
    return Eval("modified" if acts else "not_applicable", f"{rule['consent']}={ctx.get(rule['consent'])}: {mod}",
                mods={a: mod for a in acts})


@evaluator("data_validity")
def _eval_data_validity(rule, ctx, cands, now, rb, state) -> Eval:
    """Data-validity rule: a contact point that failed validation in gold (email_invalid_flag) is unreachable."""
    if not ctx.get("email_invalid_flag"):
        return Eval("pass", "email_invalid_flag=false")
    blocks = {a: rule["reason"] for a in scope_actions(rule["effect"]["scope"], cands)}
    return Eval("blocked" if blocks else "not_applicable", "email_invalid_flag=true (DC-COLL-360 Q12)", blocks=blocks)


@evaluator("reachability")
def _eval_reach(rule, ctx, cands, now, rb, state) -> Eval:
    blocks, why = {}, []
    if ctx.get("has_phone") is False:
        why.append("no phone on file")
        for a in scope_actions("channels:[call, sms]", cands):
            blocks[a] = "No valid phone number on file"
    if ctx.get("has_email") is False:
        why.append("no email on file")
        for a in scope_actions("channels:[email]", cands):
            blocks[a] = "No email address on file"
    if not why:
        return Eval("pass", "phone and email on file")
    return Eval("blocked" if blocks else "not_applicable", "; ".join(why), blocks=blocks)


@evaluator("hours")
def _eval_hours(rule, ctx, cands, now, rb, state) -> Eval:
    return Eval(deferred=True)


@evaluator("sunday")
def _eval_sunday(rule, ctx, cands, now, rb, state) -> Eval:
    return Eval(deferred=True)


@evaluator("holiday")
def _eval_holiday(rule, ctx, cands, now, rb, state) -> Eval:
    return Eval(deferred=True)


def cap_status(ctx: dict, now: datetime, rule: dict) -> tuple[int, int, date | None]:
    """(attempts in the rolling window, cap, first day the cap frees up or None)."""
    policy_cap = int(rule.get("cap_default", 3))
    data_cap = ctx.get("contact_cap_7d")
    cap = min(policy_cap, int(data_cap)) if data_cap else policy_cap  # most restrictive
    days = int(rule.get("window_days", 7))
    attempts = ctx.get("recent_attempts_local")
    if attempts is None:  # no contact history loaded: fall back to the case's own 7-day count
        return int(ctx.get("contacts_last_7d") or 0), cap, None
    ts = sorted(a if isinstance(a, datetime) else datetime.fromisoformat(str(a)) for a in attempts)
    ts = [t for t in ts if now - timedelta(days=days) < t <= now]
    n = len(ts)
    free = None
    if n >= cap:
        free = (ts[n - cap] + timedelta(days=days)).date()
    return n, cap, free


@evaluator("contact_cap")
def _eval_cap(rule, ctx, cands, now, rb, state) -> Eval:
    n, cap, free = cap_status(ctx, now, rule)
    if n < cap:
        return Eval("pass", f"{n} of {cap} attempts used in the last {rule.get('window_days', 7)} days")
    acts = scope_actions("counts_toward_cap", cands)
    when = f"; next attempt allowed from {free:%a %d %b}" if free else ""
    reason = f"{rule['reason']}{when}"
    return Eval("blocked" if acts else "not_applicable", f"{n} of {cap} attempts used{when}",
                blocks={a: reason for a in acts})


@evaluator("permission")
def _eval_permission(rule, ctx, cands, now, rb, state) -> Eval:
    perm = rule["permission"]
    if _consent(ctx.get(perm)):
        return Eval("pass", f"{perm}=true")
    acts = scope_actions(rule["effect"].get("scope", "channels:[call]"), cands)
    if not acts:
        return Eval("not_applicable", f"{perm}={ctx.get(perm)} (no call candidate)")
    if perm == "contact_at_work_permitted" and str(ctx.get("primary_phone_type") or "").lower() == "work":
        return Eval("blocked", f"{perm}={ctx.get(perm)} and the only number is a work line",
                    blocks={a: rule["reason"] + " and the only number on file is a work line" for a in acts})
    mod = rule["effect"]["modification"]
    return Eval("modified", f"{perm}={ctx.get(perm)}: {mod}", mods={a: mod for a in acts})


def service_language(ctx: dict, rb: RuleBook) -> tuple[str, str]:
    pref = str(ctx.get("preferred_language") or "").upper()
    if pref == "FR":
        return "FR", "preferred_language='FR'"
    if str(ctx.get("language_of_service") or "").upper() == "FR":
        return "FR", "language_of_service='FR'"
    if not pref and province(ctx) in rb.provincial.get("french_by_default", []):
        return "FR", f"no preferred language and province {province(ctx)} defaults to French"
    return "EN", f"preferred_language='{pref or 'unknown'}': service in English"


@evaluator("language")
def _eval_language(rule, ctx, cands, now, rb, state) -> Eval:
    lang, why = service_language(ctx, rb)
    state["service_language"] = lang
    if lang != "FR":
        return Eval("pass", why)
    acts = scope_actions("customer_contact", cands)
    mod = rule["effect"]["modification"]
    return Eval("modified", f"{why}: {mod}", mods={a: "serve in French" for a in acts})


@evaluator("non_blocker")
def _eval_non_blocker(rule, ctx, cands, now, rb, state) -> Eval:
    flag = rule["flag"]
    v = ctx.get(flag)
    trigger_on = bool(rule.get("flag_blocks_when", True))
    if v is None and trigger_on:
        return Eval("not_applicable", f"{flag} unknown")
    hit = _truthy(v) if trigger_on else not _truthy(v)
    if hit:
        return Eval("pass", f"{flag}={v}: not a blocker. {rule['reason']}")
    return Eval("not_applicable", f"{flag}={v}")


# ----------------------------------------------------------------------------------------------- windows


@dataclass
class _TimeRules:
    start: time
    end: time
    sunday_allowed: bool
    sunday_window: tuple[time, time]
    sunday_reason: str
    evening_start: time
    holidays: frozenset[date]
    hour_channels: tuple[str, ...]
    sunday_channels: tuple[str, ...]
    holiday_channels: tuple[str, ...]
    horizon: int


def _time_rules(ctx: dict, rb: RuleBook) -> _TimeRules:
    d = rb.defaults
    hours, sunday, hol = rb.rule("GR-HOURS-01"), rb.rule("GR-SUNDAY-01"), rb.rule("GR-HOLIDAY-01")
    start = _hhmm(ctx.get("permitted_call_start_local"), d.get("permitted_call_start_local", "07:00"))
    end = _hhmm(ctx.get("permitted_call_end_local"), d.get("permitted_call_end_local", "21:00"))
    pol_start = _hhmm(d.get("permitted_call_start_local", "07:00"), "07:00")
    pol_end = _hhmm(d.get("permitted_call_end_local", "21:00"), "21:00")
    start, end = max(start, pol_start), min(end, pol_end)  # never wider than the policy
    prov = province(ctx) or ""
    no_sunday_prov = prov in rb.provincial.get("sunday_calls_not_permitted", [])
    sunday_ok = _consent(ctx.get("sunday_contact_permitted")) and not no_sunday_prov
    if no_sunday_prov:
        sreason = f"province {prov} does not allow Sunday collection calls"
    elif not _consent(ctx.get("sunday_contact_permitted")):
        sreason = f"sunday_contact_permitted={ctx.get('sunday_contact_permitted')}"
    else:
        sreason = "Sunday contact permitted 13:00-17:00"
    sw = d.get("sunday_window_local", ["13:00", "17:00"])
    return _TimeRules(
        start=start, end=end, sunday_allowed=sunday_ok, sunday_window=(_hhmm(sw[0], "13:00"), _hhmm(sw[1], "17:00")),
        sunday_reason=sreason, evening_start=_hhmm(d.get("evening_start_local", "17:00"), "17:00"),
        holidays=rb.holidays, hour_channels=tuple(hours.get("applies_to_channels", ["call", "sms"])),
        sunday_channels=tuple(sunday.get("applies_to_channels", ["call", "sms"])),
        holiday_channels=tuple(hol.get("applies_to_channels", ["call", "sms", "email", "push", "letter"])),
        horizon=int(d.get("window_horizon_days", 14)))


def _ceil5(t: time) -> time:
    m = t.hour * 60 + t.minute + (1 if t.second or t.microsecond else 0)
    m = ((m + 4) // 5) * 5
    return time(23, 59) if m >= 24 * 60 else time(m // 60, m % 60)


def _window_for(action: str, now: datetime, tr: _TimeRules, tz: str) -> tuple[Window | None, set[str]]:
    """First permitted slot for an action from `now`. Returns (window or None, rule ids that moved it)."""
    s = ACTIONS[action]
    moved: set[str] = set()
    if s.channel == "none":
        return Window(day=now.date(), time_zone=tz), moved
    for off in range(tr.horizon):
        d = now.date() + timedelta(days=off)
        if s.channel in tr.holiday_channels and d in tr.holidays:
            moved.add("GR-HOLIDAY-01")
            continue
        if s.channel == "letter":
            return Window(day=d, time_zone=tz), moved
        start, end = tr.start, tr.end
        if s.channel in tr.sunday_channels and d.weekday() == 6:
            if not tr.sunday_allowed:
                moved.add("GR-SUNDAY-01")
                continue
            start, end = max(start, tr.sunday_window[0]), min(end, tr.sunday_window[1])
        if s.time_band == "daytime":
            end = min(end, tr.evening_start)
        elif s.time_band == "evening":
            start = max(start, tr.evening_start)
        if off == 0:
            start = max(start, _ceil5(now.time()))
        if start < end:
            return Window(day=d, start_local=_fmt(start), end_local=_fmt(end), time_zone=tz), moved
        if s.channel in tr.hour_channels:  # email/push only follow office hours by convention, not by rule
            moved.add("GR-SUNDAY-01" if d.weekday() == 6 and s.channel in tr.sunday_channels else "GR-HOURS-01")
    return None, moved


# ----------------------------------------------------------------------------------------------- evaluate


def evaluate(case_ctx: dict, candidate_actions: Iterable[str] | None = None, now_local: datetime | None = None,
             rules: RuleBook | None = None) -> GuardrailResult:
    """Apply every contact rule to `case_ctx` and return the allowed (action, channel, window) set + rule trace."""
    rb = rules or load_rules()
    cands = [a for a in (candidate_actions or all_actions()) if a in ACTIONS]
    for r in ROUTE_ACTIONS + ("no_contact_wait",):
        if r not in cands:
            cands.append(r)
    tz = resolve_time_zone(case_ctx, rb)
    now = _local_naive(now_local or default_now_local(case_ctx, rb), tz)

    state: dict[str, Any] = {"service_language": "EN"}
    blocks: list[Block] = []
    mods: dict[str, list[str]] = {a: [] for a in cands}
    routes: list[tuple[str, str]] = []
    approvals: list[dict] = []
    trace: list[TraceEntry | None] = []
    deferred: dict[str, int] = {}

    for rule in rb.rules:
        fn = EVALUATORS.get(rule["kind"])
        if fn is None:
            raise KeyError(f"no evaluator for rule kind {rule['kind']!r} ({rule['id']})")
        ev = fn(rule, case_ctx, cands, now, rb, state)
        if ev.deferred:
            deferred[rule["id"]] = len(trace)
            trace.append(None)
            continue
        cit = citation_text(rule)
        for a, reason in ev.blocks.items():
            blocks.append(Block(a, rule["id"], rb.rule_version, cit, list(rule.get("columns", [])), reason))
        for a, m in ev.mods.items():
            if m not in mods.setdefault(a, []):
                mods[a].append(m)
        if ev.route and ev.outcome in ("blocked", "modified"):
            routes.append((ev.route, rule["id"]))
        if ev.approval:
            approvals.append({**ev.approval, "rule_id": rule["id"]})
        trace.append(TraceEntry(rule["id"], rb.rule_version, rule["description"], ev.outcome,
                                list(rule.get("columns", [])), ev.detail, cit, rule["effect"]["type"]))

    # contact windows (hours, Sunday, holidays) for everything still allowed
    tr = _time_rules(case_ctx, rb)
    blocked_now = {b.action for b in blocks}
    allowed: list[AllowedAction] = []
    moved_by: dict[str, set[str]] = {"GR-HOURS-01": set(), "GR-SUNDAY-01": set(), "GR-HOLIDAY-01": set()}
    for a in cands:
        if a in blocked_now:
            continue
        w, moved = _window_for(a, now, tr, tz)
        for rid in moved:
            moved_by.setdefault(rid, set()).add(a)
        if w is None:
            rid = min(moved) if moved else "GR-HOURS-01"
            rule = rb.rule(rid)
            blocks.append(Block(a, rid, rb.rule_version, citation_text(rule), list(rule.get("columns", [])),
                                f"{rule['reason']}: no permitted slot in the next {tr.horizon} days"))
            continue
        s = ACTIONS[a]
        m = list(mods.get(a, []))
        if w.day and w.day != now.date():
            m.append(f"earliest permitted slot {w.label()}")
        allowed.append(AllowedAction(a, s.channel, s.pressure, w, m))

    for rid, idx in deferred.items():
        rule = rb.rule(rid)
        acts = sorted(moved_by.get(rid, set()))
        if rid == "GR-HOURS-01":
            detail = f"permitted {_fmt(tr.start)}-{_fmt(tr.end)} {tz}; decision time {now:%a %d %b %H:%M}"
        elif rid == "GR-SUNDAY-01":
            detail = tr.sunday_reason
        else:
            upcoming = sorted(h for h in tr.holidays if now.date() <= h <= now.date() + timedelta(days=tr.horizon))
            detail = ("upcoming statutory holidays: " + ", ".join(f"{h:%a %d %b}" for h in upcoming)) \
                if upcoming else "no statutory holiday in the planning horizon"
        outcome = "pass"
        if acts:
            outcome = "modified"
            detail += f"; window moved for {', '.join(acts)}"
        if rid == "GR-HOLIDAY-01" and now.date() in tr.holidays:
            detail = f"today ({now:%d %b}) is a statutory holiday; " + detail
        trace[idx] = TraceEntry(rid, rb.rule_version, rule["description"], outcome, list(rule.get("columns", [])),
                                detail, citation_text(rule), rule["effect"]["type"])

    return GuardrailResult(rule_set=rb.rule_set, rule_version=rb.rule_version, now_local=now, time_zone=tz,
                           service_language=state["service_language"], allowed=allowed, blocked=blocks,
                           trace=[t for t in trace if t is not None], routes=routes, approvals=approvals)
