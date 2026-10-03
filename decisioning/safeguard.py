"""Financial hardship safeguard (deterministic, no AI). Runs after the guardrail, before any scoring.

    from decisioning.safeguard import apply
    sg = apply(ctx, guardrail_result, text_insight=None)   # text_insight: Layer 3 dict, optional
    sg.active, sg.level              # any FINANCIAL hardship signal; clear (stated/recorded) or possible (inferred)
    sg.allowed                       # subset of guardrail_result.allowed: supportive actions only when active
    sg.eligible_programs             # hardship_programs checked by rules (product, DPD, months on book, ...)
    sg.approval, sg.specialist_routing, sg.script
    sg.hardship_info()               # -> api.schemas.HardshipInfo for the NBA card

Inputs are FINANCIAL hardship signals only: case/customer `hardship_flag` (+ source), an active hardship plan,
cash-flow stress (`payroll_delay_days`, `nsf_count_mtd`) and Layer 3's text hardship flag with its evidence quote.
Vulnerability, accessibility and every protected/proxy column are never read (POL-COLL-004 §4.5-4.6; organiser
rule). Rules and thresholds: governance/policy_rules/hardship_rules.yaml.

Monotone by construction: the safeguard only removes actions from the guardrail's allowed set, so turning a
hardship signal on can lower the maximum allowed pressure but never raise it
(tests/test_decisioning_monotone.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from api.schemas import AS_OF_DATE, HardshipInfo
from decisioning.actions import ACTIONS, APPROVAL_RANK, max_approval
from decisioning.context import paths as data_paths
from decisioning.guardrail import AllowedAction, Block, GuardrailResult, TraceEntry, citation_text

REPO = Path(__file__).resolve().parents[1]
RULES_PATH = REPO / "governance" / "policy_rules" / "hardship_rules.yaml"
RAW_PROGRAMS = REPO / "maple_data" / "maple_collections_release" / "data" / "hardship_programs.csv"

LEVEL_RANK = {"none": 0, "possible": 1, "clear": 2}
SOURCE_LITERALS = ("agent_coded", "customer_form", "model", "llm_flag")  # api.schemas.HardshipInfo.source
# gold hardship_source values -> HardshipInfo.source (text_note / text_call come from Layer 3 text joined into gold)
SOURCE_MAP = {"text_note": "llm_flag", "text_call": "llm_flag", "text": "llm_flag"}
SOURCE_PHRASE = {"agent_coded": "by an agent", "customer_form": "from the customer's hardship form",
                 "model": "by the bank's model", "llm_flag": "from notes or calls",
                 "text_note": "from an agent note", "text_call": "from a call transcript"}


@lru_cache(maxsize=4)
def load_rules(path: str | None = None) -> dict:
    raw = yaml.safe_load(Path(path or RULES_PATH).read_text(encoding="utf-8"))
    raw["_rules"] = {r["id"]: r for r in raw["rules"]}
    raw["_signals"] = {s["id"]: s for s in raw["signals"]}
    return raw


# ------------------------------------------------------------------------------------------- programmes


@dataclass(frozen=True)
class Program:
    program_id: str
    version: str
    name: str
    product_types: tuple[str, ...]
    min_hardship_level: str
    max_dpd: int
    min_months_on_book: int
    max_uses_12m: int
    excludes_insolvency: bool
    excludes_broken_plan_90d: bool
    requires_income_evidence: bool
    duration_months: int | None
    approver_level: str
    description: str = ""
    policy_section: str = ""


def _bool(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "t", "1", "yes") if v is not None else False


def _int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _program_from_row(r: dict) -> Program:
    pt = r.get("product_types")
    if isinstance(pt, str):
        try:
            pt = json.loads(pt)
        except ValueError:
            pt = [x.strip() for x in pt.strip("[]").replace('"', "").split(",") if x.strip()]
    return Program(
        program_id=str(r["program_id"]), version=str(r.get("version") or ""), name=str(r.get("program_name") or ""),
        product_types=tuple(pt or ()), min_hardship_level=str(r.get("min_hardship_level") or "clear"),
        max_dpd=_int(r.get("max_dpd"), 0), min_months_on_book=_int(r.get("min_months_on_book"), 0),
        max_uses_12m=_int(r.get("max_uses_12m"), 1), excludes_insolvency=_bool(r.get("excludes_insolvency")),
        excludes_broken_plan_90d=_bool(r.get("excludes_broken_plan_90d")),
        requires_income_evidence=_bool(r.get("requires_income_evidence")),
        duration_months=_int(r.get("duration_months"), 0) or None,
        approver_level=str(r.get("approver_level") or "hardship_specialist"),
        description=str(r.get("description") or ""), policy_section=str(r.get("policy_section") or ""))


def _current(rows: list[dict], as_of: date) -> list[dict]:
    out = {}
    for r in rows:
        f, t = str(r.get("effective_from") or "0000")[:10], str(r.get("effective_to") or "9999")[:10]
        if f <= as_of.isoformat() <= t:
            out[r["program_id"]] = r
    return list(out.values())


@lru_cache(maxsize=4)
def load_programs(as_of: date = AS_OF_DATE) -> tuple[Program, ...]:
    """Current hardship_programs versions at as_of: silver Parquet, else the raw CSV, else empty (CI)."""
    p = data_paths()["hardship_programs"]
    rows: list[dict] = []
    if p.exists():
        import duckdb

        con = duckdb.connect(":memory:")
        cur = con.execute("SELECT * FROM read_parquet('" + p.as_posix().replace("'", "''") + "')")
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
        con.close()
    elif RAW_PROGRAMS.exists():
        import csv

        with RAW_PROGRAMS.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return tuple(_program_from_row(r) for r in _current(rows, as_of))


@dataclass
class ProgramCheck:
    program_id: str
    name: str
    eligible: bool
    reasons: list[str]  # why not eligible (empty when eligible)
    notes: list[str]  # e.g. income evidence needed
    approver_level: str
    approval: str  # mapped to none / team_lead / supervisor
    duration_months: int | None = None


def check_programs(ctx: dict, level: str, programs: tuple[Program, ...] | list[Program], rules: dict) -> list[
        ProgramCheck]:
    """Rule-based eligibility for every programme (HS-ELIG-01, HS-EVIDENCE-01)."""
    er = rules["_rules"]["HS-ELIG-01"]
    amap = rules["_rules"]["HS-APPROVAL-01"]["approver_map"]
    aliases = er.get("product_aliases", {})
    product = aliases.get(ctx.get("primary_product"), ctx.get("primary_product"))
    dpd = ctx.get("current_dpd")
    mob = ctx.get("months_on_book")
    used = set(ctx.get("programs_used_12m") or [])
    restr = {str(r).lower() for r in (ctx.get("contact_restrictions") or [])}
    insolvent = "insolvency_stay" in restr or any(_bool(ctx.get(f)) for f in (
        "bankruptcy_flag", "consumer_proposal_flag", "insolvency_hold_flag")) or ctx.get("case_status") == \
        "insolvency_hold"
    out = []
    for p in programs:
        if p.min_hardship_level == "none":
            continue  # not a hardship option (e.g. HP-SETTLE, a settlement)
        why, notes = [], []
        if product not in p.product_types:
            why.append(f"not for {product or 'this product'} (for {', '.join(p.product_types)})")
        if LEVEL_RANK.get(level, 0) < LEVEL_RANK.get(p.min_hardship_level, 2):
            why.append(f"needs {p.min_hardship_level} hardship (signal is {level})")
        if dpd is not None and int(dpd) > p.max_dpd:
            why.append(f"{dpd} days past due is over the {p.max_dpd}-day limit")
        if mob is None:
            notes.append("verify months on book")
        elif int(mob) < p.min_months_on_book:
            why.append(f"{mob} months on book, needs {p.min_months_on_book}")
        if p.program_id in used and p.max_uses_12m <= 1:
            why.append(f"already used in the last 12 months (max {p.max_uses_12m})")
        if p.excludes_insolvency and insolvent:
            why.append("not available in a bankruptcy or consumer proposal (POL-COLL-004 §4.2)")
        if p.excludes_broken_plan_90d and _bool(ctx.get("broken_plan_90d")):
            why.append("a hardship plan was broken in the last 90 days")
        if p.program_id == "HP-DMP" and not _bool(ctx.get(er.get("dmp_requires", "credit_counselling_agency_flag"))):
            why.append("needs a non-profit credit counsellor representing the customer")
        if p.requires_income_evidence:
            notes.append("income and expense evidence required (POL-COLL-004 §4.3)")
        out.append(ProgramCheck(p.program_id, p.name, not why, why, notes, p.approver_level,
                                amap.get(p.approver_level, "supervisor"), p.duration_months))
    # easiest to approve first, then shortest
    out.sort(key=lambda c: (not c.eligible, APPROVAL_RANK.get(c.approval, 2), c.duration_months or 99, c.program_id))
    return out


# ------------------------------------------------------------------------------------------- signals


@dataclass
class Signal:
    id: str
    description: str
    active: bool
    level: str  # possible / clear
    source: str | None  # agent_coded / customer_form / model / llm_flag
    value: Any
    columns: list[str]
    evidence_quote: str | None = None
    evidence_ref: str | None = None


def detect_signals(ctx: dict, text_insight: dict | None = None, rules: dict | None = None) -> list[Signal]:
    rules = rules or load_rules()
    sig = rules["_signals"]
    out: list[Signal] = []
    for sid in ("HS-SIG-CASE", "HS-SIG-CUSTOMER"):
        s = sig[sid]
        on = _bool(ctx.get(s["field"]))
        src = ctx.get(s["source_field"]) or ("agent_coded" if on else None)
        lvl = s["level_by_source"].get(src, "possible") if on else "none"
        cust = on and sid == "HS-SIG-CUSTOMER"
        out.append(Signal(sid, s["description"], on, lvl, src if on else None, ctx.get(s["field"]), s["columns"],
                          evidence_quote=ctx.get("hardship_evidence_quote") if cust else None,
                          evidence_ref=ctx.get("hardship_evidence_ref") if cust else None))
    s = sig["HS-SIG-PLAN"]
    on = _bool(ctx.get(s["field"]))
    out.append(Signal("HS-SIG-PLAN", s["description"], on, s["level"] if on else "none",
                      "agent_coded" if on else None, ctx.get(s["field"]), s["columns"]))
    for sid in ("HS-SIG-PAYROLL", "HS-SIG-NSF"):
        s = sig[sid]
        v = ctx.get(s["field"])
        on = v is not None and _int(v) >= int(s["min"])
        out.append(Signal(sid, s["description"].replace("payroll_delay_days_min", str(s["min"])).replace(
            "nsf_count_min", str(s["min"])), on, s["level"] if on else "none", "model" if on else None, v,
            s["columns"]))
    s = sig["HS-SIG-TEXT"]
    ti = text_insight if text_insight is not None else ctx.get("text_insight")
    on, lvl, quote, ref = False, "none", None, None
    if ti:
        prob = ti.get("hardship_prob")
        tl = str(ti.get("hardship_level") or "").lower()
        on = _bool(ti.get("hardship_flag")) or tl in ("possible", "clear") \
            or (prob is not None and float(prob) >= float(s["prob_min"]))
        if on:
            quote = ti.get("evidence_quote") or None
            ref = ti.get("evidence_ref") or ti.get("note_id") or ti.get("transcript_id") or ti.get("source_id")
            if tl in ("possible", "clear"):
                lvl = tl
            else:
                lvl = s["level_if_stated"] if quote else s["level"]
    out.append(Signal("HS-SIG-TEXT", s["description"], on, lvl, "llm_flag" if on else None,
                      ti.get("hardship_flag") if ti else None, s["columns"], quote, ref))
    return out


# ------------------------------------------------------------------------------------------- result


@dataclass
class SafeguardResult:
    rule_version: str
    active: bool
    level: str
    signals: list[Signal]
    allowed: list[AllowedAction]
    blocked: list[Block]
    trace: list[TraceEntry]
    max_pressure_before: int
    max_pressure: int
    programs: list[ProgramCheck] = field(default_factory=list)
    approval: str = "none"
    approval_reason: str | None = None
    specialist_routing: bool = False
    queue: str | None = None
    script: list[str] = field(default_factory=list)
    review_date: date | None = None
    levers: list[str] = field(default_factory=list)  # e.g. payment-protection insurance claim to check

    @property
    def eligible_programs(self) -> list[ProgramCheck]:
        return [p for p in self.programs if p.eligible]

    def active_signals(self) -> list[Signal]:
        return [s for s in self.signals if s.active]

    def source(self) -> str | None:
        order = ["HS-SIG-CASE", "HS-SIG-CUSTOMER", "HS-SIG-TEXT", "HS-SIG-PLAN", "HS-SIG-PAYROLL", "HS-SIG-NSF"]
        for sid in order:
            s = next((x for x in self.signals if x.id == sid and x.active), None)
            src = SOURCE_MAP.get(s.source, s.source) if s else None
            if src in SOURCE_LITERALS:
                return src
        return None

    def evidence(self) -> tuple[str | None, str | None]:
        for sid in ("HS-SIG-TEXT", "HS-SIG-CUSTOMER"):  # Layer 3 row first, then gold's evidence quote
            s = next((x for x in self.signals if x.id == sid and x.active), None)
            if s and s.evidence_quote:
                return s.evidence_quote, s.evidence_ref
        ref = next((s.evidence_ref for s in self.signals if s.active and s.evidence_ref), None)
        return None, ref

    def summary(self) -> str:
        parts = []
        for s in self.active_signals():
            if s.id == "HS-SIG-PAYROLL":
                parts.append(f"payroll {s.value} days late")
            elif s.id == "HS-SIG-NSF":
                parts.append(f"{s.value} NSF events this month")
            elif s.id == "HS-SIG-TEXT":
                parts.append(("hardship stated" if s.level == "clear" else "possible hardship mentioned")
                             + " in a recent note or call")
            elif s.id == "HS-SIG-PLAN":
                parts.append("a hardship plan is active")
            elif s.id == "HS-SIG-CASE":
                parts.append(f"flagged on the case {SOURCE_PHRASE.get(s.source or '', 'by an agent')}")
            elif s.id == "HS-SIG-CUSTOMER" and not any(x.id == "HS-SIG-CASE" and x.active for x in self.signals):
                parts.append(f"flagged for the customer {SOURCE_PHRASE.get(s.source or '', 'by an agent')}")
        return "; ".join(parts)

    def hardship_info(self) -> HardshipInfo:
        quote, ref = self.evidence()
        return HardshipInfo(flag=self.active, source=self.source() if self.active else None, evidence_quote=quote,
                            evidence_ref=ref, safeguard_applied=self.active,
                            specialist_routing=self.specialist_routing,
                            eligible_programs=[p.program_id for p in self.eligible_programs],
                            review_date=self.review_date)


def _trace(rule: dict, version: str, outcome: str, detail: str, columns: list[str] | None = None) -> TraceEntry:
    return TraceEntry(rule["id"], version, rule["description"], outcome, list(columns or rule.get("columns", [])),
                      detail, citation_text(rule), "safeguard")


def apply(ctx: dict, guardrail: GuardrailResult, text_insight: dict | None = None,
          programs: tuple[Program, ...] | list[Program] | None = None) -> SafeguardResult:
    """Restrict the guardrail's allowed set when there is financial hardship. Never adds an action."""
    rules = load_rules()
    ver = str(rules["rule_version"])
    R = rules["_rules"]
    signals = detect_signals(ctx, text_insight, rules)
    active = any(s.active for s in signals)
    level = max((s.level for s in signals if s.active), key=lambda lv: LEVEL_RANK.get(lv, 0), default="none")
    before = guardrail.max_pressure()
    sig_cols = sorted({c for s in signals for c in s.columns})

    if not active:
        trace = [_trace(R[rid], ver, "not_applicable", "no financial hardship signal", sig_cols if rid ==
                        "HS-RESTRICT-01" else None) for rid in R]
        return SafeguardResult(ver, False, "none", signals, list(guardrail.allowed), [], trace, before, before)

    allowed = list(guardrail.allowed)
    blocked: list[Block] = []
    trace: list[TraceEntry] = []
    sig_txt = ", ".join(f"{s.id}={s.value}" for s in signals if s.active)

    # HS-RESTRICT-01: supportive actions only, pressure capped
    r = R["HS-RESTRICT-01"]
    supportive, cap = set(r["supportive_actions"]), int(r["max_pressure"])
    keep, gone = [], []
    for a in allowed:
        if a.action in supportive and a.pressure <= cap:
            keep.append(a)
        else:
            gone.append(a.action)
            blocked.append(Block(a.action, r["id"], ver, citation_text(r), sig_cols, r["reason"]))
    allowed = keep
    trace.append(_trace(r, ver, "blocked" if gone else "pass",
                        f"{sig_txt} (level {level}); supportive only, pressure <= {cap}"
                        + (f"; removed {', '.join(gone)}" if gone else ""), sig_cols))

    # HS-OFFER-FIRST-01: no payment request before an eligible option has been offered
    r = R["HS-OFFER-FIRST-01"]
    if not _bool(ctx.get("hardship_program_offered")):
        asks = [a.action for a in allowed if ACTIONS[a.action].asks_payment]
        for x in asks:
            blocked.append(Block(x, r["id"], ver, citation_text(r), list(r["columns"]), r["reason"]))
        allowed = [a for a in allowed if a.action not in asks]
        trace.append(_trace(r, ver, "blocked" if asks else "pass",
                            "hardship_program_offered=false: offer an option before any payment request"
                            + (f"; held back {', '.join(asks)}" if asks else "")))
    else:
        trace.append(_trace(r, ver, "pass", "a hardship option was already offered on this case"))

    # HS-ELIG-01 / HS-EVIDENCE-01: programme eligibility by rules
    progs = list(programs) if programs is not None else list(load_programs(ctx.get("as_of_date") or AS_OF_DATE))
    checks = check_programs(ctx, level, progs, rules)
    eligible = [c for c in checks if c.eligible]
    r = R["HS-ELIG-01"]
    if not progs:
        trace.append(_trace(r, ver, "not_applicable", "hardship_programs not loaded"))
    else:
        trace.append(_trace(r, ver, "pass" if eligible else "modified",
                            ("eligible: " + ", ".join(c.program_id for c in eligible)) if eligible else
                            "no eligible programme: " + "; ".join(f"{c.program_id}: {c.reasons[0]}"
                                                                  for c in checks[:3] if c.reasons)))
    if not eligible and any(a.action == "offer_hardship_plan" for a in allowed):
        allowed = [a for a in allowed if a.action != "offer_hardship_plan"]
        blocked.append(Block("offer_hardship_plan", r["id"], ver, citation_text(r), list(r["columns"]),
                             "No hardship programme is eligible on the rules; the specialist reviews the case"))
    r = R["HS-EVIDENCE-01"]
    ev = [c.program_id for c in eligible if any("evidence" in n for n in c.notes)]
    trace.append(_trace(r, ver, "modified" if ev else "pass",
                        ("income evidence needed for " + ", ".join(ev)) if ev else "no evidence needed for the "
                        "eligible options (3 months or less)"))

    # HS-INSURANCE-01: payment-protection insurance is an option to offer, never a reason for more pressure
    r = R["HS-INSURANCE-01"]
    levers = []
    ins = ctx.get("payment_insurance")
    if ins:
        levers.append(r["lever_text"].get(ins, r["lever_text"]["creditor"]))
        trace.append(_trace(r, ver, "modified", f"payment_insurance={ins}: " + levers[0]))
    else:
        trace.append(_trace(r, ver, "not_applicable", "no payment-protection insurance on the account"))

    # HS-ROUTE-01: hardship specialist queue
    r = R["HS-ROUTE-01"]
    trace.append(_trace(r, ver, "modified", f"route to the {r['queue']} queue ({r['routing_rule']})", []))

    # HS-APPROVAL-01: a person confirms; programme approver level
    r = R["HS-APPROVAL-01"]
    approval = max_approval(r["min_approval"], eligible[0].approval if eligible else None)
    why = "a person confirms the supportive-only treatment"
    if eligible:
        why += f"; {eligible[0].program_id} is approved at {eligible[0].approver_level.replace('_', ' ')} level"
    trace.append(_trace(r, ver, "modified", f"{approval.replace('_', ' ')} approval: {why}"))

    note = "acknowledge hardship; offer an option before any payment ask"
    allowed = [replace(a, modifications=[*a.modifications, note]) if ACTIONS[a.action].customer_contact else a
               for a in allowed]  # copies: the guardrail result is left untouched

    after = max((a.pressure for a in allowed), default=0)
    return SafeguardResult(
        rule_version=ver, active=True, level=level, signals=signals, allowed=allowed, blocked=blocked, trace=trace,
        max_pressure_before=before, max_pressure=after, programs=checks, approval=approval, approval_reason=why,
        specialist_routing=True, queue=R["HS-ROUTE-01"]["queue"], script=list(R["HS-OFFER-FIRST-01"]["script"]),
        review_date=ctx.get("hardship_review_date"), levers=levers)
