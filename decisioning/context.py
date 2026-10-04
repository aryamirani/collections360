"""Case context: the flat dict the guardrail, safeguard and NBA read.

`make_context(**overrides)` builds a synthetic context (permissive defaults: every consent given, no
restrictions, no hardship) for unit tests that need no data. `load_case_context(case_id, as_of)` builds the
same dict from the real data as of 2026-09-28:

- gold `case_360` (case state, flags, PTP, hardship, incumbent NBA),
- gold `c360_customer` (consents, contact_restrictions, permitted hours, language, cash-flow stress, hardship),
- silver `customers` raw flags behind contact_restrictions (bool_or over the person's CRM records),
- gold `contact_events` (cap-counting attempts in the last 7 days, recent contact mix),
- silver card/loan/deposit accounts (months on book, hardship programmes used, for programme eligibility),
- Layer 3 `data/features/text_insights.parquet` when it exists (hardship flag + evidence quote).

In-memory DuckDB over Parquet, memory_limit 2GB. No PII values are put in the context (only has_phone/has_email),
and no protected or proxy column is read (tests/test_decisioning_guardrail.py checks the rule columns against
governance/column_tags.yaml).
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from api.schemas import AS_OF_DATE

REPO = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.environ.get("C360_DATA_DIR", REPO / "data"))


def paths() -> dict[str, Path]:
    d = data_dir()
    return {
        "case_360": d / "gold" / "case_360.parquet",
        "c360": d / "gold" / "c360_customer.parquet",
        "contact_events": d / "gold" / "contact_events.parquet",
        "customers": d / "silver" / "customers.parquet",
        "card_accounts": d / "silver" / "card_accounts.parquet",
        "loan_accounts": d / "silver" / "loan_accounts.parquet",
        "deposit_accounts": d / "silver" / "deposit_accounts.parquet",
        "hardship_programs": d / "silver" / "hardship_programs.parquet",
        "text_insights": d / "features" / "text_insights.parquet",
    }


@lru_cache(maxsize=1)
def rule_defaults() -> dict:
    """`defaults` + `provincial_rule_sets` of governance/policy_rules/contact_rules.yaml."""
    import yaml

    raw = yaml.safe_load((REPO / "governance" / "policy_rules" / "contact_rules.yaml").read_text(encoding="utf-8"))
    return {**raw.get("defaults", {}), "provincial": raw.get("provincial_rule_sets", {})}


def normalise_province(v: Any, contact_rule_set: Any = None) -> str | None:
    """'Ont.' / 'PQ' / 'Quebec' / 'B.C.' -> ON / QC / QC / BC (customer-level codes are not standardised in gold);
    falls back to the case's contact_rule_set prefix (e.g. QC-STD-2026)."""
    aliases = {str(k).upper(): v2 for k, v2 in (rule_defaults().get("province_aliases") or {}).items()}
    if v is not None and str(v).strip():
        key = str(v).strip().upper()
        if key in aliases:
            return aliases[key]
        if len(key) == 2:
            return key
    if contact_rule_set and "-" in str(contact_rule_set):
        return str(contact_rule_set).split("-")[0].upper()
    return None


def resolve_time_zone(ctx: dict) -> str:
    """The customer's own IANA zone; invalid/missing -> by province; else America/Toronto (bank HQ)."""
    tz = ctx.get("time_zone")
    if tz:
        try:
            ZoneInfo(str(tz))
        except (ValueError, KeyError, OSError):
            tz = None
        else:
            return str(tz)
    prov = normalise_province(ctx.get("province_code"), ctx.get("contact_rule_set"))
    return (rule_defaults().get("time_zone_by_province") or {}).get(prov or "", "America/Toronto")


def data_available() -> bool:
    p = paths()
    return p["case_360"].exists() and p["c360"].exists()


def _src(p: Path) -> str:
    return "read_parquet('" + p.as_posix().replace("'", "''") + "')"


def connect():
    import duckdb

    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=4; SET enable_progress_bar=false")
    return con


# --------------------------------------------------------------------------------------- synthetic context

# Plan type (case_360.hardship_plan_type / account hardship_program_type) -> hardship_programs.program_id
PLAN_TYPE_TO_PROGRAMS = {
    "reduced_min_payment": ["HP-CARD-MIN"],
    "reduced_rate": ["HP-CARD-RATE"],
    "skip_payment": ["HP-CARD-SKIP", "HP-LOAN-SKIP"],
    "fixed_payment_plan": ["HP-CARD-FPP"],
    "reduced_payment_3m": ["HP-LOAN-RED3"],
    "term_extension": ["HP-LOAN-EXT"],
    "debt_management_plan": ["HP-DMP"],
}


def make_context(**overrides: Any) -> dict[str, Any]:
    """Synthetic case context with permissive defaults (nothing blocked, no hardship)."""
    ctx: dict[str, Any] = {
        "case_id": "CS-TEST-0001",
        "golden_customer_id": "GC-TEST",
        "as_of_date": AS_OF_DATE,
        "is_open": True,
        "case_status": "open",
        "queue": "mid_stage",
        "current_dpd": 45,
        "current_bucket": "31-60",
        "primary_product": "card",
        "province_code": "ON",
        "contact_rule_set": "ON-STD-2026",
        "time_zone": "America/Toronto",
        "language_of_service": "EN",
        "preferred_language": "EN",
        "preferred_channel": None,
        "total_overdue": 500.0,
        "total_exposure": 5000.0,
        # contact-ability
        "contact_restrictions": [],
        "consent_call": True,
        "consent_call_mobile": True,
        "consent_autodialer": True,
        "consent_sms": True,
        "consent_email": True,
        "consent_push": True,
        "email_bounce_flag": False,
        "voicemail_permitted": True,
        "contact_at_work_permitted": True,
        "primary_phone_type": "mobile",
        "has_phone": True,
        "has_email": True,
        "email_invalid_flag": False,
        "permitted_call_start_local": "07:00",
        "permitted_call_end_local": "21:00",
        "sunday_contact_permitted": True,
        "national_dncl_flag": False,
        "casl_express_consent_email": True,
        # case flags (raw CRM flags default False)
        "cease_contact_flag": False,
        "cease_communication_flag": False,
        "internal_do_not_call_flag": False,
        "bankruptcy_flag": False,
        "consumer_proposal_flag": False,
        "insolvency_hold_flag": False,
        "deceased_flag": False,
        "deceased_hold_flag": False,
        "credit_counselling_agency_flag": False,
        "legal_representative_flag": False,
        "third_party_rep_flag": False,
        "fraud_victim_flag": False,
        "dispute_flag": False,
        "dispute_status": None,
        "complaint_flag": False,
        "legal_referral_flag": False,
        "chargeoff_flag": False,
        # contact history
        "contact_cap_7d": 3,
        "contacts_last_7d": 0,
        "recent_attempts_local": [],
        "digital_nudges_14d": 0,
        "calls_14d": 0,
        "rpc_30d": 0,
        "last_rpc_ts": None,
        # promises
        "promises_broken": 0,
        "broken_ptp_90d": 0,
        "promises_open": 0,
        "current_ptp_amount": None,
        "current_ptp_due_date": None,
        # hardship (financial only)
        "case_hardship_flag": False,
        "case_hardship_source": None,
        "customer_hardship_flag": False,
        "customer_hardship_source": None,
        "hardship_evidence_ref": None,
        "hardship_evidence_quote": None,  # gold (Layer 3 text joined in): display-only evidence
        "hardship_program_active": False,
        "hardship_program_offered": False,
        "hardship_review_date": None,
        "payroll_delay_days": 0,
        "nsf_count_mtd": 0,
        "text_insight": None,
        # programme eligibility inputs
        "months_on_book": 24,
        "programs_used_12m": [],
        "broken_plan_90d": False,
        "payment_insurance": None,  # balance_protection (card) / creditor (loan): hardship lever only
        # incumbent
        "nba_recommendation_last": None,
        "incumbent_action": None,
        "strategy_code": None,
        "test_cell": None,
    }
    ctx.update(overrides)
    return ctx


# ------------------------------------------------------------------------------------------- real context

_CASE_COLS = """case_id, golden_customer_id, is_open, case_status, case_open_date, queue, current_dpd,
    coalesce(current_bucket_recomputed, current_bucket) AS current_bucket, primary_product, primary_account_id,
    province_code, contact_rule_set, language_of_service, strategy_code, test_cell, current_treatment,
    total_overdue, total_exposure, days_in_collections, contact_attempts_total, rpc_count, last_contact_ts,
    last_rpc_ts AS case_last_rpc_ts, promises_total, promises_kept, promises_broken, promises_open,
    current_ptp_amount, current_ptp_due_date, hardship_flag AS case_hardship_flag,
    hardship_source AS case_hardship_source, hardship_program_offered, hardship_program_accepted,
    hardship_plan_type, hardship_plan_start, hardship_plan_end, payment_plan_flag, settlement_offered_flag,
    dispute_flag, dispute_status, complaint_flag, cease_contact_flag, third_party_rep_flag, insolvency_hold_flag,
    deceased_hold_flag, legal_referral_flag, chargeoff_flag, contact_cap_7d, contacts_last_7d,
    nba_recommendation_last, coll_customer_ref"""

_C360_COLS = """crm_customer_ids, survivor_crm_customer_id, time_zone, province_code AS customer_province_code,
    permitted_call_start_local, permitted_call_end_local, sunday_contact_permitted, preferred_language,
    preferred_channel, preferred_contact_window_start, preferred_contact_window_end, consent_call,
    consent_call_mobile, consent_autodialer, consent_sms, consent_email, consent_push, consent_letter,
    voicemail_permitted, contact_at_work_permitted, third_party_authorised_flag, contact_restrictions,
    primary_phone_type, primary_phone_e164 IS NOT NULL AS has_phone, email IS NOT NULL AS has_email,
    email_invalid_flag, email_bounce_flag, worst_dpd, broken_ptp_90d, open_ptp_amount, open_ptp_due_date, last_rpc_ts,
    last_contact_channel, payroll_delay_days, nsf_count_mtd, hardship_flag AS customer_hardship_flag,
    hardship_source AS customer_hardship_source, hardship_evidence_ref, hardship_program_active,
    hardship_evidence_quote,
    hardship_review_date, match_status, min_match_confidence, dq_status"""

# Raw CRM flags behind gold contact_restrictions (+ the two explicit non-blockers). None is protected/proxy.
_CRM_FLAGS = ["national_dncl_flag", "casl_express_consent_email", "internal_do_not_call_flag",
              "cease_communication_flag", "bankruptcy_flag", "consumer_proposal_flag", "deceased_flag",
              "credit_counselling_agency_flag", "legal_representative_flag", "power_of_attorney_flag",
              "fraud_victim_flag"]


def _one(con, sql: str, params: list) -> dict[str, Any] | None:
    cur = con.execute(sql, params)
    row = cur.fetchone()
    if row is None:
        return None
    return dict(zip([d[0] for d in cur.description], row, strict=True))


def _date(v: Any) -> date | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None




def load_case_context(case_id: str, as_of: date = AS_OF_DATE, now_local: datetime | None = None) -> dict | None:
    """Real context for a case as of `as_of` (None when the case is unknown or gold is not built)."""
    return load_case_contexts([case_id], as_of, now_local).get(case_id)


def load_case_contexts(case_ids: list[str], as_of: date = AS_OF_DATE,
                       now_local: datetime | None = None) -> dict[str, dict]:
    """Real contexts for many cases in one pass (set-based queries; the nightly plan loads every open case).

    `load_case_context` calls this with one id, so the real-time card and the nightly batch share one definition.
    """
    p = paths()
    if not data_available() or not case_ids:
        return {}
    con = connect()
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE _ids(case_id VARCHAR)")
        con.executemany("INSERT INTO _ids VALUES (?)", [(c,) for c in dict.fromkeys(case_ids)])
        cases = _rows(con, f"SELECT {_CASE_COLS} FROM {_src(p['case_360'])} "
                           "WHERE case_id IN (SELECT case_id FROM _ids)")
        by_case: dict[str, dict] = {}
        for r in cases:
            by_case.setdefault(r["case_id"], r)
        if not by_case:
            return {}
        gids = sorted({r["golden_customer_id"] for r in by_case.values() if r.get("golden_customer_id")})
        custs: dict[str, dict] = {}
        if gids:
            con.execute("CREATE OR REPLACE TEMP TABLE _gids(golden_customer_id VARCHAR)")
            con.executemany("INSERT INTO _gids VALUES (?)", [(g,) for g in gids])
            for r in _rows(con, f"SELECT golden_customer_id AS _gid, {_C360_COLS} FROM {_src(p['c360'])} "
                                "WHERE golden_customer_id IN (SELECT golden_customer_id FROM _gids)"):
                custs.setdefault(r.pop("_gid"), r)

        out: dict[str, dict] = {}
        for cid, case in by_case.items():
            ctx = make_context()
            # wipe the permissive defaults for anything the data provides (missing => most restrictive)
            for k in ("consent_call", "consent_call_mobile", "consent_autodialer", "consent_sms", "consent_email",
                      "consent_push", "voicemail_permitted", "contact_at_work_permitted", "sunday_contact_permitted",
                      "casl_express_consent_email"):
                ctx[k] = None
            ctx.update(case)
            ctx["as_of_date"] = as_of
            cust = custs.get(case.get("golden_customer_id")) if case.get("golden_customer_id") else None
            if cust:
                ctx.update(cust)
            ctx["province_code"] = normalise_province(case.get("province_code") or (cust or {}).get(
                "customer_province_code"), case.get("contact_rule_set"))
            ctx["time_zone"] = resolve_time_zone(ctx)
            # incumbent = the rules engine's last recommendation, else the current treatment
            ctx["incumbent_action"] = case.get("nba_recommendation_last") or case.get("current_treatment")
            ctx["contact_restrictions"] = list(ctx.get("contact_restrictions") or [])
            ctx["current_ptp_due_date"] = _date(ctx.get("current_ptp_due_date"))
            ctx["hardship_review_date"] = _date(ctx.get("hardship_review_date"))
            ctx["last_rpc_ts"] = ctx.get("last_rpc_ts") or ctx.get("case_last_rpc_ts")
            ctx["crm_customer_ids"] = sorted({*(ctx.get("crm_customer_ids") or []),
                                              *([case["coll_customer_ref"]] if case.get("coll_customer_ref") else [])})
            out[cid] = ctx

        _add_crm_flags(con, p, out)
        _add_contacts(con, p, out, as_of, now_local)
        _add_accounts(con, p, out, as_of)
        _add_text_insights(con, p, out, as_of)
        return out
    finally:
        con.close()


def _rows(con, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _bool_or(vals: list) -> bool | None:
    """SQL bool_or: NULLs ignored; all NULL (or no rows) -> NULL."""
    seen = [v for v in vals if v is not None]
    return any(bool(v) for v in seen) if seen else None


def _add_crm_flags(con, p: dict, ctxs: dict[str, dict]) -> None:
    """Raw CRM flags behind contact_restrictions: bool_or over each person's CRM records (silver customers)."""
    if not p["customers"].exists():
        return
    ids = sorted({i for c in ctxs.values() for i in c["crm_customer_ids"]})
    if not ids:
        return
    con.execute("CREATE OR REPLACE TEMP TABLE _crm(crm_customer_id VARCHAR)")
    con.executemany("INSERT INTO _crm VALUES (?)", [(i,) for i in ids])
    rows: dict[str, list[dict]] = {}
    for r in _rows(con, "SELECT crm_customer_id, " + ", ".join(_CRM_FLAGS) + f" FROM {_src(p['customers'])} "
                        "WHERE crm_customer_id IN (SELECT crm_customer_id FROM _crm)"):
        rows.setdefault(r["crm_customer_id"], []).append(r)
    for ctx in ctxs.values():
        if not ctx["crm_customer_ids"]:
            continue
        recs = [r for i in ctx["crm_customer_ids"] for r in rows.get(i, [])]
        for f in _CRM_FLAGS:
            v = _bool_or([r[f] for r in recs])
            ctx[f] = v if f == "casl_express_consent_email" else bool(v)


def _now_utc(ctx: dict, as_of: date, now_local: datetime | None) -> tuple[datetime, ZoneInfo]:
    tz = ZoneInfo(ctx.get("time_zone") or "America/Toronto")
    now = now_local.replace(tzinfo=None) if now_local else datetime.combine(as_of, datetime.min.time()) \
        + timedelta(hours=9)
    return now.replace(tzinfo=tz).astimezone(UTC).replace(tzinfo=None), tz


def _add_contacts(con, p: dict, ctxs: dict[str, dict], as_of: date, now_local: datetime | None) -> None:
    """Cap-counting attempts in the rolling 7 days, and the recent contact mix (14 / 30 days).

    Uses `contact_ts_utc` converted to the customer's own time zone: `contact_ts_local` is in the bank-HQ zone in
    ~1% of rows (source bug), so it is not trusted for the rolling window.
    """
    if not p["contact_events"].exists():
        return
    nows = {cid: _now_utc(ctx, as_of, now_local) for cid, ctx in ctxs.items()}
    lo = min(n for n, _ in nows.values()) - timedelta(days=30)
    hi = max(n for n, _ in nows.values())
    by_case: dict[str, list[tuple]] = {}
    for r in con.execute(
            f"""SELECT case_id, contact_ts_utc, channel, direction, payment_link_id IS NOT NULL, rpc_flag,
                       (link_clicked_flag OR email_clicked_flag OR push_opened_flag)
                FROM {_src(p['contact_events'])}
                WHERE case_id IN (SELECT case_id FROM _ids)
                  AND contact_ts_utc > ?::TIMESTAMP AND contact_ts_utc <= ?::TIMESTAMP
                ORDER BY case_id, contact_ts_utc""", [lo, hi]).fetchall():
        by_case.setdefault(r[0], []).append(r[1:])
    for cid, ctx in ctxs.items():
        now_utc, tz = nows[cid]
        rows = [r for r in by_case.get(cid, []) if r[0] <= now_utc]
        d7, d14, d30 = (now_utc - timedelta(days=n) for n in (7, 14, 30))
        attempts = [ts for ts, ch, di, link, _, _ in rows if di == "outbound" and ts > d7
                    and (ch == "call" or (ch in ("sms", "email", "push") and link))]
        ctx["recent_attempts_local"] = [ts.replace(tzinfo=UTC).astimezone(tz).replace(tzinfo=None)
                                        for ts in attempts]
        ctx["digital_nudges_14d"] = sum(1 for ts, ch, di, *_ in rows
                                        if di == "outbound" and ch in ("sms", "email", "push") and ts > d14)
        ctx["calls_14d"] = sum(1 for ts, ch, di, *_ in rows if di == "outbound" and ch == "call" and ts > d14)
        ctx["rpc_30d"] = sum(1 for ts, _, _, _, rpc, _ in rows if rpc is True and ts > d30)
        ctx["digital_engaged_14d"] = sum(1 for ts, *_, eng in rows if eng is True and ts > d14)


_ACCOUNT_SQL = {
    "card": """SELECT card_account_id AS acct, months_on_book AS mob, hardship_program_type AS ptype,
                      hardship_start_date AS hs, hardship_end_date AS he, dpd,
                      balance_protection_insurance_flag AS ins
               FROM {src} WHERE card_account_id IN (SELECT acct FROM _accts) AND snapshot_date <= ?
               QUALIFY row_number() OVER (PARTITION BY card_account_id ORDER BY snapshot_date DESC) = 1""",
    "overdraft": """SELECT deposit_account_id AS acct, datediff('month', open_date, ?::DATE) AS mob, NULL AS ptype,
                           NULL::DATE AS hs, NULL::DATE AS he, overdraft_dpd AS dpd, NULL::BOOLEAN AS ins
                    FROM {src} WHERE deposit_account_id IN (SELECT acct FROM _accts) AND snapshot_date <= ?
                    QUALIFY row_number() OVER (PARTITION BY deposit_account_id ORDER BY snapshot_date DESC) = 1""",
    "loan": """SELECT loan_id AS acct, datediff('month', origination_date, ?::DATE) AS mob,
                      hardship_program_type AS ptype, hardship_start_date AS hs, hardship_end_date AS he, dpd,
                      creditor_insurance_flag AS ins
               FROM {src} WHERE loan_id IN (SELECT acct FROM _accts) AND snapshot_date <= ?
               QUALIFY row_number() OVER (PARTITION BY loan_id ORDER BY snapshot_date DESC) = 1""",
}
_ACCOUNT_TABLE = {"card": "card_accounts", "overdraft": "deposit_accounts", "loan": "loan_accounts"}


def _account_kind(p: dict, product: str | None) -> str | None:
    if product == "card" and p["card_accounts"].exists():
        return "card"
    if product == "overdraft" and p["deposit_accounts"].exists():
        return "overdraft"
    if p["loan_accounts"].exists():
        return "loan"
    return None


def _add_accounts(con, p: dict, ctxs: dict[str, dict], as_of: date) -> None:
    """months_on_book, programmes used in 12 months and a broken-plan approximation for the primary account."""
    kinds: dict[str, set[str]] = {}
    for ctx in ctxs.values():
        acct = ctx.get("primary_account_id")
        kind = _account_kind(p, ctx.get("primary_product")) if acct else None
        ctx["_acct_kind"] = kind
        if kind:
            kinds.setdefault(kind, set()).add(acct)
    latest: dict[tuple[str, str], dict] = {}
    for kind, accts in kinds.items():
        con.execute("CREATE OR REPLACE TEMP TABLE _accts(acct VARCHAR)")
        con.executemany("INSERT INTO _accts VALUES (?)", [(a,) for a in sorted(accts)])
        sql = _ACCOUNT_SQL[kind].format(src=_src(p[_ACCOUNT_TABLE[kind]]))
        params = [as_of] if kind == "card" else [as_of, as_of]
        for r in _rows(con, sql, params):
            latest[(kind, r["acct"])] = r
    plan_types: dict[str, set[str]] = {}
    gids = sorted({c["golden_customer_id"] for c in ctxs.values() if c.get("_acct_kind") and
                   c.get("golden_customer_id")})
    if gids:
        con.execute("CREATE OR REPLACE TEMP TABLE _pg(golden_customer_id VARCHAR)")
        con.executemany("INSERT INTO _pg VALUES (?)", [(g,) for g in gids])
        for gid, ptype in con.execute(
                f"""SELECT DISTINCT golden_customer_id, hardship_plan_type FROM {_src(p['case_360'])}
                    WHERE golden_customer_id IN (SELECT golden_customer_id FROM _pg)
                      AND hardship_plan_type IS NOT NULL
                      AND hardship_plan_start >= ?::DATE - INTERVAL 365 DAY""", [as_of]).fetchall():
            plan_types.setdefault(gid, set()).add(ptype)
    for ctx in ctxs.values():
        kind = ctx.pop("_acct_kind", None)
        if not kind:
            continue
        used: set[str] = set()
        row = latest.get((kind, ctx["primary_account_id"]))
        if row:
            if row.get("ins"):  # hardship lever only (may cover payments after an insured event, e.g. job loss)
                ctx["payment_insurance"] = "balance_protection" if ctx.get("primary_product") == "card" else "creditor"
            if row.get("mob") is not None:
                ctx["months_on_book"] = int(row["mob"])
            hs, he = _date(row.get("hs")), _date(row.get("he"))
            if row.get("ptype") and hs and hs >= as_of - timedelta(days=365):
                used.update(PLAN_TYPE_TO_PROGRAMS.get(row["ptype"], []))
            # approximation: a plan that ended in the last 90 days while the account is still delinquent
            ctx["broken_plan_90d"] = bool(he and as_of - timedelta(days=90) <= he <= as_of
                                          and (row.get("dpd") or 0) > 0)
        # programmes on any of the customer's cases in the last 12 months
        for ptype in plan_types.get(ctx.get("golden_customer_id"), ()):
            used.update(PLAN_TYPE_TO_PROGRAMS.get(ptype, []))
        ctx["programs_used_12m"] = sorted(used)


def _add_text_insights(con, p: dict, ctxs: dict[str, dict], as_of: date) -> None:
    """Latest Layer 3 hardship text signal per case (case or customer match) in the 90 days to as_of, if built.

    Reads only the hardship flag/level, the evidence quote and its reference. `hardship_reason` is NOT read: gold
    drops it because a stated reason can encode protected grounds (POL-COLL-004 §4.6). Clear beats possible, then
    the latest wins.
    """
    tp = p["text_insights"]
    for ctx in ctxs.values():
        ctx["text_insight"] = None
    if not tp.exists():
        return
    try:
        cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {_src(tp)}").fetchall()}
        if "hardship_flag" not in cols:
            return
        pick = {"evidence_quote": next((c for c in ("hardship_evidence_quote", "evidence_quote") if c in cols), None),
                "evidence_ref": next((c for c in ("source_id", "note_id", "transcript_id") if c in cols), None),
                "ts": next((c for c in ("ts", "note_ts") if c in cols), None),
                "hardship_level": "hardship_level" if "hardship_level" in cols else None,
                "hardship_prob": "hardship_prob" if "hardship_prob" in cols else None,
                "source": "source" if "source" in cols else None,
                "extractor_version": "extractor_version" if "extractor_version" in cols else None}
        has_case, has_gid = "case_id" in cols, "golden_customer_id" in cols
        if not (has_case or has_gid):
            return
        gids = sorted({c["golden_customer_id"] for c in ctxs.values() if c.get("golden_customer_id")})
        con.execute("CREATE OR REPLACE TEMP TABLE _tg(golden_customer_id VARCHAR)")
        con.executemany("INSERT INTO _tg VALUES (?)", [(g,) for g in gids])
        keys = []
        if has_case:
            keys.append("case_id IN (SELECT case_id FROM _ids)")
        if has_gid and gids:
            keys.append("golden_customer_id IN (SELECT golden_customer_id FROM _tg)")
        hit = "hardship_flag" + (" OR hardship_level IN ('possible', 'clear')" if pick["hardship_level"] else "")
        sel = ", ".join(["hardship_flag"] + [f"{c} AS {k}" for k, c in pick.items() if c]
                        + [f"{'case_id' if has_case else 'NULL'} AS _case_id",
                           f"{'golden_customer_id' if has_gid else 'NULL'} AS _gid"])
        where, params = f"({' OR '.join(keys)}) AND ({hit})", []
        if pick["ts"]:
            where += f" AND CAST({pick['ts']} AS DATE) BETWEEN ?::DATE - INTERVAL 90 DAY AND ?::DATE"
            params = [as_of, as_of]
        by_case: dict[str, list[dict]] = {}
        by_gid: dict[str, list[dict]] = {}
        for r in _rows(con, f"SELECT {sel} FROM {_src(tp)} WHERE {where}", params):
            if r["_case_id"] is not None:
                by_case.setdefault(r["_case_id"], []).append(r)
            if r["_gid"] is not None:
                by_gid.setdefault(r["_gid"], []).append(r)

        def rank(r: dict) -> tuple:
            return (r.get("hardship_level") == "clear" if pick["hardship_level"] else False,
                    r["ts"])  # ts is never NULL here (BETWEEN filter)

        for cid, ctx in ctxs.items():
            cands = {id(r): r for r in by_case.get(cid, []) + by_gid.get(ctx.get("golden_customer_id") or "", [])}
            if not cands:
                continue
            best = max(cands.values(), key=rank) if pick["ts"] else next(iter(cands.values()))
            ctx["text_insight"] = {k: v for k, v in best.items() if k not in ("_case_id", "_gid")}
    except Exception:  # noqa: BLE001  Layer 3 schema still moving: never break a recommendation over it
        for ctx in ctxs.values():
            ctx["text_insight"] = None
