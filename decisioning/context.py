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

_CASE_COLS = """case_id, golden_customer_id, is_open, case_status, queue, current_dpd,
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
    email_bounce_flag, worst_dpd, broken_ptp_90d, open_ptp_amount, open_ptp_due_date, last_rpc_ts,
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
    p = paths()
    if not data_available():
        return None
    con = connect()
    try:
        case = _one(con, f"SELECT {_CASE_COLS} FROM {_src(p['case_360'])} WHERE case_id = ? LIMIT 1", [case_id])
        if case is None:
            return None
        ctx = make_context()
        # wipe the permissive defaults for anything the data provides (missing => most restrictive)
        for k in ("consent_call", "consent_call_mobile", "consent_autodialer", "consent_sms", "consent_email",
                  "consent_push", "voicemail_permitted", "contact_at_work_permitted", "sunday_contact_permitted",
                  "casl_express_consent_email"):
            ctx[k] = None
        ctx.update(case)
        ctx["as_of_date"] = as_of
        gid = case.get("golden_customer_id")
        cust = None
        if gid:
            cust = _one(con, f"SELECT {_C360_COLS} FROM {_src(p['c360'])} WHERE golden_customer_id = ? LIMIT 1",
                        [gid])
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

        crm_ids = sorted({*(ctx.get("crm_customer_ids") or []), *([case["coll_customer_ref"]]
                                                                  if case.get("coll_customer_ref") else [])})
        ctx["crm_customer_ids"] = crm_ids
        if crm_ids and p["customers"].exists():
            ph = ",".join("?" for _ in crm_ids)
            flags = _one(con, "SELECT " + ", ".join(f"bool_or({f}) AS {f}" for f in _CRM_FLAGS)
                         + f" FROM {_src(p['customers'])} WHERE crm_customer_id IN ({ph})", crm_ids)
            for f in _CRM_FLAGS:
                v = (flags or {}).get(f)
                if f == "casl_express_consent_email":
                    ctx[f] = v
                else:
                    ctx[f] = bool(v)

        _add_contacts(con, p, ctx, as_of, now_local)
        _add_account(con, p, ctx, as_of)
        ctx["text_insight"] = _text_insight(con, p, ctx, as_of)
        return ctx
    finally:
        con.close()


def _add_contacts(con, p: dict, ctx: dict, as_of: date, now_local: datetime | None) -> None:
    """Cap-counting attempts in the rolling 7 days, and the recent contact mix.

    Uses `contact_ts_utc` converted to the customer's own time zone: `contact_ts_local` is in the bank-HQ zone in
    ~1% of rows (source bug), so it is not trusted for the rolling window.
    """
    if not p["contact_events"].exists():
        return
    tz = ZoneInfo(ctx.get("time_zone") or "America/Toronto")
    now = now_local.replace(tzinfo=None) if now_local else datetime.combine(as_of, datetime.min.time()) \
        + timedelta(hours=9)
    now_utc = now.replace(tzinfo=tz).astimezone(UTC).replace(tzinfo=None)
    src = _src(p["contact_events"])
    rows = con.execute(
        f"""SELECT contact_ts_utc, channel FROM {src}
            WHERE case_id = ? AND direction = 'outbound'
              AND contact_ts_utc > ?::TIMESTAMP - INTERVAL 7 DAY AND contact_ts_utc <= ?::TIMESTAMP
              AND (channel = 'call' OR (channel IN ('sms', 'email', 'push') AND payment_link_id IS NOT NULL))
            ORDER BY contact_ts_utc""", [ctx["case_id"], now_utc, now_utc]).fetchall()
    ctx["recent_attempts_local"] = [r[0].replace(tzinfo=UTC).astimezone(tz).replace(tzinfo=None) for r in rows]
    mix = _one(con, f"""SELECT
            count(*) FILTER (WHERE direction = 'outbound' AND channel IN ('sms', 'email', 'push')
                             AND contact_ts_utc > ?::TIMESTAMP - INTERVAL 14 DAY) AS digital_nudges_14d,
            count(*) FILTER (WHERE direction = 'outbound' AND channel = 'call'
                             AND contact_ts_utc > ?::TIMESTAMP - INTERVAL 14 DAY) AS calls_14d,
            count(*) FILTER (WHERE rpc_flag AND contact_ts_utc > ?::TIMESTAMP - INTERVAL 30 DAY) AS rpc_30d,
            count(*) FILTER (WHERE (link_clicked_flag OR email_clicked_flag OR push_opened_flag)
                             AND contact_ts_utc > ?::TIMESTAMP - INTERVAL 14 DAY) AS digital_engaged_14d
          FROM {src} WHERE case_id = ? AND contact_ts_utc <= ?::TIMESTAMP""",
                   [now_utc, now_utc, now_utc, now_utc, ctx["case_id"], now_utc])
    ctx.update({k: int(v or 0) for k, v in (mix or {}).items()})


def _add_account(con, p: dict, ctx: dict, as_of: date) -> None:
    """months_on_book, programmes used in 12 months and a broken-plan approximation for the primary account."""
    acct, product = ctx.get("primary_account_id"), ctx.get("primary_product")
    used: set[str] = set()
    if not acct:
        return
    if product == "card" and p["card_accounts"].exists():
        sql = f"""SELECT months_on_book AS mob, hardship_program_type AS ptype, hardship_start_date AS hs,
                         hardship_end_date AS he, dpd, balance_protection_insurance_flag AS ins
                  FROM {_src(p['card_accounts'])}
                  WHERE card_account_id = ? AND snapshot_date <= ? ORDER BY snapshot_date DESC LIMIT 1"""
    elif product == "overdraft" and p["deposit_accounts"].exists():
        sql = f"""SELECT datediff('month', open_date, ?::DATE) AS mob, NULL AS ptype, NULL::DATE AS hs,
                         NULL::DATE AS he, overdraft_dpd AS dpd, NULL::BOOLEAN AS ins
                  FROM {_src(p['deposit_accounts'])}
                  WHERE deposit_account_id = ? AND snapshot_date <= ? ORDER BY snapshot_date DESC LIMIT 1"""
    elif p["loan_accounts"].exists():
        sql = f"""SELECT datediff('month', origination_date, ?::DATE) AS mob, hardship_program_type AS ptype,
                         hardship_start_date AS hs, hardship_end_date AS he, dpd, creditor_insurance_flag AS ins
                  FROM {_src(p['loan_accounts'])}
                  WHERE loan_id = ? AND snapshot_date <= ? ORDER BY snapshot_date DESC LIMIT 1"""
    else:
        return
    params = [acct, as_of] if product == "card" else [as_of, acct, as_of]
    row = _one(con, sql, params)
    if row:
        if row.get("ins"):  # hardship lever only (may cover payments after an insured event, e.g. job loss)
            ctx["payment_insurance"] = "balance_protection" if product == "card" else "creditor"
        if row.get("mob") is not None:
            ctx["months_on_book"] = int(row["mob"])
        hs, he = _date(row.get("hs")), _date(row.get("he"))
        if row.get("ptype") and hs and hs >= as_of - timedelta(days=365):
            used.update(PLAN_TYPE_TO_PROGRAMS.get(row["ptype"], []))
        # approximation: a plan that ended in the last 90 days while the account is still delinquent
        ctx["broken_plan_90d"] = bool(he and as_of - timedelta(days=90) <= he <= as_of and (row.get("dpd") or 0) > 0)
    # programmes on any of the customer's cases in the last 12 months
    gid = ctx.get("golden_customer_id")
    if gid:
        for (ptype,) in con.execute(
                f"""SELECT DISTINCT hardship_plan_type FROM {_src(p['case_360'])}
                    WHERE golden_customer_id = ? AND hardship_plan_type IS NOT NULL
                      AND hardship_plan_start >= ?::DATE - INTERVAL 365 DAY""", [gid, as_of]).fetchall():
            used.update(PLAN_TYPE_TO_PROGRAMS.get(ptype, []))
    ctx["programs_used_12m"] = sorted(used)


def _text_insight(con, p: dict, ctx: dict, as_of: date) -> dict | None:
    """Latest Layer 3 hardship text signal for the case (or customer) in the 90 days to as_of, if built.

    Reads only the hardship flag/level, the evidence quote and its reference. `hardship_reason` is NOT read: gold
    drops it because a stated reason can encode protected grounds (POL-COLL-004 §4.6).
    """
    tp = p["text_insights"]
    if not tp.exists():
        return None
    try:
        cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {_src(tp)}").fetchall()}
        if "hardship_flag" not in cols:
            return None
        pick = {"evidence_quote": next((c for c in ("hardship_evidence_quote", "evidence_quote") if c in cols), None),
                "evidence_ref": next((c for c in ("source_id", "note_id", "transcript_id") if c in cols), None),
                "ts": next((c for c in ("ts", "note_ts") if c in cols), None),
                "hardship_level": "hardship_level" if "hardship_level" in cols else None,
                "hardship_prob": "hardship_prob" if "hardship_prob" in cols else None,
                "source": "source" if "source" in cols else None,
                "extractor_version": "extractor_version" if "extractor_version" in cols else None}
        keys, params = [], []
        if "case_id" in cols:
            keys.append("case_id = ?")
            params.append(ctx["case_id"])
        if "golden_customer_id" in cols and ctx.get("golden_customer_id"):
            keys.append("golden_customer_id = ?")
            params.append(ctx["golden_customer_id"])
        if not keys:
            return None
        sel = ", ".join(["hardship_flag"] + [f"{c} AS {k}" for k, c in pick.items() if c])
        hit = "hardship_flag" + (" OR hardship_level IN ('possible', 'clear')" if pick["hardship_level"] else "")
        where = f"({' OR '.join(keys)}) AND ({hit})"
        order = ""
        if pick["ts"]:
            where += f" AND CAST({pick['ts']} AS DATE) BETWEEN ?::DATE - INTERVAL 90 DAY AND ?::DATE"
            params += [as_of, as_of]
            order = "ORDER BY " + ("(hardship_level = 'clear') DESC, " if pick["hardship_level"] else "") \
                + f"{pick['ts']} DESC"
        return _one(con, f"SELECT {sel} FROM {_src(tp)} WHERE {where} {order} LIMIT 1", params)
    except Exception:  # noqa: BLE001  Layer 3 schema still moving: never break a recommendation over it
        return None
