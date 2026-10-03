"""Data access shared by the FastAPI app (api/main.py) and the Streamlit app (app/).

Everything reads Parquet through in-memory DuckDB (memory_limit 2GB, 4 threads) and the per-role secure
views from governance/views.py, so masking and row scope are the same in the API and the UI.

C360: served from data/gold/c360_customer.parquet when it exists, otherwise assembled from the identity
outputs (golden_summary + identity_crosswalk) plus the CRM record and open case from silver
("identity_fallback").
"""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from api.schemas import AS_OF_DATE, C360View, SourceKey, StewardDecision, StewardDecisionCreate
from governance.views import column_action, qliteral, source_expr, table_allowed, view_sql

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("C360_DATA_DIR", REPO / "data"))
RAW = REPO / "maple_data" / "maple_collections_release" / "data"


class DataNotReady(RuntimeError):
    """A layer's output is not built yet (API maps it to 503)."""


class NotVisible(LookupError):
    """Row not found, or outside the role's scope (API maps it to 404)."""


def paths() -> dict[str, Path]:
    return {
        "gold_c360": DATA / "gold" / "c360_customer.parquet",
        "gold_case_360": DATA / "gold" / "case_360.parquet",
        "silver_customers": DATA / "silver" / "customers.parquet",
        "silver_cases": DATA / "silver" / "collections_cases.parquet",
        "golden_summary": DATA / "identity" / "golden_summary.parquet",
        "identity_crosswalk": DATA / "identity" / "identity_crosswalk.parquet",
        "steward_queue": DATA / "identity" / "steward_queue.parquet",
        "steward_decisions": DATA / "identity" / "steward_decisions.parquet",
        "dq_issues": DATA / "dq" / "dq_issues.parquet",
        "decision_log": DATA / "decisions" / "decision_log.jsonl",
        "feature_list": REPO / "features" / "feature_list.yaml",
    }


def data_status() -> dict[str, bool]:
    return {k: p.exists() for k, p in paths().items()}


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit = '2GB'; SET threads = 4; SET enable_progress_bar = false")
    return con


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _table_source(table: str) -> str | None:
    """gold > silver > raw for the tables the app needs."""
    p = paths()
    cand = {
        "collections_cases": [p["gold_case_360"], p["silver_cases"], RAW / "collections_cases.csv"],
        "customers": [p["silver_customers"], RAW / "customers.csv"],
    }.get(table, [DATA / "silver" / f"{table}.parquet"])
    for c in cand:
        if c.exists():
            return str(c)
    return None


def _cases_source() -> str | None:
    return _table_source("collections_cases")


def _role_view(con, table: str, role: str, scope: dict | None, source: str | None = None) -> bool:
    src = source or _table_source(table)
    if not src or not table_allowed(role, table):
        return False
    con.execute(view_sql(table, src, role, scope=scope, cases_source=_cases_source(), con=con))
    return True


# --------------------------------------------------------------------------------------------- worklist


@lru_cache(maxsize=1)
def agents_with_open_cases(limit: int = 300) -> list[dict]:
    """Agents (and their team) ordered by open-case count. Operational data, no PII."""
    src = _cases_source()
    if not src:
        return []
    con = connect()
    return _rows(con, f"""
        SELECT assigned_agent_id AS agent_id, any_value(assigned_team) AS team_id, count(*) AS open_cases
        FROM {source_expr(src)} WHERE case_status = 'open' AND assigned_agent_id IS NOT NULL
        GROUP BY 1 ORDER BY 3 DESC, 1 LIMIT {int(limit)}""")


@lru_cache(maxsize=1)
def teams() -> list[str]:
    return sorted({a["team_id"] for a in agents_with_open_cases() if a.get("team_id")})


WORKLIST_COLS = ["case_id", "coll_customer_ref", "golden_customer_id", "queue", "current_bucket", "current_dpd",
                 "total_overdue", "case_status", "assigned_agent_id", "assigned_team", "hardship_flag",
                 "current_ptp_due_date", "next_scheduled_action", "nba_recommendation_last", "case_open_date"]


def worklist(role: str, scope: dict | None = None, limit: int = 200, open_only: bool = True) -> pd.DataFrame:
    con = connect()
    if not _role_view(con, "collections_cases", role, scope):
        raise DataNotReady("collections_cases not built (silver) and raw data absent")
    cols = [c for c in WORKLIST_COLS if c in con.sql("SELECT * FROM collections_cases LIMIT 0").columns]
    where = "WHERE case_status = 'open'" if open_only and "case_status" in cols else ""
    order = "ORDER BY TRY_CAST(current_dpd AS INT) DESC NULLS LAST" if "current_dpd" in cols else ""
    return con.sql(f"SELECT {', '.join(cols)} FROM collections_cases {where} {order} LIMIT {int(limit)}").df()


def case_context(case_id: str) -> dict[str, Any]:
    """Unmasked operational context for a case (used to build the NBA request). No PII columns."""
    src = _cases_source()
    if not src:
        return {}
    con = connect()
    rows = _rows(con, f"""SELECT case_id, coll_customer_ref, hardship_flag, hardship_source, nba_recommendation_last,
                           current_bucket, current_dpd, queue FROM {source_expr(src)} WHERE case_id = ? LIMIT 1""",
                 [case_id])
    if not rows:
        return {}
    ctx = rows[0]
    if isinstance(ctx.get("hardship_flag"), str):
        ctx["hardship_flag"] = ctx["hardship_flag"].lower() == "true"
    ctx["golden_customer_id"] = golden_id_for_crm(ctx.get("coll_customer_ref"))
    return ctx


# --------------------------------------------------------------------------------------------- identity


def golden_id_for_crm(crm_id: str | None) -> str | None:
    p = paths()["identity_crosswalk"]
    if not crm_id or not p.exists():
        return None
    con = connect()
    r = con.execute(f"""SELECT golden_customer_id FROM read_parquet({qliteral(str(p))})
                        WHERE system IN ('crm', 'collections') AND source_key = ? LIMIT 1""", [crm_id]).fetchone()
    return r[0] if r else None


def golden_id_for_case(case_id: str) -> str | None:
    ctx = case_context(case_id)
    return ctx.get("golden_customer_id")


def resolve_golden_id(query: str) -> str | None:
    """Golden id, CRM id, any source key, or case id -> golden_customer_id."""
    q = query.strip()
    if q.startswith("GC-"):
        return q
    if q.startswith("CS-"):
        return golden_id_for_case(q)
    p = paths()["identity_crosswalk"]
    if not p.exists():
        return None
    con = connect()
    r = con.execute(f"SELECT golden_customer_id FROM read_parquet({qliteral(str(p))}) WHERE source_key = ? LIMIT 1",
                    [q]).fetchone()
    return r[0] if r else None


# --------------------------------------------------------------------------------------------- C360


def _visibility(role: str, table: str, columns: list[str]) -> tuple[list[str], list[str]]:
    masked, dropped = [], []
    for c in columns:
        a = column_action(role, table, c)
        if a == "mask":
            masked.append(c)
        elif a == "drop":
            dropped.append(c)
    return masked, dropped


def get_c360(golden_customer_id: str, role: str = "supervisor", scope: dict | None = None) -> C360View:
    p = paths()
    if p["gold_c360"].exists():
        return _c360_from_gold(golden_customer_id, role, scope)
    if p["golden_summary"].exists() and p["identity_crosswalk"].exists():
        return _c360_from_identity(golden_customer_id, role, scope)
    raise DataNotReady("gold c360_customer and identity outputs are not built yet")


def _c360_from_gold(gid: str, role: str, scope: dict | None) -> C360View:
    con = connect()
    src = str(paths()["gold_c360"])
    con.execute(view_sql("c360_customer", src, role, scope=scope, cases_source=_cases_source(), con=con))
    rows = _rows(con, "SELECT * FROM c360_customer WHERE golden_customer_id = ? ORDER BY as_of_date DESC LIMIT 1",
                 [gid])
    if not rows:
        raise NotVisible(f"{gid} not found or not in your scope")
    all_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source_expr(src)}").fetchall()]
    masked, dropped = _visibility(role, "c360_customer", all_cols)
    row = {k: v for k, v in rows[0].items() if v is not None}
    if isinstance(row.get("source_keys"), list):
        row["source_keys"] = [_source_key(sk) for sk in row["source_keys"]]
    return C360View(**row, role=role, served_from="gold", masked_fields=masked, dropped_fields=dropped)


def _source_key(sk: dict) -> dict:
    return {"system": sk.get("system"), "source_key": sk.get("source_key"), "record_id": sk.get("record_id"),
            "match_confidence": sk.get("match_confidence"), "match_rule": sk.get("match_rule"),
            "linked_at": sk.get("linked_ts") or sk.get("linked_at")}


_RESTRICTION_FLAGS = {
    "cease": [("customers", "cease_communication_flag"), ("collections_cases", "cease_contact_flag")],
    "internal_do_not_call": [("customers", "internal_do_not_call_flag")],
    "insolvency_stay": [("customers", "bankruptcy_flag"), ("customers", "consumer_proposal_flag"),
                        ("collections_cases", "insolvency_hold_flag")],
    "deceased": [("customers", "deceased_flag"), ("collections_cases", "deceased_hold_flag")],
    "representative_only": [("customers", "credit_counselling_agency_flag"), ("customers", "legal_representative_flag"),
                            ("collections_cases", "third_party_rep_flag")],
    "dispute_hold": [("collections_cases", "dispute_flag")],
    "fraud_review": [("customers", "fraud_victim_flag")],
}
_CONSENTS = ["consent_call", "consent_call_mobile", "consent_autodialer", "consent_sms", "consent_email",
             "consent_push", "consent_letter", "voicemail_permitted", "contact_at_work_permitted"]


def _truthy(v) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() == "true")


def _c360_from_identity(gid: str, role: str, scope: dict | None) -> C360View:
    p = paths()
    con = connect()
    gs = _rows(con, f"SELECT * FROM read_parquet({qliteral(str(p['golden_summary']))}) WHERE golden_customer_id = ?",
               [gid])
    if not gs:
        raise NotVisible(f"{gid} not found")
    g = gs[0]
    xw = _rows(con, f"""SELECT system, source_key, record_id, match_prob, rule, is_anchor, linked_at
                        FROM read_parquet({qliteral(str(p['identity_crosswalk']))}) WHERE golden_customer_id = ?
                        ORDER BY is_anchor DESC, system""", [gid])
    crm_ids = list(g.get("crm_customer_ids") or [])

    out: dict[str, Any] = {
        "golden_customer_id": gid,
        "source_keys": [SourceKey(system=r["system"], source_key=r["source_key"], record_id=r["record_id"],
                                  match_confidence=r["match_prob"], match_rule=r["rule"], is_anchor=r["is_anchor"],
                                  linked_at=r["linked_at"]) for r in xw],
        "source_system_count": g.get("n_systems"),
        "crm_customer_ids": crm_ids,
        "min_match_confidence": g.get("min_match_confidence"),
        "match_status": "pending_review" if (g.get("n_open_steward_items") or 0) > 0 else
                        ("singleton" if (g.get("n_records") or 1) == 1 else "linked"),
        "national_id_conflict": g.get("national_id_conflict"),
        "open_steward_items": g.get("n_open_steward_items"),
    }
    lineage: dict[str, dict] = {}
    masked: list[str] = []
    dropped: list[str] = []
    in_scope = role not in ("agent", "team_lead")

    # CRM record (survivor = primary CRM id) through the role's secure view
    if crm_ids and _role_view(con, "customers", role, scope):
        primary = g.get("primary_crm_customer_id") or crm_ids[0]
        cust = _rows(con, f"SELECT * FROM customers WHERE crm_customer_id IN ({', '.join(map(qliteral, crm_ids))})")
        cust.sort(key=lambda r: r.get("crm_customer_id") != primary)
        if cust:
            in_scope = True
            c = cust[0]
            src_cols = [r[0] for r in con.execute(
                f"DESCRIBE SELECT * FROM {source_expr(_table_source('customers'))}").fetchall()]
            masked, dropped = _visibility(role, "customers", src_cols)
            name = " ".join(str(c[k]) for k in ("first_name", "middle_name", "last_name") if c.get(k))
            fields = {
                "full_name": name or None,
                "date_of_birth": c.get("date_of_birth"),
                "primary_phone_e164": c.get("primary_phone_e164"),
                "email": c.get("email"),
                "postal_code": c.get("postal_code"),
                "province_code": c.get("province_code"),
                "preferred_language": c.get("preferred_language"),
                "time_zone": c.get("time_zone"),
                "permitted_call_start_local": c.get("permitted_call_start_local"),
                "permitted_call_end_local": c.get("permitted_call_end_local"),
            }
            for k in _CONSENTS:  # most restrictive across the person's CRM records
                vals = [r.get(k) for r in cust if k in r]
                if vals:
                    fields[k] = all(_truthy(v) for v in vals)
            for k, v in fields.items():
                out[k] = None if v is None else (v if isinstance(v, bool) else str(v))
                lineage[k] = {"source_table": "customers", "source_column": k if k != "full_name" else
                              "first_name+middle_name+last_name", "source_key": c.get("crm_customer_id"),
                              "source_extract_ts": str(c.get("_extract_ts") or c.get("extract_ts") or "")}
            restrictions = {r for r, cols in _RESTRICTION_FLAGS.items()
                            for t, col in cols if t == "customers" and any(_truthy(x.get(col)) for x in cust)}
            out["contact_restrictions"] = sorted(restrictions)

    # open case (worst) through the role's secure view
    if crm_ids and _role_view(con, "collections_cases", role, scope):
        cols = con.sql("SELECT * FROM collections_cases LIMIT 0").columns
        cases = _rows(con, f"""SELECT * FROM collections_cases WHERE coll_customer_ref IN ({', '.join(map(qliteral, crm_ids))})
                               ORDER BY (case_status = 'open') DESC, TRY_CAST(current_dpd AS INT) DESC NULLS LAST""")
        open_cases = [r for r in cases if r.get("case_status") == "open"]
        out["open_case_count"] = len(open_cases)
        if open_cases:
            in_scope = True
            k = open_cases[0]
            bucket_col = "current_bucket_recomputed" if "current_bucket_recomputed" in cols else "current_bucket"
            case_fields = {
                "open_case_id": k.get("case_id"),
                "worst_dpd": int(k["current_dpd"]) if k.get("current_dpd") not in (None, "") else None,
                "worst_dpd_bucket": k.get(bucket_col),
                "total_overdue_cad": float(k["total_overdue"]) if k.get("total_overdue") not in (None, "") else None,
                "total_exposure_cad": float(k["total_exposure"]) if k.get("total_exposure") not in (None, "") else None,
                "hardship_flag": _truthy(k.get("hardship_flag")) if "hardship_flag" in k else None,
                "hardship_source": k.get("hardship_source"),
                "open_ptp_amount": k.get("current_ptp_amount"),
                "open_ptp_due_date": str(k["current_ptp_due_date"]) if k.get("current_ptp_due_date") else None,
                "last_rpc_ts": str(k["last_rpc_ts"]) if k.get("last_rpc_ts") else None,
                "contact_cap_7d": k.get("contact_cap_7d"),
                "contacts_last_7d": k.get("contacts_last_7d"),
                "primary_product": k.get("primary_product"),
                "queue": k.get("queue"),
                "assigned_agent_id": k.get("assigned_agent_id"),
            }
            for f, v in case_fields.items():
                if v is None and f not in out:
                    continue
                out[f] = v
                lineage[f] = {"source_table": "collections_cases", "source_column": {
                    "open_case_id": "case_id", "worst_dpd": "current_dpd", "worst_dpd_bucket": bucket_col,
                    "total_overdue_cad": "total_overdue", "total_exposure_cad": "total_exposure",
                    "open_ptp_amount": "current_ptp_amount", "open_ptp_due_date": "current_ptp_due_date"}.get(f, f),
                    "source_key": k.get("case_id"), "source_extract_ts": str(k.get("_extract_ts") or "")}
            case_restr = {r for r, cl in _RESTRICTION_FLAGS.items()
                          for t, col in cl if t == "collections_cases" and _truthy(k.get(col))}
            out["contact_restrictions"] = sorted(set(out.get("contact_restrictions", [])) | case_restr)
        if "hardship_reason" not in cols:
            dropped = sorted(set(dropped) | {"hardship_reason"})

    if not in_scope:
        raise NotVisible(f"{gid} is not in your queue")
    out["field_lineage"] = lineage
    out["dq_status"] = "identity_only"
    return C360View(**out, role=role, served_from="identity_fallback", masked_fields=masked, dropped_fields=dropped)


# --------------------------------------------------------------------------------------------- steward


def steward_queue(status: str = "open", reason: str | None = None, limit: int = 200,
                  role: str = "data_steward") -> pd.DataFrame:
    p = paths()
    if not p["steward_queue"].exists():
        raise DataNotReady("data/identity/steward_queue.parquet not built yet (make identity)")
    con = connect()
    con.execute(view_sql("steward_queue", str(p["steward_queue"]), role, con=con))
    where = []
    if reason:
        where.append(f"reason = {qliteral(reason)}")
    if status == "open" and p["steward_decisions"].exists():
        where.append(f"steward_item_id NOT IN (SELECT steward_item_id FROM "
                     f"read_parquet({qliteral(str(p['steward_decisions']))}))")
    sql = "SELECT * FROM steward_queue" + (" WHERE " + " AND ".join(where) if where else "")
    sql += " ORDER BY match_probability DESC, steward_item_id"
    return con.sql(sql + f" LIMIT {int(limit)}").df()


def steward_stats() -> dict:
    p = paths()
    if not p["steward_queue"].exists():
        return {}
    con = connect()
    q = qliteral(str(p["steward_queue"]))
    by_reason = dict(con.execute(f"SELECT reason, count(*) FROM read_parquet({q}) GROUP BY 1 ORDER BY 2 DESC").fetchall())
    decided = steward_decisions()
    return {"total": sum(by_reason.values()), "by_reason": by_reason, "decided": len(decided),
            "by_decision": decided["decision"].value_counts().to_dict() if len(decided) else {}}


def steward_decisions() -> pd.DataFrame:
    p = paths()["steward_decisions"]
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=list(StewardDecision.model_fields))


def record_steward_decision(item: StewardDecisionCreate) -> StewardDecision:
    """Append a steward label to data/identity/steward_decisions.parquet (atomic rewrite)."""
    p = paths()
    if not p["steward_queue"].exists():
        raise DataNotReady("steward queue not built")
    con = connect()
    rows = _rows(con, f"""SELECT record_id_l, record_id_r, golden_l, golden_r, match_probability, reason
                          FROM read_parquet({qliteral(str(p['steward_queue']))}) WHERE steward_item_id = ?""",
                 [item.steward_item_id])
    if not rows:
        raise NotVisible(f"steward item {item.steward_item_id} not found")
    dec = StewardDecision(**item.model_dump(), **rows[0])
    new = pd.DataFrame([dec.model_dump()])
    old = steward_decisions()
    df = pd.concat([old[old["steward_item_id"] != item.steward_item_id], new], ignore_index=True) if len(old) else new
    df["decided_at_utc"] = pd.to_datetime(df["decided_at_utc"], utc=True)
    out = p["steward_decisions"]
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".parquet.tmp")
    os.close(fd)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return dec


# --------------------------------------------------------------------------------------------- misc


def dq_summary(limit: int = 20) -> pd.DataFrame | None:
    p = paths()["dq_issues"]
    if not p.exists():
        return None
    return pd.read_parquet(p).head(limit)


def freshness() -> dict:
    """Latest build time per layer (file mtime) and the as-of date."""
    out = {"as_of_date": AS_OF_DATE.isoformat()}
    for k, p in paths().items():
        if p.exists():
            out[k] = datetime.fromtimestamp(p.stat().st_mtime, tz=UTC).isoformat(timespec="seconds")
    return out
