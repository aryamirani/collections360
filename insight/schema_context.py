"""Compact schema context for the NL->SQL prompt.

Built from schema.json (column types + descriptions), the data dictionary (grain, sensitivity),
the catalog's actual view columns (incl. our derived columns) and value hints (distinct values
of low-cardinality text columns, computed once and cached in data/cache/insight/value_hints.json).
Blocked columns (Direct PII / protected / proxies) are left out, so the model never sees them.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from insight import config
from insight.catalog import get_catalog, load_schema, qident, table_names
from insight.governance import blocked_columns

DERIVED_DOCS = {
    ("contact_history", "channel"): "Channel, unified = coalesce(channel_v2, channel) (upstream renamed it 26-Sep-2026)",
    ("contact_history", "channel_v2"): "Same unified channel value as `channel`",
    ("contact_history", "channel_raw"): "Original channel column before unification (null for most rows from 26-Sep)",
    ("account_monthly_snapshot", "month_end"): "Month-end DATE parsed from month_end_date (ISO, dd/mm/yyyy, yyyymmdd; "
    "the certified treatment) - use this",
    ("account_monthly_snapshot", "month_end_any"): "Month-end DATE that also parses mm/dd/yyyy rows (~3% of rows, NULL in "
    "month_end); use only if asked to include every row",
    ("account_monthly_snapshot", "month_end_date"): "Raw month-end text in mixed formats (%Y-%m-%d, %d/%m/%Y, %Y%m%d); prefer month_end",
    ("collections_cases", "is_open"): "outcome IS NULL (case still open)",
    ("collections_cases", "current_bucket_derived"): "Bucket recomputed from current_dpd (recorded current_bucket disagrees in ~4%)",
    ("card_accounts", "dpd_bucket_derived"): "Bucket recomputed from dpd",
    ("loan_accounts", "dpd_bucket_derived"): "Bucket recomputed from dpd",
    ("account_monthly_snapshot", "dpd_bucket_derived"): "Bucket recomputed from dpd",
    ("deposit_accounts", "overdraft_dpd_bucket_derived"): "Bucket recomputed from overdraft_dpd",
}

GRAIN = {
    "customers": "CRM record (a person may have 2 records)", "card_accounts": "card account (latest snapshot_date)",
    "loan_accounts": "loan (latest snapshot_date)", "deposit_accounts": "deposit account (latest snapshot_date)",
    "collections_cases": "case", "contact_history": "contact attempt or system event", "promises_to_pay": "promise",
    "agent_notes": "note", "call_transcripts": "transcript", "voice_samples": "recording",
    "external": "bureau pull (latest per customer)", "loan_instalments": "loan instalment",
    "transactions": "transaction", "card_statements": "card statement", "account_monthly_snapshot": "account per quarter month-end",
    "bureau_history": "subject per semi-annual pull", "salary_credit_history": "deposit account per month",
    "model_scores": "score", "offers": "offer", "metric_definitions": "metric", "reference_documents": "document",
    "hardship_programs": "program version", "qa_checklist": "checklist item", "agents": "agent",
    "case_assignment_history": "assignment", "agent_shifts": "agent shift", "channel_capacity": "date x channel x time band",
    "ops_events": "event", "geo_reference": "FSA", "code_lookups": "code",
}

_SKIP_HINT = re.compile(r"(_id|_ref|_ts|_hash|_date|_text|_raw|_path|_name|_number|^batch_id|record_hash|file_name|"
                        r"_utc|description|_json|_list|ids|path|text)$", re.IGNORECASE)
_SERIES = re.compile(r"^(.+?)_m(\d{2})$")
HINT_FILE = config.CACHE / "value_hints.json"
MAX_DISTINCT = 30


def _compute_hints(tables: list[str]) -> dict[str, dict[str, list[str]]]:
    cat = get_catalog()
    blocked = blocked_columns()
    out: dict[str, dict[str, list[str]]] = {}
    for t in tables:
        cur = cat.cursor()
        try:
            desc = cur.execute(f"DESCRIBE {qident(t)}").fetchall()
            cands = [r[0] for r in desc if r[1] == "VARCHAR" and r[0] not in blocked and not _SKIP_HINT.search(r[0])]
            cands = [c for c in cands if not _SERIES.match(c)]
            if not cands:
                continue
            exprs = ", ".join(f"approx_count_distinct({qident(c)})" for c in cands)
            counts = cur.execute(f"SELECT {exprs} FROM {qident(t)}").fetchone()
            for c, n in zip(cands, counts):
                if n is None or n > MAX_DISTINCT * 1.3:
                    continue
                rows = cur.execute(
                    f"SELECT {qident(c)}, count(*) FROM {qident(t)} WHERE {qident(c)} IS NOT NULL "
                    f"GROUP BY 1 ORDER BY 2 DESC LIMIT {MAX_DISTINCT + 1}"
                ).fetchall()
                if 0 < len(rows) <= MAX_DISTINCT:
                    out.setdefault(t, {})[c] = [str(r[0]) for r in rows]
        except Exception:
            continue
        finally:
            cur.close()
    return out


@lru_cache(maxsize=1)
def value_hints() -> dict[str, dict[str, list[str]]]:
    if HINT_FILE.exists():
        try:
            return json.loads(HINT_FILE.read_text())
        except json.JSONDecodeError:
            pass
    hints = _compute_hints(table_names())
    try:
        HINT_FILE.parent.mkdir(parents=True, exist_ok=True)
        HINT_FILE.write_text(json.dumps(hints, indent=0))
    except OSError:
        pass
    return hints


def _desc_map(table: str) -> dict[str, tuple[str, str]]:
    out = {}
    for c in load_schema()[table]["columns"]:
        out[c["name"]] = (c.get("physical_type") or str(c.get("type", "")).upper(), c.get("description") or "")
    return out


def table_block(table: str, with_hints: bool = True, blocked: set | dict | None = None) -> str:
    cat = get_catalog()
    schema = load_schema()[table]
    blocked = blocked_columns() if blocked is None else blocked
    descs = _desc_map(table)
    cols = cat.columns.get(table) or list(descs)
    hints = value_hints().get(table, {}) if with_hints else {}
    lines = [f"### {table} — {schema.get('description', '')} Grain: one row per {GRAIN.get(table, '?')}; "
             f"~{schema.get('rows', 0):,} rows."]
    seen_series: set[str] = set()
    for c in cols:
        if c in blocked or c in ("src_system", "batch_id", "extract_ts", "src_file_name", "record_hash",
                                 "_ingest_batch_id", "_record_hash", "_extract_ts", "_source_file", "_source_row",
                                 "cdc_operation", "file_received_ts"):
            continue
        m = _SERIES.match(c)
        typ, desc = descs.get(c, ("", ""))
        if (table, c) in DERIVED_DOCS:
            desc = DERIVED_DOCS[(table, c)]
            typ = typ or ("DATE" if c == "month_end" else "BOOLEAN" if c == "is_open" else "VARCHAR")
        if m:
            base = m.group(1)
            if base in seen_series:
                continue
            seen_series.add(base)
            n = sum(1 for x in cols if _SERIES.match(x) and _SERIES.match(x).group(1) == base)
            d = re.sub(r"-?\s*1\b|\b1 month\(s\)", "-k", desc) if desc else ""
            lines.append(f"- {base}_m01..{base}_m{n:02d} {typ}: {d} (m01 = 1 month before snapshot)")
            continue
        h = hints.get(c)
        hint = f" values: {', '.join(h)}" if h else ""
        lines.append(f"- {c} {typ}: {desc}{hint}")
    return "\n".join(lines)


RELATIONSHIPS = """Join keys:
- contact_history.case_id, promises_to_pay.case_id, agent_notes.case_id, call_transcripts.case_id, offers.case_id,
  case_assignment_history.case_id, model_scores.case_id -> collections_cases.case_id
- collections_cases.assigned_agent_id, contact_history.agent_id, promises_to_pay.agent_id (NULL = self-serve),
  offers.agent_id, case_assignment_history.agent_id, agent_shifts.agent_id, call_transcripts.agent_id -> agents.agent_id
- contact_history.ptp_id / promises_to_pay.contact_id link contacts and promises; contact_history.transcript_id -> call_transcripts
- collections_cases.coll_customer_ref = customers.crm_customer_id; contact_history/promises_to_pay/agent_notes/
  account_monthly_snapshot/model_scores.crm_customer_id -> customers.crm_customer_id
- collections_cases.primary_account_id = card_accounts.card_account_id or loan_accounts.loan_id;
  account_monthly_snapshot.account_id = card_account_id / loan_id / deposit_account_id
- offers.program_id -> hardship_programs.program_id; channel_capacity.ops_event_id -> ops_events.event_id
- card/loan/deposit accounts use their own system customer refs (src_customer_ref): no direct key to CRM."""


def _identity_block(access) -> str:
    from insight.catalog import identity_tables

    cat = get_catalog()
    lines = []
    for t in identity_tables(access):
        lines.append(f"### {t} (Layer 1 identity output; identifier value columns are not exposed)")
        lines += [f"- {c}" for c in cat.identity[t]]
    return "\n".join(lines)


@lru_cache(maxsize=8)
def full_schema_text(role: str | None = None) -> str:
    """Schema text for the SQL prompt. With `role`, columns the role may not query are omitted and the
    table list follows its roles.yaml allow-list (data_steward also gets the identity views)."""
    access = blocked = None
    if role:
        from insight import roles

        access = roles.for_role(role)
        blocked = set(roles.blocked_for(role))
    parts = [RELATIONSHIPS, ""]
    order = ["collections_cases", "contact_history", "promises_to_pay", "agents", "case_assignment_history",
             "card_accounts", "loan_accounts", "deposit_accounts", "account_monthly_snapshot", "offers",
             "hardship_programs", "model_scores", "card_statements", "loan_instalments", "transactions",
             "bureau_history", "salary_credit_history", "external", "customers", "call_transcripts", "agent_notes",
             "agent_shifts", "channel_capacity", "ops_events", "code_lookups", "geo_reference", "qa_checklist",
             "reference_documents", "metric_definitions", "voice_samples"]
    for t in order + [t for t in table_names() if t not in order]:
        if t in table_names() and (access is None or access.table_allowed(t)):
            parts.append(table_block(t, blocked=blocked))
            parts.append("")
    if access is not None and access.tables != "*":
        parts.append(_identity_block(access))
    return "\n".join(parts)


if __name__ == "__main__":
    txt = full_schema_text()
    print(txt[:3000])
    print(f"... {len(txt):,} chars (~{len(txt) // 4:,} tokens)")
