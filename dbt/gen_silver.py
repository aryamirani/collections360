"""Generate the silver dbt models from schema/schema.json plus the per-table rules below.

    uv run python dbt/gen_silver.py        # rewrites models/{staging,silver,quarantine}/ and the YAML files

Why generated: 31 tables / 1,417 columns. The generic part (casting every column to its declared type) is
mechanical; the table-specific DQ rules live in SPECS below, in one reviewable place. The generated .sql files
are committed so the dbt project runs without this script.

Model layout per table <t>:
  staging/stg_<t>.sql      view: typed columns + derived columns + dq_flags + _dup_rank + _quarantine_reason
  silver/<t>.sql           external Parquet data/silver/<t>.parquet: rows with no quarantine reason
  quarantine/q_<t>.sql     external Parquet data/quarantine/<t>.parquet: removed rows + quarantine_reason
                           (only for tables that have dedupe / reject rules)
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCHEMA = json.loads((REPO / "maple_data/maple_collections_release/schema/schema.json").read_text())

META = ["_ingest_batch_id", "_record_hash", "_extract_ts", "_source_file"]
SNAP = "{{ c360_snapshot_date() }}"
BUCKETS = ["current", "1-30", "31-60", "61-90", "91-120", "121-150", "151-180", "180+"]

PK = {
    "customers": ["crm_customer_id"],
    "card_accounts": ["card_account_id", "snapshot_date"],
    "loan_accounts": ["loan_id", "snapshot_date"],
    "deposit_accounts": ["deposit_account_id", "snapshot_date"],
    "collections_cases": ["case_id"],
    "contact_history": ["contact_id"],
    "promises_to_pay": ["ptp_id"],
    "agent_notes": ["note_id"],
    "call_transcripts": ["transcript_id"],
    "voice_samples": ["voice_sample_id"],
    "external": ["bureau_request_id"],
    "loan_instalments": ["loan_id", "instalment_no"],
    "transactions": ["txn_id"],
    "card_statements": ["card_account_id", "statement_date"],
    "account_monthly_snapshot": ["account_id", "month_end_date"],
    "bureau_history": ["bank_subject_ref", "pull_date"],
    "salary_credit_history": ["deposit_account_id", "credit_month"],
    "model_scores": ["score_id"],
    "offers": ["offer_id"],
    "metric_definitions": ["metric_id"],
    "benchmark_questions": ["question_id"],
    "reference_documents": ["doc_id"],
    "hardship_programs": ["program_id", "version"],
    "qa_checklist": ["item_no"],
    "agents": ["agent_id"],
    "case_assignment_history": ["assignment_id"],
    "agent_shifts": ["shift_id"],
    "channel_capacity": ["date", "channel", "time_band"],
    "ops_events": ["event_id"],
    "geo_reference": ["fsa"],
    "code_lookups": ["code_type", "code"],
}


def bucket_rules(dpd: str, bucket: str, prefix: str = "", flag_missing: bool = True) -> dict:
    """Recompute the bucket from DPD; keep the source bucket untouched; flag disagreements."""
    p = prefix
    flags = [(f"{p}bucket_mismatch", f"{dpd} IS NOT NULL AND {{{{ c360_dpd_bucket('{dpd}') }}}} <> {bucket}")]
    if flag_missing:
        flags.append((f"{p}dpd_missing", f"{dpd} IS NULL"))
    return {
        "flags": flags,
        "extra": [
            f"coalesce({{{{ c360_dpd_bucket('{dpd}') }}}}, {bucket}) AS {bucket}_recomputed",
            f"coalesce({dpd} IS NOT NULL AND {{{{ c360_dpd_bucket('{dpd}') }}}} <> {bucket}, false) AS {p}bucket_mismatch_flag",
            f"{dpd} IS NULL AS {p}dpd_missing_flag",
        ],
    }


def merge(*parts: dict) -> dict:
    out: dict = {}
    for p in parts:
        for k, v in p.items():
            if isinstance(v, list):
                out.setdefault(k, []).extend(v)
            elif isinstance(v, dict):
                out.setdefault(k, {}).update(v)
            else:
                out[k] = v
    return out


_H3, _H6, _H12, _S12 = (f"try_cast({c} AS BIGINT)" for c in
                        ("inquiries_hard_3m", "inquiries_hard_6m", "inquiries_hard_12m", "inquiries_soft_12m"))
SHIFT = f"(({_H3} > {_H6} OR {_H6} > {_H12}) AND {_H6} <= {_H12} AND {_H12} <= {_S12})"


def not_in(col: str, table: str, key: str) -> str:
    return f"{col} IS NOT NULL AND {col} NOT IN (SELECT {key} FROM {{{{ bronze('{table}') }}}} WHERE {key} IS NOT NULL)"


# --------------------------------------------------------------------------------------------------------------
# Table rules. Keys:
#   override  {col: sql}        replaces the generic cast (sql reads the bronze/raw column)
#   keep_raw  [col]             also emit the untouched bronze value as <col>_raw
#   rename    {col: new}        emit the (cast) source column under a new name
#   extra     [sql AS name]     derived columns, computed from the typed columns
#   null_if   [(col, cond, flag)]  out-of-range: value set to NULL and `flag` added to dq_flags
#   flags     [(flag, cond)]    row-level issue codes collected into dq_flags (VARCHAR[])
#   dedupe    {partition, order, reason, dup_of}  keep row_number() = 1, others -> quarantine
#   content_dedupe {exclude, order, reason, key}  dedupe on a hash of every column except `exclude`
#   reject    [(reason, cond)]  rows sent to quarantine
# --------------------------------------------------------------------------------------------------------------
SPECS: dict[str, dict] = {
    "customers": {
        "flags": [
            ("soft_deleted", "is_deleted"),
            ("duplicate_of_hint", "duplicate_of_crm_id IS NOT NULL"),
            ("name_untrimmed", "first_name <> trim(first_name) OR last_name <> trim(last_name)"),
            ("dob_missing", "date_of_birth IS NULL"),
            (
                "dob_raw_day_month_ambiguous",
                "regexp_full_match(dob_raw, '\\d{2}/\\d{2}/\\d{4}') AND split_part(dob_raw, '/', 1) <> split_part(dob_raw, '/', 2) "
                "AND try_cast(split_part(dob_raw, '/', 1) AS INT) <= 12 AND try_cast(split_part(dob_raw, '/', 2) AS INT) <= 12",
            ),
        ],
    },
    "card_accounts": merge(
        bucket_rules("dpd", "dpd_bucket"),
        {
            "flags": [
                ("negative_utilisation", "utilisation < 0"),
                ("future_limit_change_date", f"limit_change_date > {SNAP}"),
            ]
        },
    ),
    "loan_accounts": merge(
        bucket_rules("dpd", "dpd_bucket"),
        {"flags": [("pad_account_missing", "pad_enrolled AND pad_source_account IS NULL")]},
    ),
    "deposit_accounts": merge(
        bucket_rules("overdraft_dpd", "overdraft_dpd_bucket", prefix="overdraft_", flag_missing=False),  # null = no overdraft
        {
            "override": {
                "src_customer_ref": "CASE WHEN regexp_full_match(src_customer_ref, '[0-9]{1,9}') "
                "THEN lpad(src_customer_ref, 10, '0') ELSE src_customer_ref END",
            },
            "keep_raw": ["src_customer_ref"],
            "flags": [("cif_leading_zeros_restored", "src_customer_ref <> src_customer_ref_raw")],
        },
    ),
    "collections_cases": merge(
        bucket_rules("current_dpd", "current_bucket"),
        {
            "override": {"account_ids": "{{ c360_json_array('account_ids') }}"},
            "keep_raw": ["account_ids"],
            "extra": ["outcome IS NULL AS is_open"],
            "null_if": [
                ("dispute_date", f"dispute_date > {SNAP}", "future_dispute_date"),
                ("complaint_date", f"complaint_date > {SNAP}", "future_complaint_date"),
            ],
            "flags": [
                ("account_ids_not_json_array", "account_ids_raw IS NOT NULL AND left(trim(account_ids_raw), 1) <> '['"),
                ("orphan_customer_ref", not_in("coll_customer_ref", "customers", "crm_customer_id")),
            ],
        },
    ),
    "contact_history": {
        "rename": {"channel": "channel_src"},
        "extra": [
            "coalesce(channel_v2, channel_src) AS channel",
            "channel_v2 IS NOT NULL AS channel_v2_flag",
        ],
        "flags": [
            ("channel_moved_to_channel_v2", "channel_v2 IS NOT NULL AND channel_src IS NULL"),
            ("orphan_case_id", not_in("case_id", "collections_cases", "case_id")),
            ("orphan_crm_customer_id", not_in("crm_customer_id", "customers", "crm_customer_id")),
            ("missing_crm_customer_id", "crm_customer_id IS NULL"),
            ("contact_before_case_open", "days_since_case_open_at_contact < 0"),
            ("negative_minutes_since_prev_contact", "minutes_since_prev_contact < 0"),
        ],
        "content_dedupe": {
            "exclude": ["contact_id", "record_hash"],
            "order": "try_cast(substr(contact_id, 4) AS BIGINT), contact_id",
            "key": "contact_id",
            "reason": "duplicate_rekeyed: identical to a lower contact_id in every field except contact_id/record_hash",
        },
    },
    "promises_to_pay": {
        "flags": [
            ("orphan_crm_customer_id", not_in("crm_customer_id", "customers", "crm_customer_id")),
            (
                "open_past_grace",
                f"ptp_status = 'open' AND ptp_due_date + CAST(coalesce(grace_days, 0) AS INTEGER) < {SNAP}",
            ),
            ("non_positive_amount", "ptp_amount <= 0"),
        ],
    },
    "account_monthly_snapshot": merge(
        bucket_rules("dpd", "dpd_bucket"),
        {
            "override": {"month_end_date": "{{ c360_date('month_end_date') }}"},
            "keep_raw": ["month_end_date"],
            "extra": ["{{ c360_date_format('month_end_date_raw') }} AS month_end_date_format"],
            "flags": [
                ("month_end_date_non_iso", "NOT regexp_full_match(month_end_date_raw, '\\d{4}-\\d{2}-\\d{2}')"),
                ("orphan_crm_customer_id", not_in("crm_customer_id", "customers", "crm_customer_id")),
            ],
            "reject": [("month_end_date_unparseable", "month_end_date IS NULL")],
        },
    ),
    "external": {
        # DFI-0812: a fixed-width conversion shifted the four inquiry counts one column to the right for ~10k rows
        # (soft_12m landed in hard_3m). Detected by non-monotone hard counts whose rotation is monotone; rotated back.
        "override": {
            "inquiries_hard_3m": f"CASE WHEN {SHIFT} THEN try_cast(inquiries_hard_6m AS BIGINT) ELSE try_cast(inquiries_hard_3m AS BIGINT) END",
            "inquiries_hard_6m": f"CASE WHEN {SHIFT} THEN try_cast(inquiries_hard_12m AS BIGINT) ELSE try_cast(inquiries_hard_6m AS BIGINT) END",
            "inquiries_hard_12m": f"CASE WHEN {SHIFT} THEN try_cast(inquiries_soft_12m AS BIGINT) ELSE try_cast(inquiries_hard_12m AS BIGINT) END",
            "inquiries_soft_12m": f"CASE WHEN {SHIFT} THEN try_cast(inquiries_hard_3m AS BIGINT) ELSE try_cast(inquiries_soft_12m AS BIGINT) END",
        },
        "keep_raw": ["inquiries_hard_3m"],
        "null_if": [
            ("risk_score", "risk_score NOT BETWEEN 300 AND 900", "risk_score_out_of_range"),
            ("risk_score_prev_3m", "risk_score_prev_3m NOT BETWEEN 300 AND 900", "risk_score_prev_3m_out_of_range"),
            ("bankruptcy_score", "bankruptcy_score NOT BETWEEN 1 AND 999", "bankruptcy_score_out_of_range"),
        ],
        "flags": [
            ("file_since_after_pull", "file_since_date > pull_date"),
            ("hit_without_score", "hit_status = 'hit' AND risk_score IS NULL"),
            ("inquiry_columns_shifted_repaired", "CAST(inquiries_hard_3m AS VARCHAR) IS DISTINCT FROM inquiries_hard_3m_raw"),
        ],
    },
    "bureau_history": {
        "null_if": [
            ("risk_score", "risk_score NOT BETWEEN 300 AND 900", "risk_score_out_of_range"),
            ("revolving_utilisation", "revolving_utilisation < 0", "negative_revolving_utilisation"),
        ],
        "flags": [("revolving_utilisation_over_1", "revolving_utilisation > 1")],
    },
    "model_scores": {
        "flags": [("model_uses_protected_attributes", "uses_protected_attributes")],
    },
    "hardship_programs": {
        "extra": [
            f"(effective_from <= {SNAP} AND (effective_to IS NULL OR effective_to >= {SNAP})) AS is_current_version",
        ],
    },
    "reference_documents": {
        "extra": ["superseded_by IS NULL AS is_current_version"],
    },
    "agent_notes": {
        "flags": [("note_text_missing", "note_text IS NULL")],
    },
}


# --------------------------------------------------------------------------------------------------------------
def generic_cast(col: str, typ: str, is_csv: bool) -> str:
    q = f'"{col}"'
    if not is_csv:
        return q
    if typ == "int":
        return f"{{{{ c360_int('{q}') }}}}"
    if typ.startswith("decimal"):
        return f"{{{{ c360_dbl('{q}') }}}}"
    if typ == "boolean":
        return f"{{{{ c360_bool('{q}') }}}}"
    if typ == "date":
        return f"{{{{ c360_date('{q}') }}}}"
    if typ == "timestamp":
        return f"{{{{ c360_ts('{q}') }}}}"
    return q


def staging_sql(t: str, meta: dict, spec: dict) -> tuple[str, list[str]]:
    is_csv = meta["format"] == "csv"
    cols = meta["columns"]
    override, keep_raw, rename = spec.get("override", {}), spec.get("keep_raw", []), spec.get("rename", {})
    lines = []
    for c in cols:
        n, typ = c["name"], c["type"]
        expr = override.get(n) or generic_cast(n, typ, is_csv)
        lines.append(f"{expr} AS \"{rename.get(n, n)}\"")
        if n in keep_raw:
            lines.append(f'"{n}" AS "{n}_raw"')
    internal = []
    cd = spec.get("content_dedupe")
    if cd:
        hcols = [c["name"] for c in cols if c["name"] not in cd["exclude"]]
        h = "md5(concat_ws(chr(31), " + ", ".join(f"coalesce(CAST(\"{x}\" AS VARCHAR), chr(0))" for x in hcols) + "))"
        lines.append(f"{h} AS _content_hash")
        internal.append("_content_hash")
    lines += META
    typed = ",\n        ".join(lines)

    # enriched: out-of-range nulling + derived columns + dq_flags (all computed from the typed values)
    null_if = spec.get("null_if", [])
    replace = ""
    if null_if:
        replace = " REPLACE (" + ", ".join(f"CASE WHEN {cond} THEN NULL ELSE {col} END AS {col}" for col, cond, _ in null_if) + ")"
    flags = [(f, c) for f, c in spec.get("flags", [])] + [(flag, cond) for _, cond, flag in null_if]
    if flags:
        items = ",\n            ".join(f"CASE WHEN coalesce(({cond}), false) THEN '{f}' END" for f, cond in flags)
        flag_sql = f"list_filter([\n            {items}\n        ], x -> x IS NOT NULL) AS dq_flags"
    else:
        flag_sql = "CAST([] AS VARCHAR[]) AS dq_flags"
    extras = spec.get("extra", [])
    enriched_cols = ",\n        ".join([f"*{replace}"] + extras + [flag_sql])

    # ranking / quarantine
    dd = spec.get("dedupe")
    if cd:
        rank = (f"row_number() OVER (PARTITION BY _content_hash ORDER BY {cd['order']}) AS _dup_rank,\n"
                f"        first_value({cd['key']}) OVER (PARTITION BY _content_hash ORDER BY {cd['order']}) AS _duplicate_of")
        dup_reason = cd["reason"]
        internal += ["_dup_rank", "_duplicate_of"]
    elif dd:
        rank = (f"row_number() OVER (PARTITION BY {', '.join(dd['partition'])} ORDER BY {dd['order']}) AS _dup_rank,\n"
                f"        first_value({dd['key']}) OVER (PARTITION BY {', '.join(dd['partition'])} ORDER BY {dd['order']}) AS _duplicate_of")
        dup_reason = dd["reason"]
        internal += ["_dup_rank", "_duplicate_of"]
    else:
        rank = "1 AS _dup_rank,\n        CAST(NULL AS VARCHAR) AS _duplicate_of"
        dup_reason = None
        internal += ["_dup_rank", "_duplicate_of"]
    whens = []
    if dup_reason:
        whens.append(f"WHEN _dup_rank > 1 THEN '{dup_reason}'")
    for reason, cond in spec.get("reject", []):
        whens.append(f"WHEN {cond} THEN '{reason}'")
    qr = ("CASE\n            " + "\n            ".join(whens) + "\n        END") if whens else "CAST(NULL AS VARCHAR)"
    internal.append("_quarantine_reason")

    sql = f"""-- generated by dbt/gen_silver.py from schema.json + SPECS['{t}']; edit the generator, not this file
with src as (
    select * from {{{{ bronze('{t}') }}}}
),

typed as (
    select
        {typed}
    from src
),

enriched as (
    select
        {enriched_cols}
    from typed
),

ranked as (
    select
        *,
        {rank}
    from enriched
)

select
    *,
    {qr} AS _quarantine_reason
from ranked
"""
    return sql, internal


def main() -> None:
    sources = {"version": 2, "sources": [{
        "name": "bronze",
        "description": "Bronze Parquet landed by ingest/bronze.py (all CSV columns VARCHAR).",
        "meta": {"external_location": "read_parquet('{{ var(\"bronze_root\") }}/{name}/**/*.parquet', "
                                      "hive_partitioning=true, union_by_name=true)"},
        "tables": [{"name": t} for t in SCHEMA],
    }]}
    sources["sources"].append({
        "name": "identity",
        "description": "Identity resolution outputs (identity/, docs/handoff/layer1_identity.md).",
        "meta": {"external_location": "read_parquet('{{ var(\"identity_root\") }}/{name}.parquet')"},
        "tables": [{"name": t} for t in ("identity_crosswalk", "account_crosswalk", "golden_summary", "steward_queue",
                                          "relationships", "party_records")],
    })
    sources["sources"].append({
        "name": "features",
        "description": "Layer 3 outputs (docs/handoff/layer3_features.md). text_insights = one row per agent note or call "
                       "transcript with the extracted hardship / cease / dispute / promise facts. Built by "
                       "`uv run python -m features.build` AFTER Layer 1 silver and identity, so it must exist before the "
                       "gold build.",
        "meta": {"external_location": "read_parquet('{{ var(\"features_root\", \"data/features\") }}/{name}.parquet')"},
        "tables": [{"name": "text_insights"}],
    })
    (HERE / "models" / "sources.yml").write_text(yaml.safe_dump(sources, sort_keys=False, width=200))
    write_protected_macro()

    silver_yml = {"version": 2, "models": []}
    quarantine_tables = []
    for t, meta in SCHEMA.items():
        spec = SPECS.get(t, {})
        sql, internal = staging_sql(t, meta, spec)
        (HERE / "models" / "staging" / f"stg_{t}.sql").write_text(sql)
        excl = ", ".join(internal)
        (HERE / "models" / "silver" / f"{t}.sql").write_text(
            f"-- generated by dbt/gen_silver.py\n{{{{ config(location=silver_location('{t}')) }}}}\n\n"
            f"select * exclude ({excl})\nfrom {{{{ ref('stg_{t}') }}}}\nwhere _quarantine_reason is null\n"
        )
        has_q = bool(spec.get("dedupe") or spec.get("content_dedupe") or spec.get("reject"))
        if has_q:
            quarantine_tables.append(t)
            (HERE / "models" / "quarantine" / f"q_{t}.sql").write_text(
                f"-- generated by dbt/gen_silver.py\n{{{{ config(location=quarantine_location('{t}')) }}}}\n\n"
                f"select\n    _quarantine_reason AS quarantine_reason,\n    _duplicate_of AS duplicate_of_key,\n"
                f"    * exclude ({excl})\nfrom {{{{ ref('stg_{t}') }}}}\nwhere _quarantine_reason is not null\n"
            )
        silver_yml["models"].append(model_tests(t, meta, spec))
    (HERE / "models" / "silver" / "_silver.yml").write_text(yaml.safe_dump(silver_yml, sort_keys=False, width=200))
    print(f"generated {len(SCHEMA)} staging + silver models, {len(quarantine_tables)} quarantine models: {quarantine_tables}")


def write_protected_macro() -> None:
    """dbt macro protected_columns(): {table: [columns tagged Protected attribute or proxy]} from the governance tags."""
    tags_path = REPO / "governance" / "column_tags.yaml"
    out: dict[str, list[str]] = {}
    if tags_path.exists():
        tags = yaml.safe_load(tags_path.read_text())["columns"]
        for t, cols in tags.items():
            names = sorted(c for c, m in cols.items() if m.get("tag") == "Protected attribute" or m.get("proxy"))
            if names:
                out[t] = names
    (HERE / "macros" / "protected_columns.sql").write_text(
        "{# generated by dbt/gen_silver.py from governance/column_tags.yaml (Protected attribute or proxy) #}\n"
        "{% macro protected_columns() %}\n{{ return(" + json.dumps(out) + ") }}\n{% endmacro %}\n"
    )


# --------------------------------------------------------------------------------------------------------------
REL = [  # (table, column, to_table, to_column)
    ("contact_history", "case_id", "collections_cases", "case_id"),
    ("contact_history", "crm_customer_id", "customers", "crm_customer_id"),
    ("contact_history", "agent_id", "agents", "agent_id"),
    ("promises_to_pay", "case_id", "collections_cases", "case_id"),
    ("promises_to_pay", "crm_customer_id", "customers", "crm_customer_id"),
    ("promises_to_pay", "contact_id", "contact_history", "contact_id"),
    ("agent_notes", "case_id", "collections_cases", "case_id"),
    ("agent_notes", "contact_id", "contact_history", "contact_id"),
    ("collections_cases", "coll_customer_ref", "customers", "crm_customer_id"),
    ("collections_cases", "assigned_agent_id", "agents", "agent_id"),
    ("collections_cases", "current_ptp_id", "promises_to_pay", "ptp_id"),
    ("call_transcripts", "contact_id", "contact_history", "contact_id"),
    ("offers", "case_id", "collections_cases", "case_id"),
    ("offers", "program_id", "hardship_programs", "program_id"),
    ("case_assignment_history", "case_id", "collections_cases", "case_id"),
    ("model_scores", "case_id", "collections_cases", "case_id"),
    ("account_monthly_snapshot", "crm_customer_id", "customers", "crm_customer_id"),
    ("salary_credit_history", "crm_customer_id", "customers", "crm_customer_id"),
    ("agent_shifts", "agent_id", "agents", "agent_id"),
]

ACCEPTED = {  # (table, column): values
    ("collections_cases", "current_bucket"): BUCKETS,
    ("collections_cases", "current_bucket_recomputed"): BUCKETS,
    ("collections_cases", "case_status"): ["open", "cured", "closed_paid", "settled", "charged_off", "insolvency_hold",
                                           "legal", "placed_agency"],
    ("card_accounts", "dpd_bucket_recomputed"): BUCKETS,
    ("loan_accounts", "dpd_bucket_recomputed"): BUCKETS,
    ("account_monthly_snapshot", "dpd_bucket_recomputed"): BUCKETS,
    ("account_monthly_snapshot", "month_end_date_format"): ["YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY", "YYYYMMDD"],
    ("contact_history", "channel"): ["call", "sms", "email", "letter", "push", "ivr", "chat", "system"],
    ("contact_history", "direction"): ["inbound", "outbound", "internal"],
    ("promises_to_pay", "ptp_status"): ["open", "kept", "partially_kept", "broken", "cancelled"],
}

EXPRESSIONS = {  # table: [(name, expression)] -> expression_true tests (rows where false are counted)
    "collections_cases": [("bucket_matches_dpd", "not bucket_mismatch_flag"), ("current_dpd_non_negative", "current_dpd >= 0")],
    "card_accounts": [("bucket_matches_dpd", "not bucket_mismatch_flag"), ("dpd_present", "dpd is not null")],
    "loan_accounts": [("bucket_matches_dpd", "not bucket_mismatch_flag"), ("dpd_present", "dpd is not null")],
    "account_monthly_snapshot": [("bucket_matches_dpd", "not bucket_mismatch_flag"), ("dpd_present", "dpd is not null"),
                                 ("month_end_date_iso_in_source", "month_end_date_format = 'YYYY-MM-DD'")],
    "contact_history": [("contact_ts_utc_present", "contact_ts_utc is not null")],
    "promises_to_pay": [("ptp_amount_positive", "ptp_amount > 0")],
    "external": [("risk_score_in_range", "risk_score between 300 and 900")],
    "bureau_history": [("risk_score_in_range", "risk_score between 300 and 850")],
    "model_scores": [("no_protected_attributes", "not uses_protected_attributes")],
}


def model_tests(t: str, meta: dict, spec: dict) -> dict:
    pk = PK[t]
    m: dict = {"name": t, "description": meta.get("description", ""), "columns": []}
    tests: list = []
    cols: dict[str, list] = {}
    if len(pk) == 1:
        cols.setdefault(pk[0], []).extend(["unique", "not_null"])
    else:
        tests.append({"unique_combination": {"arguments": {"columns": pk}}})
        for k in pk:
            cols.setdefault(k, []).append("not_null")
    for (tt, c), vals in ACCEPTED.items():
        if tt == t:
            cols.setdefault(c, []).append({"accepted_values": {"arguments": {"values": vals}}})
    for tt, c, to, tc in REL:
        if tt == t:
            cols.setdefault(c, []).append({"relationships": {"arguments": {"to": f"ref('{to}')", "field": tc}}})
    for name, expr in EXPRESSIONS.get(t, []):
        tests.append({"expression_true": {"name": f"{t}__{name}", "arguments": {"expression": expr}}})
    m["columns"] = [{"name": c, "data_tests": v} for c, v in cols.items()]
    if tests:
        m["data_tests"] = tests
    return m


if __name__ == "__main__":
    main()
