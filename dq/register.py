"""DQ issue register -> data/dq/dq_issues.parquet.

    uv run python -m dq.register

Every issue is a row: issue_id, table, column, issue_type, description, rows_affected, table_rows, pct_affected,
handling, detected_by, source_hint, dbt_test, dbt_test_failures, silver_rows_flagged.
Counts are computed here from bronze (raw) / silver / quarantine Parquet, never typed in by hand.
Run after `ingest.bronze`, `ingest.profile` and `dbt build`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ingest.common import DQ_DIR, GOLD, QUARANTINE, REPO, SILVER, bronze_source, connect, load_schema, sql_str

RUN_RESULTS = REPO / "dbt" / "target" / "run_results.json"


def b(t: str) -> str:
    return bronze_source(t)


def s(t: str) -> str:
    return f"read_parquet({sql_str((SILVER / f'{t}.parquet').as_posix())})"


def q(t: str) -> str:
    return f"read_parquet({sql_str((QUARANTINE / f'{t}.parquet').as_posix())})"


def flag(t: str, f: str) -> str:
    """Rows in silver carrying dq flag `f`."""
    return f"SELECT count(*) FROM {s(t)} WHERE list_contains(dq_flags, '{f}')"


def content_dups(t: str, exclude: list[str]) -> str:
    """Extra copies of rows identical in every column except `exclude`."""
    cols = [c["name"] for c in load_schema()[t]["columns"] if c["name"] not in exclude]
    h = "md5(concat_ws(chr(31), " + ", ".join(f'coalesce(CAST("{c}" AS VARCHAR), chr(0))' for c in cols) + "))"
    return f"SELECT coalesce(sum(c - 1), 0) FROM (SELECT count(*) c FROM (SELECT {h} h FROM {b(t)}) GROUP BY h HAVING count(*) > 1)"


def ival(col: str) -> str:
    return f"try_cast({col} AS BIGINT)"


H3, H6, H12, S12 = (ival(c) for c in ("inquiries_hard_3m", "inquiries_hard_6m", "inquiries_hard_12m", "inquiries_soft_12m"))
BKT = """CASE WHEN {d} IS NULL THEN NULL WHEN {d} <= 0 THEN 'current' WHEN {d} <= 30 THEN '1-30' WHEN {d} <= 60 THEN '31-60'
 WHEN {d} <= 90 THEN '61-90' WHEN {d} <= 120 THEN '91-120' WHEN {d} <= 150 THEN '121-150' WHEN {d} <= 180 THEN '151-180' ELSE '180+' END"""


def bucket_mismatch(t: str, dpd: str, bucket: str) -> str:
    d = ival(dpd)
    return f"SELECT count(*) FROM {b(t)} WHERE {d} IS NOT NULL AND ({BKT.format(d=d)}) <> {bucket}"


# Each check: rows_sql returns one integer. total_sql defaults to the bronze row count of `table`.
CHECKS: list[dict] = [
    # ---------------- duplicates
    dict(
        table="contact_history", column="contact_id", issue_type="duplicate",
        description="Contact events delivered twice under a new contact_id: every other field (case, timestamps, "
                    "channel, outcome, linked note/PTP/transcript ids) is identical. Only the lower contact_id is "
                    "referenced by agent_notes / promises_to_pay / call_transcripts / offers. Note: the organisers' "
                    "dev gold answers were computed on raw rows (BQ-006 raw 875/566 vs de-duplicated 816/547).",
        rows_sql=f"SELECT count(*) FROM {q('contact_history')} WHERE quarantine_reason LIKE 'duplicate_rekeyed%'",
        handling="De-duplicated on a hash of all columns except contact_id/record_hash; kept the lowest contact_id "
                 "(the referenced one); the extra copies go to data/quarantine/contact_history.parquet with "
                 "duplicate_of_key.",
        detected_by="manual (content-hash profiling)", source_hint="not in ops_events",
    ),
    dict(
        table="customers", column="duplicate_of_crm_id", issue_type="duplicate",
        description="Same person held in more than one CRM record (1,020,000 records for 1,000,000 people); the "
                    "source sets duplicate_of_crm_id on part of them.",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE duplicate_of_crm_id IS NOT NULL",
        handling="Kept in silver with flag duplicate_of_hint; merged by identity resolution (identity/), where "
                 "the hint is a feature, not an automatic link.",
        detected_by="profile", source_hint="README (1.02M CRM records for 1M people)",
    ),
    dict(
        table="customers", column="cdc_operation / is_deleted", issue_type="superseded_record",
        description="CRM CDC extract still contains soft-deleted records (cdc_operation = 'D', is_deleted = true).",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE is_deleted = 'true' OR cdc_operation = 'D'",
        handling="Kept in silver (other systems still reference them) with flag soft_deleted; gold C360 must "
                 "exclude them from survivorship.",
        detected_by="profile", source_hint="not in ops_events",
    ),
    dict(
        table="transactions", column="txn_id", issue_type="duplicate",
        description="Transactions identical in every field except txn_id.",
        rows_sql=content_dups("transactions", ["txn_id"]),
        handling="Kept (too few to matter, could be genuine repeat payments); listed for review.",
        detected_by="manual (content-hash profiling)", source_hint="not in ops_events",
    ),
    # ---------------- schema drift
    dict(
        table="contact_history", column="channel / channel_v2", issue_type="schema_drift",
        description="From the 26 Sep 2026 extract the upstream platform renamed channel to channel_v2; channel is "
                    "null for most rows from that date, so filtering on channel alone drops them.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE channel IS NULL AND channel_v2 IS NOT NULL",
        handling="Silver exposes a unified channel = coalesce(channel_v2, channel); the originals are kept as "
                 "channel_src and channel_v2 (flag channel_moved_to_channel_v2).",
        detected_by="profile (null-rate drift) + release note", source_hint="REL-0926",
        dbt_test="accepted_values_contact_history_channel",
    ),
    dict(
        table="deposit_accounts", column="overdraft_dpd, overdraft_dpd_bucket", issue_type="schema_drift",
        description="Two columns present in the file and schema.json but missing from DATA_DICTIONARY.xlsx "
                    "(dictionary lists 143 columns, file has 145).",
        rows_sql=f"SELECT count(*) FROM {b('deposit_accounts')} WHERE overdraft_dpd IS NOT NULL",
        handling="Mapped from schema.json types; overdraft bucket recomputed like the other buckets.",
        detected_by="profile (header vs dictionary)", source_hint="README notes on the dictionary",
    ),
    # ---------------- mixed formats
    dict(
        table="account_monthly_snapshot", column="month_end_date", issue_type="mixed_date_format",
        description="month_end_date is text in four formats: YYYY-MM-DD, DD/MM/YYYY, MM/DD/YYYY and YYYYMMDD. "
                    "Rows not in ISO format are counted. The MM/DD/YYYY rows are not covered by the coalesce in the "
                    "dev gold SQL for BQ-017 (it tries only ISO, DD/MM/YYYY and YYYYMMDD).",
        rows_sql=f"SELECT count(*) FROM {b('account_monthly_snapshot')} WHERE NOT regexp_full_match(month_end_date, '\\d{{4}}-\\d{{2}}-\\d{{2}}')",
        extra_sql={
            "DD/MM/YYYY": f"SELECT count(*) FROM {s('account_monthly_snapshot')} WHERE month_end_date_format = 'DD/MM/YYYY'",
            "MM/DD/YYYY": f"SELECT count(*) FROM {s('account_monthly_snapshot')} WHERE month_end_date_format = 'MM/DD/YYYY'",
            "YYYYMMDD": f"SELECT count(*) FROM {s('account_monthly_snapshot')} WHERE month_end_date_format = 'YYYYMMDD'",
        },
        handling="Parsed with coalesce(try_strptime(...)) over all four formats (all 12.57M rows parse; month-end "
                 "days > 12 make DD/MM vs MM/DD unambiguous); raw text kept in month_end_date_raw, format in "
                 "month_end_date_format.",
        detected_by="profile (cast failures / value shapes)", source_hint="BQ-017 trap note",
        dbt_test="account_monthly_snapshot__month_end_date_iso_in_source",
    ),
    dict(
        table="customers", column="dob_raw", issue_type="mixed_date_format",
        description="DOB as keyed comes in YYYY-MM-DD, NN/NN/YYYY and 'Mon DD YYYY'; slash dates where both parts "
                    "are <= 12 are ambiguous between day/month and month/day.",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE NOT regexp_full_match(dob_raw, '\\d{{4}}-\\d{{2}}-\\d{{2}}')",
        extra_sql={"day_month_ambiguous": flag("customers", "dob_raw_day_month_ambiguous")},
        handling="Silver keeps dob_raw untouched and uses the ISO date_of_birth column; ambiguous rows flagged "
                 "(dob_raw_day_month_ambiguous) for identity matching, which tries the day/month swap.",
        detected_by="profile (value shapes)", source_hint="not in ops_events",
    ),
    dict(
        table="collections_cases", column="account_ids", issue_type="format",
        description="account_ids should be a JSON array but some rows hold a bare account id (C-571580 instead of "
                    "[\"C-571580\"]).",
        rows_sql=f"SELECT count(*) FROM {b('collections_cases')} WHERE left(trim(account_ids), 1) <> '['",
        handling="Wrapped into a JSON array in silver; original kept in account_ids_raw (flag account_ids_not_json_array).",
        detected_by="profile (JSON cast failures)", source_hint="not in ops_events",
    ),
    # ---------------- mismatched ids
    dict(
        table="deposit_accounts", column="src_customer_ref", issue_type="mismatched_id",
        description="Core-banking CIF lost its leading zeros (7 or 8 digits instead of 10), so it does not join to "
                    "external.bank_subject_ref / bureau_history.bank_subject_ref.",
        rows_sql=f"SELECT count(*) FROM {b('deposit_accounts')} WHERE regexp_full_match(src_customer_ref, '[0-9]{{1,9}}')",
        extra_sql={"match_external_after_padding": f"SELECT count(*) FROM {s('deposit_accounts')} d WHERE list_contains(dq_flags, 'cif_leading_zeros_restored') AND d.src_customer_ref IN (SELECT bank_subject_ref FROM {b('external')})"},
        handling="Left-padded to 10 digits in silver (100% of padded CIFs then match a bureau subject); raw value "
                 "kept in src_customer_ref_raw (flag cif_leading_zeros_restored).",
        detected_by="manual (key-format profiling)", source_hint="README: CIF has leading zeros",
    ),
    dict(
        table="collections_cases", column="coll_customer_ref", issue_type="mismatched_id",
        description="Collections customer reference (copied from CRM at case open) not found in customers.crm_customer_id.",
        rows_sql=f"SELECT count(*) FROM {b('collections_cases')} WHERE coll_customer_ref NOT IN (SELECT crm_customer_id FROM {b('customers')})",
        handling="Kept and flagged (orphan_customer_ref); identity resolution links these through account ids "
                 "and personal details instead of the CRM key.",
        detected_by="dbt test (relationships)", source_hint="not in ops_events",
        dbt_test="relationships_collections_cases_coll_customer_ref__crm_customer_id__ref_customers_",
    ),
    dict(
        table="contact_history", column="case_id", issue_type="mismatched_id",
        description="Contact rows whose case_id does not exist in collections_cases (data contract DC-COLL-001 "
                    "allows < 1% orphans).",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE case_id NOT IN (SELECT case_id FROM {b('collections_cases')})",
        extra_sql={
            "silver_orphans": flag("contact_history", "orphan_case_id"),
            "silver_rows": f"SELECT count(*) FROM {s('contact_history')}",
        },
        handling="Kept and flagged (orphan_case_id). After de-duplication the silver orphan rate is just under the "
                 "contract's 1% limit (see breakdown).",
        detected_by="dbt test (relationships)", source_hint="DC-COLL-001",
        dbt_test="relationships_contact_history_case_id__case_id__ref_collections_cases_",
    ),
    dict(
        table="contact_history", column="crm_customer_id", issue_type="mismatched_id",
        description="Contact rows whose crm_customer_id is not a CRM record.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE crm_customer_id NOT IN (SELECT crm_customer_id FROM {b('customers')})",
        handling="Kept and flagged (orphan_crm_customer_id); resolve via case -> account -> identity crosswalk.",
        detected_by="dbt test (relationships)", source_hint="not in ops_events",
        dbt_test="relationships_contact_history_crm_customer_id__crm_customer_id__ref_customers_",
    ),
    dict(
        table="contact_history", column="crm_customer_id", issue_type="missing_values",
        description="Contact rows with no crm_customer_id.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE crm_customer_id IS NULL",
        handling="Kept and flagged (missing_crm_customer_id); customer derived from the case.",
        detected_by="profile", source_hint="not in ops_events",
    ),
    dict(
        table="promises_to_pay", column="crm_customer_id", issue_type="mismatched_id",
        description="Promises whose crm_customer_id is not a CRM record.",
        rows_sql=f"SELECT count(*) FROM {b('promises_to_pay')} WHERE crm_customer_id NOT IN (SELECT crm_customer_id FROM {b('customers')})",
        handling="Kept and flagged (orphan_crm_customer_id).",
        detected_by="dbt test (relationships)", source_hint="not in ops_events",
        dbt_test="relationships_promises_to_pay_crm_customer_id__crm_customer_id__ref_customers_",
    ),
    dict(
        table="account_monthly_snapshot", column="crm_customer_id", issue_type="mismatched_id",
        description="Month-end snapshot rows whose crm_customer_id is not a CRM record.",
        rows_sql=f"SELECT count(*) FROM {b('account_monthly_snapshot')} WHERE crm_customer_id NOT IN (SELECT crm_customer_id FROM {b('customers')})",
        handling="Kept and flagged (orphan_crm_customer_id); account_id still links to the product tables.",
        detected_by="dbt test (relationships)", source_hint="not in ops_events",
        dbt_test="relationships_account_monthly_snapshot_crm_customer_id__crm_customer_id__ref_customers_",
    ),
    dict(
        table="contact_history", column="crm_customer_id vs collections_cases.coll_customer_ref", issue_type="mismatched_id",
        description="Contact row's crm_customer_id differs from the coll_customer_ref of its case.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} h JOIN {b('collections_cases')} c USING (case_id) WHERE h.crm_customer_id <> c.coll_customer_ref",
        handling="Kept; the case's customer reference is treated as authoritative for case-level views.",
        detected_by="manual (cross-table check)", source_hint="not in ops_events",
    ),
    # ---------------- buckets / dpd
    dict(
        table="account_monthly_snapshot", column="dpd_bucket", issue_type="inconsistent_bucket",
        description="dpd_bucket disagrees with the bucket implied by dpd (mostly one bucket too high, e.g. dpd 0 "
                    "labelled 1-30).",
        rows_sql=bucket_mismatch("account_monthly_snapshot", "dpd", "dpd_bucket"),
        handling="dpd_bucket_recomputed from dpd (current, 1-30, ..., 180+); source dpd_bucket kept; bucket_mismatch_flag.",
        detected_by="dbt test (expression)", source_hint="BQ-017 trap note",
        dbt_test="account_monthly_snapshot__bucket_matches_dpd",
    ),
    dict(
        table="account_monthly_snapshot", column="dpd", issue_type="missing_values",
        description="dpd missing on month-end snapshot rows.",
        rows_sql=f"SELECT count(*) FROM {b('account_monthly_snapshot')} WHERE dpd IS NULL",
        handling="Kept null (not imputed); dpd_missing_flag; recomputed bucket falls back to the source bucket.",
        detected_by="dbt test (expression)", source_hint="BQ-012 / BQ-017 trap notes",
        dbt_test="account_monthly_snapshot__dpd_present",
    ),
    dict(
        table="collections_cases", column="current_bucket", issue_type="inconsistent_bucket",
        description="current_bucket is one bucket worse than current_dpd implies.",
        rows_sql=bucket_mismatch("collections_cases", "current_dpd", "current_bucket"),
        handling="current_bucket_recomputed from current_dpd; source kept; bucket_mismatch_flag. Dev gold for "
                 "BQ-035 counts the source bucket.",
        detected_by="dbt test (expression)", source_hint="BQ-035 trap note",
        dbt_test="collections_cases__bucket_matches_dpd",
    ),
    dict(
        table="card_accounts", column="dpd_bucket", issue_type="inconsistent_bucket",
        description="dpd_bucket disagrees with dpd.",
        rows_sql=bucket_mismatch("card_accounts", "dpd", "dpd_bucket"),
        handling="dpd_bucket_recomputed; source kept; bucket_mismatch_flag.",
        detected_by="dbt test (expression)", source_hint="not in ops_events",
        dbt_test="card_accounts__bucket_matches_dpd",
    ),
    dict(
        table="card_accounts", column="dpd", issue_type="missing_values",
        description="dpd missing on card accounts.",
        rows_sql=f"SELECT count(*) FROM {b('card_accounts')} WHERE dpd IS NULL",
        handling="Kept null; dpd_missing_flag (BQ-012 gold excludes these rows).",
        detected_by="dbt test (expression)", source_hint="BQ-012 trap note", dbt_test="card_accounts__dpd_present",
    ),
    dict(
        table="loan_accounts", column="dpd_bucket", issue_type="inconsistent_bucket",
        description="dpd_bucket disagrees with dpd.",
        rows_sql=bucket_mismatch("loan_accounts", "dpd", "dpd_bucket"),
        handling="dpd_bucket_recomputed; source kept; bucket_mismatch_flag.",
        detected_by="dbt test (expression)", source_hint="not in ops_events", dbt_test="loan_accounts__bucket_matches_dpd",
    ),
    dict(
        table="loan_accounts", column="dpd", issue_type="missing_values",
        description="dpd missing on loan accounts.",
        rows_sql=f"SELECT count(*) FROM {b('loan_accounts')} WHERE dpd IS NULL",
        handling="Kept null; dpd_missing_flag.",
        detected_by="dbt test (expression)", source_hint="not in ops_events", dbt_test="loan_accounts__dpd_present",
    ),
    dict(
        table="deposit_accounts", column="overdraft_dpd_bucket", issue_type="inconsistent_bucket",
        description="overdraft_dpd_bucket disagrees with overdraft_dpd.",
        rows_sql=bucket_mismatch("deposit_accounts", "overdraft_dpd", "overdraft_dpd_bucket"),
        handling="overdraft_dpd_bucket_recomputed; source kept; overdraft_bucket_mismatch_flag.",
        detected_by="manual", source_hint="not in ops_events",
    ),
    # ---------------- bureau feed
    dict(
        table="external", column="inquiries_hard_3m/6m/12m, inquiries_soft_12m", issue_type="shifted_column",
        description="Bureau rows where the four inquiry counts are shifted one column right (the soft 12m count "
                    "sits in inquiries_hard_3m, so hard_3m > hard_6m or hard_6m > hard_12m). Every such row "
                    "becomes consistent after rotating the values back.",
        rows_sql=f"SELECT count(*) FROM {b('external')} WHERE ({H3} > {H6} OR {H6} > {H12})",
        extra_sql={"repaired": flag("external", "inquiry_columns_shifted_repaired")},
        handling="Rotated back in silver (hard_3m <- hard_6m, hard_6m <- hard_12m, hard_12m <- soft_12m, "
                 "soft_12m <- hard_3m) when the rotation is monotone; raw hard_3m kept in inquiries_hard_3m_raw; "
                 "flag inquiry_columns_shifted_repaired.",
        detected_by="manual (cross-column consistency)", source_hint="DFI-0812",
    ),
    dict(
        table="external", column="risk_score", issue_type="missing_values",
        description="hit_status = 'hit' but no risk score.",
        rows_sql=f"SELECT count(*) FROM {b('external')} WHERE hit_status = 'hit' AND risk_score IS NULL",
        handling="Kept null, flagged hit_without_score; never imputed.",
        detected_by="manual", source_hint="not in ops_events",
    ),
    dict(
        table="external / bureau_history", column="risk_score", issue_type="out_of_range",
        description="Bureau score outside its documented range (dictionary: external 300-900, bureau_history "
                    "300-850; the two descriptions disagree). Observed scores are all within 300-850.",
        rows_sql=f"SELECT (SELECT count(*) FROM {b('external')} WHERE try_cast(risk_score AS INT) NOT BETWEEN 300 AND 900) + (SELECT count(*) FROM {b('bureau_history')} WHERE risk_score NOT BETWEEN 300 AND 850)",
        handling="Range rule enforced in silver: out-of-range scores are set to NULL and flagged "
                 "(risk_score_out_of_range); dbt test keeps watching.",
        detected_by="dbt test (expression)", source_hint="data dictionary",
        dbt_test="external__risk_score_in_range",
    ),
    dict(
        table="bureau_history", column="revolving_utilisation", issue_type="out_of_range",
        description="Revolving utilisation above 100% (over-limit) on bureau pulls.",
        rows_sql=f"SELECT count(*) FROM {b('bureau_history')} WHERE revolving_utilisation > 1",
        handling="Kept (over-limit is possible) and flagged revolving_utilisation_over_1; negatives would be nulled.",
        detected_by="profile", source_hint="not in ops_events",
    ),
    dict(
        table="external", column="file_since_date", issue_type="out_of_range",
        description="Credit file opened after the pull date.",
        rows_sql=f"SELECT count(*) FROM {b('external')} WHERE try_cast(file_since_date AS DATE) > try_cast(pull_date AS DATE)",
        handling="Kept and flagged file_since_after_pull.",
        detected_by="manual", source_hint="not in ops_events",
    ),
    # ---------------- out of range / impossible
    dict(
        table="collections_cases", column="dispute_date, complaint_date", issue_type="out_of_range",
        description="Dispute or complaint dated after the 28 Sep 2026 snapshot.",
        rows_sql=f"SELECT count(*) FROM {b('collections_cases')} WHERE try_cast(dispute_date AS DATE) > DATE '2026-09-28' OR try_cast(complaint_date AS DATE) > DATE '2026-09-28'",
        handling="Future dates set to NULL in silver and flagged (future_dispute_date / future_complaint_date).",
        detected_by="manual (range scan)", source_hint="not in ops_events",
    ),
    dict(
        table="contact_history", column="days_since_case_open_at_contact", issue_type="out_of_range",
        description="Case contact logged before the case opened (negative days since open).",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE try_cast(days_since_case_open_at_contact AS INT) < 0",
        handling="Kept and flagged contact_before_case_open.",
        detected_by="manual (range scan)", source_hint="not in ops_events",
    ),
    dict(
        table="contact_history", column="minutes_since_prev_contact", issue_type="out_of_range",
        description="Negative minutes since the previous contact.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE try_cast(minutes_since_prev_contact AS INT) < 0",
        handling="Kept and flagged negative_minutes_since_prev_contact.",
        detected_by="manual (range scan)", source_hint="not in ops_events",
    ),
    dict(
        table="card_accounts", column="utilisation", issue_type="out_of_range",
        description="Negative utilisation (account in credit).",
        rows_sql=f"SELECT count(*) FROM {b('card_accounts')} WHERE try_cast(utilisation AS DOUBLE) < 0",
        handling="Kept (a credit balance is legitimate) and flagged negative_utilisation.",
        detected_by="manual (range scan)", source_hint="not in ops_events",
    ),
    dict(
        table="card_accounts", column="limit_change_date", issue_type="out_of_range",
        description="Credit-limit change dated after the snapshot.",
        rows_sql=f"SELECT count(*) FROM {b('card_accounts')} WHERE try_cast(limit_change_date AS DATE) > DATE '2026-09-28'",
        handling="Kept (may be a scheduled change) and flagged future_limit_change_date.",
        detected_by="manual (range scan)", source_hint="not in ops_events",
    ),
    dict(
        table="promises_to_pay", column="ptp_status", issue_type="stale_status",
        description="Promise still 'open' although due date + grace days is before the snapshot.",
        rows_sql=f"SELECT count(*) FROM {b('promises_to_pay')} WHERE ptp_status = 'open' AND try_cast(ptp_due_date AS DATE) + try_cast(coalesce(grace_days, '0') AS INT) < DATE '2026-09-28'",
        handling="Kept and flagged open_past_grace (excluded from kept/broken denominators per BQ-034 note).",
        detected_by="manual", source_hint="BQ-034 trap note",
    ),
    dict(
        table="card_accounts / loan_accounts", column="snapshot_date", issue_type="other",
        description="Account rows are the latest snapshot per account, not a single as-of date: rows with "
                    "snapshot_date before 28 Sep 2026 are closed/charged-off accounts.",
        rows_sql=f"SELECT (SELECT count(*) FROM {b('card_accounts')} WHERE snapshot_date <> '2026-09-28') + (SELECT count(*) FROM {b('loan_accounts')} WHERE snapshot_date <> '2026-09-28')",
        total_sql=f"SELECT (SELECT count(*) FROM {b('card_accounts')}) + (SELECT count(*) FROM {b('loan_accounts')})",
        handling="Kept; 'today' questions must filter snapshot_date = 2026-09-28 (as the BQ-012 gold SQL does).",
        detected_by="profile", source_hint="BQ-012",
    ),
    # ---------------- null-marker traps
    dict(
        table="contact_history", column="outcome_code", issue_type="null_marker_trap",
        description="'NA' is the real 'no answer' outcome code; default CSV readers turn it into null.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE outcome_code = 'NA'",
        handling="All CSVs read as VARCHAR with only the empty string as null; 'NA' preserved.",
        detected_by="profile (null-like tokens)", source_hint="README file conventions",
    ),
    dict(
        table="customers", column="first_name", issue_type="null_marker_trap",
        description="First name literally 'Na' / 'NA' (a real given name) that default CSV readers turn into null.",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE upper(first_name) = 'NA'",
        handling="Preserved by reading as VARCHAR with nullstr = '' only.",
        detected_by="profile (null-like tokens)", source_hint="not in ops_events",
    ),
    dict(
        table="agent_notes", column="note_text", issue_type="null_marker_trap",
        description="Notes that are literally 'N/A' / 'na' style text.",
        rows_sql=f"SELECT count(*) FROM {b('agent_notes')} WHERE upper(trim(note_text)) IN ('N/A','NA','NONE','NULL','-')",
        handling="Preserved as text.",
        detected_by="profile (null-like tokens)", source_hint="README file conventions",
    ),
    dict(
        table="agent_notes", column="note_text", issue_type="missing_values",
        description="Agent notes with empty text.",
        rows_sql=f"SELECT count(*) FROM {b('agent_notes')} WHERE note_text IS NULL",
        handling="Kept and flagged note_text_missing; excluded from text features.",
        detected_by="profile", source_hint="not in ops_events",
    ),
    dict(
        table="customers", column="first_name, last_name", issue_type="format",
        description="Names with leading/trailing spaces.",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE first_name <> trim(first_name) OR last_name <> trim(last_name)",
        handling="Kept raw in silver (flag name_untrimmed); trimmed and standardised by identity resolution.",
        detected_by="profile (untrimmed values)", source_hint="not in ops_events",
    ),
    # ---------------- superseded / contradictory
    dict(
        table="reference_documents", column="superseded_by", issue_type="superseded_version",
        description="Superseded policy/script versions still in the corpus (e.g. SCR-MID-STD-EN v1.0 says 5 calls "
                    "a week, POL-COLL-001 says 3 in 7 days; FAQ-COLL-001 says 6 months, POL-COLL-004 v4.2 says 3 "
                    "months at 50%).",
        rows_sql=f"SELECT count(*) FROM {b('reference_documents')} WHERE superseded_by IS NOT NULL",
        handling="is_current_version flag in silver; RAG indexes current versions only.",
        detected_by="profile", source_hint="BQ-002 / BQ-026 trap notes, POL-0301",
    ),
    dict(
        table="hardship_programs", column="version / effective_to", issue_type="superseded_version",
        description="Program versions no longer in force at the snapshot (hardship policy v4.2 changed the "
                    "reduced-payment programme on 1 Mar 2026).",
        rows_sql=f"SELECT count(*) FROM {s('hardship_programs')} WHERE NOT coalesce(is_current_version, false)",
        handling="is_current_version flag; decisioning uses current versions only.",
        detected_by="manual", source_hint="POL-0301",
    ),
    # ---------------- governance
    dict(
        table="model_scores", column="uses_protected_attributes", issue_type="governance",
        description="Existing model scores produced by a model version that uses protected attributes.",
        rows_sql=f"SELECT count(*) FROM {b('model_scores')} WHERE uses_protected_attributes = 'true'",
        handling="Flagged model_uses_protected_attributes; these scores must not feed decisions.",
        detected_by="dbt test (expression)", source_hint="organisers' protected-attribute rule",
        dbt_test="model_scores__no_protected_attributes",
    ),
    # ---------------- operational events (data signatures, not defects)
    dict(
        table="contact_history", column="dispute_raised_flag", issue_type="operational_event",
        description="Late-fee disputes spike after the 14 Sep app outage (fees charged in error): disputes "
                    "15-22 Sep vs 7-14 Sep, raw rows.",
        rows_sql=f"SELECT count(*) FROM {b('contact_history')} WHERE dispute_raised_flag = 'true' AND contact_ts_local >= '2026-09-15' AND contact_ts_local < '2026-09-23'",
        extra_sql={"previous_8_days": f"SELECT count(*) FROM {b('contact_history')} WHERE dispute_raised_flag = 'true' AND contact_ts_local >= '2026-09-07' AND contact_ts_local < '2026-09-15'"},
        handling="Annotated, not corrected: it is real activity caused by the incident; analyses of dispute "
                 "rates should exclude or label the window.",
        detected_by="ops_events", source_hint="INC-0914 / IR-2026-0914",
    ),
    dict(
        table="contact_history", column="channel", issue_type="operational_event",
        description="Outbound call attempts on 23-24 Sep 2026 while the predictive dialer was degraded (~60% "
                    "capacity loss).",
        rows_sql=f"SELECT count(*) FROM {s('contact_history')} WHERE channel = 'call' AND direction = 'outbound' AND CAST(contact_ts_local AS DATE) IN (DATE '2026-09-23', DATE '2026-09-24')",
        extra_sql={
            "per_day_23_24_sep": f"SELECT round(count(*) / 2.0) FROM {s('contact_history')} WHERE channel = 'call' AND direction = 'outbound' AND CAST(contact_ts_local AS DATE) IN (DATE '2026-09-23', DATE '2026-09-24')",
            "avg_per_day_previous_14d": f"SELECT round(count(*) / 14.0) FROM {s('contact_history')} WHERE channel = 'call' AND direction = 'outbound' AND CAST(contact_ts_local AS DATE) BETWEEN DATE '2026-09-09' AND DATE '2026-09-22'",
        },
        handling="Annotated: lower attempts/RPC on those days are a capacity effect, not customer behaviour; "
                 "exclude from contactability features or add an outage indicator.",
        detected_by="ops_events", source_hint="INC-0923 / IR-2026-0923",
    ),
    dict(
        table="collections_cases", column="hardship_reason", issue_type="operational_event",
        description="Windsor-Essex auto-parts layoffs from 15 Jul 2026: more reduced-hours and job-loss hardship.",
        rows_sql=f"SELECT count(*) FROM {b('collections_cases')} WHERE try_cast(case_open_date AS DATE) >= DATE '2026-07-15' AND hardship_reason IN ('job_loss', 'reduced_hours')",
        handling="Annotated: genuine hardship signal, kept; regional effect should not be read as a data error.",
        detected_by="ops_events", source_hint="ECO-0715",
    ),
]


def contract_rule_rows(con, results: dict, start: int) -> list[dict]:
    """Gold contract quality rules (contracts/c360_customer.yaml Q1-Q10) evaluated on data/gold/c360_customer.parquet."""
    import yaml

    contract = REPO / "contracts" / "c360_customer.yaml"
    gold = GOLD / "c360_customer.parquet"
    if not (contract.exists() and gold.exists()):
        return []
    rules = yaml.safe_load(contract.read_text())["quality_rules"]
    table = f"read_parquet({sql_str(gold.as_posix())})"
    total = int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    gold_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()}
    protected = set()
    tags_path = REPO / "governance" / "column_tags.yaml"
    if tags_path.exists():
        for cols in yaml.safe_load(tags_path.read_text())["columns"].values():
            protected |= {c for c, m in cols.items() if m.get("tag") == "Protected attribute" or m.get("proxy")}
    out = []
    for i, r in enumerate(rules):
        rid = r["id"]
        if rid == "Q8":
            n = len(gold_cols & protected)
        elif rid == "Q9":
            n = int(con.execute(
                f"SELECT count(*) FROM {table} c WHERE open_case_id IS NOT NULL AND open_case_id NOT IN "
                f"(SELECT case_id FROM read_parquet({sql_str((GOLD / 'case_360.parquet').as_posix())}) WHERE is_open)"
            ).fetchone()[0])
        elif r.get("sql"):
            n = int(con.execute(r["sql"].replace("{table}", table)).fetchone()[0] or 0)
        else:
            continue
        repaired = int(con.execute(
            f"SELECT count(*) FROM {table} WHERE len(list_filter(dq_issues, x -> starts_with(x, '{rid}_'))) > 0"
        ).fetchone()[0])
        tests = {k: v for k, v in results.items() if k.startswith(rid.lower() + "_")}
        status = ", ".join(f"{k}: {v['status']}" for k, v in sorted(tests.items())) or "contract SQL only"
        out.append({
            "issue_id": f"DQ-{start + i:03d}",
            "status": "found" if n > 0 else "checked_no_rows",
            "table": "c360_customer (gold)",
            "column": rid,
            "issue_type": "contract_rule",
            "description": f"{rid} {r['name']}: {r['check']} (threshold {r.get('threshold')}).",
            "rows_affected": n,
            "table_rows": total,
            "pct_affected": round(100.0 * n / total, 3) if total else None,
            "breakdown": json.dumps({"rows_repaired_during_build": repaired}) if repaired else None,
            "handling": f"Enforced on every build ({status}); on failure: {r.get('action')}.",
            "detected_by": "dbt test (gold) + contract SQL",
            "source_hint": "contracts/c360_customer.yaml (DC-COLL-360)",
            "dbt_test": ", ".join(sorted(tests)) or None,
            "dbt_test_failures": sum((v["failures"] or 0) for v in tests.values()) if tests else None,
        })
    return out


def dbt_results() -> dict[str, dict]:
    if not RUN_RESULTS.exists():
        return {}
    out = {}
    for r in json.loads(RUN_RESULTS.read_text())["results"]:
        uid = r["unique_id"]
        if not uid.startswith("test."):
            continue
        name = uid.split(".")[2]
        out[name] = {"status": r["status"], "failures": r.get("failures")}
    return out


def find_test(results: dict, name: str | None) -> tuple[str | None, int | None]:
    if not name:
        return None, None
    for k, v in results.items():
        if k == name or k.startswith(name):
            return k, v["failures"]
    return name, None


def evaluate(con, checks: list[dict], start: int, results: dict, totals: dict[str, int]) -> list[dict]:
    """Run each check's SQL and return register rows numbered DQ-<start>, DQ-<start+1>, ..."""
    rows = []
    for i, c in enumerate(checks, start):
        t = c["table"]
        n = int(con.execute(c["rows_sql"]).fetchone()[0] or 0)
        if c.get("total_sql"):
            total = int(con.execute(c["total_sql"]).fetchone()[0])
        else:
            base = re.split(r"[ /]", t)[0]
            if base not in totals:
                totals[base] = int(con.execute(f"SELECT count(*) FROM {b(base)}").fetchone()[0])
            total = totals[base]
        extra = {k: int(con.execute(v).fetchone()[0] or 0) for k, v in c.get("extra_sql", {}).items()}
        if c.get("drop_zero_extras"):
            extra = {k: v for k, v in extra.items() if v}
        test_name, failures = find_test(results, c.get("dbt_test"))
        rows.append({
            "issue_id": f"DQ-{i:03d}",
            "status": "found" if n > 0 else "checked_no_rows",
            "table": t,
            "column": c["column"],
            "issue_type": c["issue_type"],
            "description": c["description"],
            "rows_affected": n,
            "table_rows": total,
            "pct_affected": round(100.0 * n / total, 3) if total else None,
            "breakdown": json.dumps(extra) if extra else None,
            "handling": c["handling"],
            "detected_by": c["detected_by"],
            "source_hint": c["source_hint"],
            "dbt_test": test_name,
            "dbt_test_failures": failures,
        })
        print(f"DQ-{i:03d} {t:28s} {c['issue_type']:20s} {n:>10,d}  {extra or ''}", flush=True)
    return rows


def standardisation_rows(con, start: int) -> list[dict]:
    """Entries for the standardisations the identity pipeline performs (dq/standardisation.py)."""
    from dq import standardisation

    standardisation.prepare(con)
    return evaluate(con, standardisation.checks(), start, {}, {})


def extended_rows(con, start: int) -> list[dict]:
    """Cross-field, cross-source and text entries (dq/extended_checks.py)."""
    from dq import extended_checks

    extended_checks.prepare(con)
    return evaluate(con, extended_checks.checks(con), start, {}, {})


def write_register(df: pd.DataFrame) -> None:
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DQ_DIR / "dq_issues.parquet", index=False)
    print(f"register written: {DQ_DIR / 'dq_issues.parquet'} ({len(df)} issues)")


def refresh_standardisation() -> None:
    """Recompute only the identity-standardisation entries in the existing register (keeps every other row, and the
    dbt test results already stored in it, as they are)."""
    path = DQ_DIR / "dq_issues.parquet"
    old = pd.read_parquet(path)
    keep = old[old.detected_by != "identity standardisation"].reset_index(drop=True)
    new = pd.DataFrame(standardisation_rows(connect(), len(keep) + 1))
    write_register(pd.concat([keep, new], ignore_index=True))


def refresh_extended() -> None:
    """Recompute only the dq/extended_checks.py entries in the existing register (every other row is kept)."""
    from dq.extended_checks import SOURCE_PREFIX

    path = DQ_DIR / "dq_issues.parquet"
    old = pd.read_parquet(path)
    keep = old[~old.source_hint.fillna("").str.startswith(SOURCE_PREFIX)].reset_index(drop=True)
    new = pd.DataFrame(extended_rows(connect(), len(keep) + 1))
    write_register(pd.concat([keep, new], ignore_index=True))


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--standardisation-only", action="store_true",
                    help="recompute only the identity-standardisation entries in the existing register")
    ap.add_argument("--extended-only", action="store_true",
                    help="recompute only the dq/extended_checks.py entries in the existing register")
    a = ap.parse_args(argv)
    if a.standardisation_only:
        return refresh_standardisation()
    if a.extended_only:
        return refresh_extended()
    con = connect()
    results = dbt_results()
    totals: dict[str, int] = {}
    rows = evaluate(con, CHECKS, 1, results, totals)
    rows += contract_rule_rows(con, results, start=len(rows) + 1)
    rows += standardisation_rows(con, len(rows) + 1)  # after the contract rules, so earlier ids stay put
    rows += extended_rows(con, len(rows) + 1)
    df = pd.DataFrame(rows)
    write_register(df)

    # dbt test summary and quarantine counts, for the report
    tests = pd.DataFrame([{"test": k, **v} for k, v in results.items()])
    if not tests.empty:
        tests.to_parquet(DQ_DIR / "dbt_tests.parquet", index=False)
    qrows = []
    for p in sorted(Path(QUARANTINE).glob("*.parquet")):
        for reason, cnt in con.execute(
            f"SELECT quarantine_reason, count(*) FROM read_parquet({sql_str(p.as_posix())}) "
            "WHERE quarantine_reason IS NOT NULL GROUP BY 1"
        ).fetchall():
            qrows.append({"table": p.stem, "quarantine_reason": reason, "rows": int(cnt)})
    pd.DataFrame(qrows, columns=["table", "quarantine_reason", "rows"]).to_parquet(DQ_DIR / "quarantine_summary.parquet", index=False)


if __name__ == "__main__":
    main()
