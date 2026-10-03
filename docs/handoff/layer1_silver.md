# Layer 1 handoff: bronze, silver, DQ

Owner: Arya (built with an AI assistant). Scope: `ingest/`, `dbt/`, `dq/`, `docs/data_quality_report.md`, this file.
Not in scope here: identity resolution (`identity/`), gold tables, Layer 2+.

## Status (3 Oct, evening)

Done and run on the full data:
- **Bronze**: all 31 tables in `data/bronze/<table>/` (68,162,322 rows, 3.2 GB Parquet). Row counts match the README for 31/31.
- **Profile**: `data/dq/profile.parquet`, one row per table x column (1,409 rows).
- **Silver**: 31 dbt models, external Parquet in `data/silver/<table>.parquet` (3.1 GB). `dbt build` = 64 models + 117 tests: PASS=168, WARN=13, ERROR=0. Every primary key is unique and not null in silver. The 13 warnings are the DQ rules that found rows (buckets, missing DPD, orphan ids, date formats).
- **Full-run timings (8 GB Mac):** bronze ~2.5 min, profile 3.0 min, dbt build 5.9 min, DQ register + report 9 s.
- **Quarantine**: `data/quarantine/contact_history.parquet` (127,526 re-keyed duplicate contacts). `data/quarantine/account_monthly_snapshot.parquet` exists for unparseable dates, but it is empty (0 real rows).
- **DQ register**: `data/dq/dq_issues.parquet` (48 checks, 45 with findings). It is rendered to `docs/data_quality_report.md`.

## How to run (from the repo root; the path has an apostrophe, so always quote it)

```bash
uv run python -m ingest.bronze                       # ~2.5 min, raw -> data/bronze (also creates data/silver, data/quarantine)
uv run python -m ingest.profile                      # ~4 min  -> data/dq/profile.parquet
uv run dbt build --project-dir dbt --profiles-dir dbt   # ~4 min -> data/silver, data/quarantine, tests
uv run python -m dq.report                           # ~10 s   -> data/dq/dq_issues.parquet + docs/data_quality_report.md
uv run python -m ingest.pipeline [--skip bronze]     # all of the above in order, timings -> data/dq/pipeline_timings.json
```

- dbt must be invoked **from the repo root**. All paths in `dbt/profiles.yml` / `dbt_project.yml` are relative, because dbt-duckdb does not escape the apostrophe in `infinium'26`.
- Sample/dev run (fast, separate outputs): `C360_WAREHOUSE=data/tmp/warehouse_sample.duckdb uv run dbt build --project-dir dbt --profiles-dir dbt --vars '{sample_rows: 20000, silver_root: data/tmp/silver_sample, quarantine_root: data/tmp/quarantine_sample}'`. Create the two sample folders first.
- To change a silver rule, edit `SPECS` in `dbt/gen_silver.py`, run `uv run python dbt/gen_silver.py`, then rebuild. The `.sql` files under `dbt/models/{staging,silver,quarantine}` are generated, so don't hand-edit them. The macros are in `dbt/macros/c360_types.sql`.
- Memory: every DuckDB connection uses `memory_limit=2.5GB, threads=3, preserve_insertion_order=false` (`ingest/common.py::connect`, dbt profile). You can override them with `L1_DUCKDB_MEMORY` / `L1_DUCKDB_THREADS`.
- dbt owns `data/warehouse.duckdb`. **Don't open it from other processes.** Read the Parquet instead:

```python
from ingest.common import connect
from ingest.views import register_silver_views
con = connect(); register_silver_views(con)          # views named like the source tables
register_silver_views(con, raw_parity=True)           # contact_history incl. quarantined duplicates (benchmark parity)
```

## Bronze contract

- CSVs are read with **all columns VARCHAR** and only `''` treated as null. This keeps `NA` (outcome code), names like `Na`, notes `N/A`, and leading-zero ids intact. Parquet sources keep their native types and year partitions (`data/bronze/<t>/year=YYYY/part-0.parquet`).
- Added columns: `_ingest_batch_id`, `_record_hash` (md5 of the raw row), `_extract_ts` (load time), `_source_file`. They are prefixed with `_` because the sources already have `batch_id`, `extract_ts` and `record_hash`.
- `data/bronze/_manifest.parquet` holds rows landed vs the README count, bytes and seconds per table.

## Silver conventions (applies to every table)

- **Same column names as the source**, cast to the `schema.json` types (int → BIGINT, decimal → DOUBLE, boolean, DATE, TIMESTAMP). Gold SQL written against the source schema runs unchanged on silver (checked for BQ-004/006/011/012/017/035).
- Dates are parsed from every observed format: `coalesce(try_strptime(...))` over ISO, DD/MM/YYYY, MM/DD/YYYY, YYYYMMDD and others (macro `c360_date`).
- `dq_flags VARCHAR[]` on every table lists the row-level issue codes. Filter with `list_contains(dq_flags, 'bucket_mismatch')`.
- Bronze lineage columns (`_record_hash`, `_ingest_batch_id`, ...) are kept.
- Rows are never dropped silently. Removed rows go to `data/quarantine/<t>.parquet` with `quarantine_reason` and `duplicate_of_key`.
- Out-of-range values are set to NULL and flagged. Source buckets are kept, and a recomputed bucket sits next to each one.

### Table-specific columns added in silver

| table | added / changed columns | dq_flags codes |
|---|---|---|
| contact_history | `channel` = coalesce(channel_v2, channel) (**unified**); original `channel` → `channel_src`; `channel_v2` kept; `channel_v2_flag`. De-duplicated (re-keyed duplicates → quarantine, lowest contact_id kept) | channel_moved_to_channel_v2, orphan_case_id, orphan_crm_customer_id, missing_crm_customer_id, contact_before_case_open, negative_minutes_since_prev_contact |
| collections_cases | `current_bucket_recomputed`, `bucket_mismatch_flag`, `dpd_missing_flag`, `is_open` (= outcome is null), `account_ids` repaired to a JSON array + `account_ids_raw`; future `dispute_date`/`complaint_date` → NULL | bucket_mismatch, dpd_missing, account_ids_not_json_array, orphan_customer_ref, future_dispute_date, future_complaint_date |
| account_monthly_snapshot | `month_end_date` DATE (4 formats parsed), `month_end_date_raw`, `month_end_date_format`, `dpd_bucket_recomputed`, `bucket_mismatch_flag`, `dpd_missing_flag` | bucket_mismatch, dpd_missing, month_end_date_non_iso, orphan_crm_customer_id |
| card_accounts, loan_accounts | `dpd_bucket_recomputed`, `bucket_mismatch_flag`, `dpd_missing_flag` | bucket_mismatch, dpd_missing, negative_utilisation, future_limit_change_date, pad_account_missing |
| deposit_accounts | `src_customer_ref` CIF left-padded to 10 digits (raw in `src_customer_ref_raw`), `overdraft_dpd_bucket_recomputed`, `overdraft_bucket_mismatch_flag`, `overdraft_dpd_missing_flag` | cif_leading_zeros_restored, overdraft_bucket_mismatch |
| external | inquiry counts un-shifted (DFI-0812), raw `inquiries_hard_3m_raw`; out-of-range scores → NULL | inquiry_columns_shifted_repaired, hit_without_score, file_since_after_pull, *_out_of_range |
| bureau_history | negative utilisation / out-of-range score → NULL | revolving_utilisation_over_1, risk_score_out_of_range |
| customers | none (names/DOB/phone/postal are standardised by `identity/`) | soft_deleted, duplicate_of_hint, name_untrimmed, dob_missing, dob_raw_day_month_ambiguous |
| promises_to_pay | none | orphan_crm_customer_id, open_past_grace, non_positive_amount |
| hardship_programs, reference_documents | `is_current_version` | none |
| model_scores | none | model_uses_protected_attributes (0 rows) |
| agent_notes | none | note_text_missing |

Primary keys (dbt-tested unique + not null) are listed in `ingest/keys.py` and `dbt/gen_silver.py::PK`. Card, loan and deposit tables have **one row per account** (its latest snapshot). "Today" queries must filter `snapshot_date = DATE '2026-09-28'`.

## Issues found (full list with counts: `docs/data_quality_report.md`)

Headline counts (raw rows):
- contact_history re-keyed duplicates: **127,526** (4.7%). Quarantined.
- account_monthly_snapshot `month_end_date` in non-ISO formats: **1,255,152** (DD/MM, MM/DD, YYYYMMDD). All parsed.
- AMS `dpd` missing: **1,005,143** (8.0%). AMS bucket ≠ DPD: **461,396** (3.7%).
- deposit CIF lost leading zeros: **156,837**. After padding, 100% match bureau CIFs.
- Orphan / mismatched ids: AMS→customers 328,891; contact_history→customers 75,500 (+26,704 null); contact_history→cases 26,864 (silver: 25,555 = 0.998%, just inside DC-COLL-001's 1%); cases→customers 10,365; promises→customers 6,744.
- Bucket ≠ DPD: cards 24,205, loans 14,769, cases 3,807, overdraft 318. DPD missing: cards 52,734, loans 32,179.
- DFI-0812 shifted bureau inquiry columns: **9,918** rows in `external`. Repaired.
- REL-0926 channel → channel_v2: 19,463 rows with only `channel_v2`. Unified.
- collections_cases `account_ids` not JSON: 18,314. Smaller ones: future dates, negative gaps, null-marker traps (`NA` outcome 228,124; `Na` first names 769), soft-deleted CRM rows 2,115, superseded docs/programs.

## Benchmark parity notes for Layer 2 (important)

The organisers' dev gold answers were computed on **raw** rows with the source columns as they are. Silver changes three things:
1. **contact_history duplicates.** Gold counts the duplicates. BQ-006 gold is 875/566, silver gives 816/547, and BQ-011 rates shift slightly. To match gold, use `register_silver_views(con, raw_parity=True)` (or bronze).
2. **month_end_date.** The gold SQL for BQ-017 parses only 3 of the 4 formats, so it silently drops the MM/DD/YYYY rows. Silver parses all 4. To reproduce gold exactly, add `AND month_end_date_format <> 'MM/DD/YYYY'` (verified: matches gold 7.4/4.9/5.0/3.6/4.9/25.0/5.9). The correct answer includes them (auto_loan 8.2, card 4.9, chequing 4.6, mortgage 3.3, personal_loan 5.4, student_loc 25.0, unsecured_loc 5.5).
3. **Buckets.** `current_bucket` / `dpd_bucket` keep the **source** values, so BQ-035 on silver equals gold (33,639 / 25,389 / ...). The recomputed bucket for open cases gives round numbers: 1-30 = 35,000, 31-60 = 25,000, 61-90 = 16,000, 91-120 = 10,000, 121-150 = 6,000, 151-180 = 4,000. That is good evidence that the recomputed bucket is the true one. The trap note says "a strong answer recomputes", so consider giving both.
- Unchanged vs gold: BQ-004 (avg DPD by queue) and BQ-012 (card delinquency) are identical on silver.

## Known gaps / next steps

- Gold tables (`c360_customer`, `case_360`, `contact_events`) are not built here. They need `identity/` output (crosswalk). Survivorship should drop `soft_deleted` CRM rows and use `current_bucket_recomputed`.
- The customers name/DOB/phone/postal standardisation lives in `identity/`. Silver keeps those raw on purpose.
- The `dq_flags` vocabulary is free text in SPECS. If gold needs a `dq_status`, derive it from `len(dq_flags) > 0`.
- The external materialisation writes one all-NULL row when a quarantine model is empty. The DQ register filters `quarantine_reason IS NOT NULL`.
- dbt tests are all `severity: warn` on purpose, so the build always completes. The warning counts feed the DQ report.
- `transactions` has 7 rows identical except `txn_id`. They are kept and listed for review.
