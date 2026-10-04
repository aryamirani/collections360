# Layer 3 handoff: feature store (structured + text features, one definition)

Owner: Layer 3 (built with an AI assistant in Arya's session, 4 Oct). Code: `features/`. Tests: `tests/test_features_*.py`.
Outputs (gitignored): `data/features/`.

**Organiser requirement:** "Features from structured data and from text or voice. One definition used for both
training and live scoring." Covered by: 92 structured + 15 text features in one registry (`features/definitions.py`),
an offline training set and an online SQLite store both computed by the same function, and a parity test.

## Status (4 Oct, ~03:30 IST): built and tested on the full data

| Output | What | Rows |
|---|---|---:|
| `data/features/offline/training_set.parquet` | one row per case at case open: keys, labels, metadata, split, 111 features (4 Oct: + payroll_employer_match, pay_frequency_mismatch, ptp_on_contact_90d, refused_on_contact_365d) | 367,229 |
| `data/features/online.sqlite` (table `online_features`, `meta`) | latest feature vector for every OPEN case at 2026-09-28 | 96,000 |
| `data/features/offline/serving_snapshot.parquet` | the same online rows as Parquet (for batch scoring / audit) | 96,000 |
| `data/features/text_insights.parquet` | one row per agent note / call transcript with extracted facts | 760,594 notes + 25,000 calls |
| `data/features/text_eval.json` | text extractor P/R vs public labels, EN/FR, vs keyword baseline | |
| `data/features/offline/feature_manifest.json` | versions, registry hash, as-of rule, splits, row counts, label rates, timings, feature list | |
| `data/features/payroll_employer_match.parquet` | payroll descriptor vs declared employer match flag per (golden id, descriptor) | 60,926 |
| `features/feature_list.yaml` (committed) | every feature with entity, family, source columns, decision_allowed, owner, comparison_only (generated from the registry) | 111 |

- **Full build: ~60 s** on the 8 GB Mac (text ~45 s, offline ~7 s, online ~8 s); DuckDB 2.5 GB / 3 threads.
- **Tests:** `tests/test_features_registry.py` (7: governance, YAML in sync, point-in-time on synthetic data),
  `tests/test_features_text.py` (24: EN/FR, negation, mojibake, evidence quotes, promise dates, transcripts),
  `tests/test_features_parity.py` (3: online == offline on 200 open cases, training rows reproduce, latency;
  module-level skip without data). All pass. `make test-governance` passes (51).
- **Parity result:** 200 open cases x 107 features recomputed offline at as_of 2026-09-28 == online values (0 mismatches);
  100 training rows recomputed at their own as_of == stored training set (0 mismatches). Online lookup ~0.1 ms per case
  (target < 50 ms).

## DQ fixes flowing into the features (4 Oct, afternoon)

The feature store now reads the corrected values from one place each (registry 111 features; `features/feature_list.yaml` regenerated):
- **Accent repair before text extraction** (`features/text_repair.py`, called from `features/text.py`): 4,636 agent notes had accented letters lost to U+FFFD ("parl\ufffd", "apr\ufffds"). Each U+FFFD takes the accented letter (é è ê à â ç ô î û ù ë ï) that makes the most frequent word in the clean notes (vocabulary of 1,988 words, built from the notes with no U+FFFD); a lone U+FFFD is "à"; no match falls back to "é". Result: 14,861 damaged words, 14,349 from the vocabulary, 511 standalone "à", **1 unresolved**. `text_insights.text_repaired` marks the 4,636 notes; the evidence quote of a repaired note is a substring of the repaired text. Clear-hardship notes went from 89,780 to 89,968; the public-label scores are unchanged (the evaluation applies the same repair). Tests: `tests/test_text_repair.py`.
- **Corrected contact times and outcome codes** come from gold `contact_events` (the dbt model is the single definition; Layer 4's timing module reads the same columns): `call_rpc_rate_daytime_365d` / `_evening_365d` use `contact_hour_local_corrected` (customer's own zone; the raw hour column was already right, the raw local timestamp was not); every RPC rate leaves out LM-on-an-answered-call rows (`outcome_inconsistency = 'left_message_but_answered'`, ambiguous) from numerator and denominator. New outcome features on `outcome_code_corrected`: `ptp_on_contact_90d` (RPC-NP with a promise counts as PTP, PTP without one as RPC-NP) and `refused_on_contact_365d`.
- **Payroll** (`features/payroll.py`, build step `payroll` -> `data/features/payroll_employer_match.parquet`; view `payroll_match`, family cashflow, decision_allowed yes): `payroll_employer_match` = the latest payroll credit's descriptor (before as_of, 120 days) matches the CRM employer_name (abbreviation-aware: each descriptor word abbreviates an employer word in order, else rapidfuzz token_set_ratio >= 85); `pay_frequency_mismatch` = the cadence of the credits (median gap) differs from the declared pay_frequency (biweekly and semi-monthly both "twice a month"; irregular or < 3 credits -> missing). Only the flag reaches the model: employer_name and raw_description are quasi-identifiers, listed as `comparison_only` in the feature list (governance/checks.py allows a decision_allowed=no quasi-identifier only there, never a protected attribute or proxy). Coverage: 46,840 training rows have a match value (99.998% match: descriptors agree with the declared employer once truncation is handled), 42,994 have a frequency value (0.66% mismatch). The declared employer / frequency are CRM values at the snapshot (no history in CRM).
- **declared_annual_income** is not a feature (rounded to 1,000 in 41% of rows: DQ-098), so no `income_rounded_flag` is needed.
- Parity re-run after the rebuild: see the status table above (online == offline, training rows reproduce).

## How to run

```bash
make features                                        # = uv run python -m features.build (list -> text -> offline -> online -> manifest)
uv run python -m features.build --sample 5000        # dev run, outputs under data/features/sample/ (never overwrites the real store)
uv run python -m features.build --steps offline,online   # re-use text_insights.parquet
uv run python -m features.build --steps list         # only regenerate features/feature_list.yaml (no data needed)
uv run python -m features.text --eval                # text evaluation only -> data/features/text_eval.json
uv run pytest -q tests/test_features_registry.py tests/test_features_text.py tests/test_features_parity.py
```

Needs Layer 1 outputs: `data/silver/*.parquet`, `data/gold/{case_360,contact_events}.parquet`,
`data/identity/{identity_crosswalk,account_crosswalk}.parquet` and the raw transcripts / labels under `maple_data/`.

## Design (what changed from PLAN.md and why)

- **No Feast.** PLAN §3 planned Feast (file offline store + SQLite online store) with "our own module with the same
  API" as the fallback. We took the fallback: Feast is heavy and version-fragile on Python 3.12, and its point-in-time
  join cannot express our windowed aggregates (e.g. "promises broken before as_of") without precomputing them anyway.
  We kept Feast's concepts:
  - **Entity:** `case_id` at a decision date `as_of_date`. Customer history is reached through the case's
    `golden_customer_id` (gold `case_360`), accounts through `data/identity/account_crosswalk.parquet`, bureau CIFs
    through `identity_crosswalk` (`system='core' AND source_key=lpad(bank_subject_ref,10,'0')`).
  - **Feature view:** `FeatureView` = one parameterised DuckDB SQL per family (11 views), with family, owner, lookback
    and source tables.
  - **Feature:** `Feature` = name, description, source columns, `decision_allowed` (yes / safeguard_only / no),
    fill value for "no history", dtype.
  - **Offline store:** Parquet. **Online store:** SQLite (primary key `case_id`). **Registry:** `features/definitions.py`,
    exported to `features/feature_list.yaml` for the governance CI.
- **One definition.** `definitions.compute_features(con, spine)` is the only code that computes values. The training
  set runs it on the training spine (as_of = case open), the online store on the serving spine (as_of = 2026-09-28,
  open cases), and `offline.compute_for(case_ids, as_of)` on any spine (parity test, replays).
  `feature_snapshot_id = fs-1.0.0:<registry hash>:<as_of>` changes whenever any definition changes.
- **Point-in-time rule (every view):** only rows with an event time strictly before `as_of_date`; a past event's
  outcome counts only if it was known before `as_of_date`:
  - a promise is kept/broken only if `status_ts < as_of` (otherwise it is open at as_of);
  - a loan instalment is paid only if `paid_date < as_of`;
  - card min-paid rates use statements whose due date is before as_of;
  - earlier cases count as cured / charged off only if `cure_date` / `outcome_date < as_of`;
  - SMS reply, payment-link click/payment and email click outcomes use contacts at least 7 days before as_of
    (the response could land after as_of);
  - salary months count only once the month has ended; account snapshots (quarter-ends only) only after month end.
  The synthetic-data tests in `tests/test_features_registry.py` pin this down (a promise created on the as_of day is
  invisible; one resolved after as_of is open).
- **Never features:** current-state case columns (`current_dpd`, `total_overdue`, `total_exposure`, `outcome`,
  `promises_*`, `contacts_last_7d`, `cure_*`, `dpd_at_day_*` ...). Only open-time case columns are read (`entry_dpd`,
  `entry_overdue`, `accounts_in_case_count`, `primary_product`, `case_open_reason`, `case_open_date`).
- **Never read:** protected attributes or proxies (`governance/column_tags.yaml`). Explicitly excluded:
  government-benefit transactions (`benefit_type` is a proxy: child benefit), `language_used`, interpreter flags,
  vulnerability flags, ASR/voice features, FSA/postal, age, province, `language_of_service`. A test scans the view SQL.
- **Hardship-derived features are `safeguard_only`** (6: `hardship_mentioned_contacts_90d`, `hardship_text_flag_90d`,
  `hardship_text_possible_90d`, `hardship_text_flag_365d`, `hardship_text_reason_last`, `distress_text_90d`).
  The text `stated_reason_text_last` only uses non-hardship notes, so it does not leak hardship into a `yes` feature.
- **Text extraction is rules, not an LLM** (PLAN §6 planned Haiku batch extraction). There is no Anthropic key and the
  DeepInfra budget is reserved for Layer 2; the notes are templated, so deterministic rules reach ~100% on the
  public labels and cost nothing. Presidio redaction was cut (PLAN marked it optional).
- **Memory:** in-memory DuckDB over Parquet, `memory_limit=2.5GB`, `threads=3`, spill to `data/tmp/features`
  (`L3_DUCKDB_MEMORY` / `L3_DUCKDB_THREADS` override). Text extraction streams notes in 100k batches to Parquet parts.

## Entities, labels and splits

- **Decision point (training):** case open, `as_of_date = case_open_date`, one row per case (367,229).
- **Decision point (serving):** `as_of_date = 2026-09-28` for the 96,000 open cases.
- **Label `cure_30d`** = `cure_flag AND days_to_cure <= 30` (from case open; PLAN primary metric). It is NULL when the
  30-day window is not fully observed (`case_open_date > 2026-08-28`, `label_mature = false`).
- **Other outcome columns (labels, never features):** `cure_any`, `days_to_cure`, `dpd_at_day_30`, `overdue_at_day_30`,
  `recidivism_flag`, `outcome`.
- **Metadata (not features, for backtests and slicing):** `case_open_date`, `split`, `assignment_method`
  (`random` = 40%, use these for the backtest vs the incumbent), `test_cell`, `strategy_code`, `primary_product`,
  `entry_bucket` (bucket at open, from `entry_dpd`), `nba_recommendation_last` (incumbent action),
  `is_open_at_snapshot`, `days_since_open`.

| split | case_open_date | rows | cure_30d rate | cure_any |
|---|---|---:|---:|---:|
| `pre_window` | < 2025-01-01 | 129,872 | 0.614 | 0.978 |
| `train` | 2025-01-01 .. 2026-04-30 | 103,103 | 0.586 | 0.952 |
| `valid` | 2026-05-01 .. 2026-06-30 | 38,036 | 0.361 | 0.576 |
| `test` | 2026-07-01 .. 2026-08-28 | 58,754 | 0.252 | 0.317 |
| `immature` | 2026-08-29 .. 2026-09-28 | 37,464 | NULL | NULL |

Why these cut-offs:
- `pre_window` is kept but should be excluded by default. Before 2025 the history tables are thin: account snapshots
  start 2023-12, bureau history 2023-10, and transactions / card statements are mostly 2025+. So features there are
  mostly NULL, a different distribution from serving.
- valid / test are the most recent mature months, as the brief suggested.

**Warning for Layer 4: the base rate shifts.** All 96,000 open cases were opened from April 2026 on. A case opened in
May–Aug that is still open has `cure_30d = false`, which is correct but means valid/test hold many "open-book" cases
(test: 40,136 still open, all 0; 18,618 closed, 80% cured within 30 days).
- A quick LightGBM sanity check on `decision_features()` (train → score) gave AUC 0.70 on train, 0.80 on valid and
  0.90 on test.
- Features separate the open book (higher hard inquiries, utilisation, overdue) much more than they separate cures
  among historical cases (univariate AUCs ~0.53 in train vs ~0.63–0.75 in test).
- This is not leakage: every feature is point-in-time, and the training rows reproduce at their own as_of. But report
  test AUC with this caveat, consider training on train+valid, and calibrate on the most recent months.

**Train / serve note:** training rows are at case open, serving rows are mid-case (as_of 2026-09-28). The definitions
are identical, but in-case activity (contacts and promises on the current case) is naturally 0 at open and non-zero
mid-case. The customer-level history windows (prior cases, 365-day contacts) carry most of the signal at open.
`case_dpd_asof` / `case_overdue_asof` are defined to work at any as_of (= entry values at open). If the model leans
on in-case activity, add extra decision points (e.g. open + 14 d) to the spine. `spine.adhoc_spine` and
`compute_for(..., as_of=...)` already support any as_of.

## Feature list (107; generated from the registry: `features/feature_list.yaml` has sources)

By family: delinquency 25 (case context 7, case history 7, account snapshots 11), payments 14, cashflow 14,
bureau 7, promises 10, contactability 22, text 15.
- 101 features are `decision_allowed: yes` (`definitions.decision_features()`). The 6 safeguard-only ones are listed
  above.
- Categorical (VARCHAR): `product`, `case_open_reason`, `hardship_text_reason_last`, `stated_reason_text_last`.
  Everything else is DOUBLE.
- Counts are filled with 0 when there is no history. Ratios, "latest" values and "days since" values stay NULL
  (LightGBM handles NULL natively).

**case_context** (family `delinquency`)

| feature | decision_allowed | description |
|---|---|---|
| `entry_dpd` | yes | Days past due when the case entered collections |
| `entry_overdue` | yes | Overdue amount (CAD) when the case entered collections |
| `accounts_in_case_count` | yes | Number of accounts in the case |
| `product` | yes | Primary product of the case (categorical) |
| `case_open_reason` | yes | Why the case opened: missed_payment / returned_pad / overlimit / manual (categorical) |
| `case_dpd_asof` | yes | DPD at as_of: latest DPD seen on a contact for this case + days since, else entry DPD + days since open (= entry_dpd at case open) |
| `case_overdue_asof` | yes | Overdue at as_of: latest overdue seen on a contact for this case, else entry overdue |

**case_history** (family `delinquency`)

| feature | decision_allowed | description |
|---|---|---|
| `prior_cases_total` | yes | Earlier collections cases of this customer (any product) |
| `prior_cases_365d` | yes | Earlier cases opened in the 365 days before as_of |
| `prior_cases_cured` | yes | Earlier cases cured before as_of |
| `prior_cure_rate` | yes | Cured / closed among earlier cases closed before as_of |
| `prior_avg_days_to_cure` | yes | Average days to cure of earlier cured cases |
| `prior_chargeoffs` | yes | Earlier cases charged off before as_of |
| `days_since_prev_case` | yes | Days since the previous case opened |

**account_delinquency** (family `delinquency`, lookback 366 d)

| feature | decision_allowed | description |
|---|---|---|
| `ams_worst_dpd_last` | yes | Worst DPD across the customer's accounts at the latest quarter-end before as_of |
| `ams_worst_dpd_prev` | yes | Worst DPD at the quarter-end before that |
| `ams_worst_dpd_slope` | yes | Change in worst DPD between the last two quarter-ends (+ = worsening) |
| `ams_max_dpd_12m` | yes | Max DPD over quarter-ends in the 12 months before as_of |
| `ams_times_30dpd_12m` | yes | Account-quarters at 30+ DPD in the 12 months before as_of |
| `ams_times_60dpd_12m` | yes | Account-quarters at 60+ DPD in the 12 months before as_of |
| `ams_revolving_util_last` | yes | Card + line of credit balance / limit at the latest quarter-end |
| `ams_debt_balance_last` | yes | Total balance of credit products at the latest quarter-end |
| `ams_paid_to_min_last` | yes | Payment made / minimum due at the latest quarter-end |
| `ams_overlimit_last` | yes | Accounts over limit at the latest quarter-end |
| `ams_days_since_snapshot` | yes | Age (days) of the latest quarter-end snapshot |

**loan_payments** (family `payments`, lookback 180 d)

| feature | decision_allowed | description |
|---|---|---|
| `loan_instalments_due_180d` | yes | Loan instalments due in the 180 days before as_of |
| `loan_paid_to_due_180d` | yes | Amount paid (before as_of) / amount scheduled, 180 days |
| `loan_unpaid_180d` | yes | Instalments due in 180 days and still unpaid at as_of |
| `loan_paid_late_180d` | yes | Instalments paid late (before as_of), 180 days |
| `loan_max_days_late_180d` | yes | Max days late of instalments paid before as_of, 180 days |
| `loan_nsf_180d` | yes | Pre-authorised debit (PAD) attempts returned NSF, 180 days |

**card_payments** (family `payments`, lookback 210 d)

| feature | decision_allowed | description |
|---|---|---|
| `card_statements_due_6m` | yes | Card statements with a due date in the 180 days before as_of |
| `card_min_paid_rate_6m` | yes | Share of those statements where the minimum was paid by the due date |
| `card_full_paid_rate_6m` | yes | Share paid in full |
| `card_paid_to_min_6m` | yes | Amount paid by due date / minimum due, 6 months |
| `card_util_last` | yes | Closing balance / credit limit on the latest statement before as_of |
| `card_dpd_at_statement_last` | yes | DPD on the latest statement before as_of |
| `card_cycles_delinquent_last` | yes | Cycles delinquent on the latest statement |
| `card_cash_advances_6m` | yes | Cash advances (CAD) on statements in the 180 days before as_of |

**cashflow_transactions** (family `cashflow`, lookback 180 d)

| feature | decision_allowed | description |
|---|---|---|
| `txn_payroll_90d` | yes | Payroll credits (CAD) in the 90 days before as_of |
| `txn_payroll_prev_90d` | yes | Payroll credits in days 91-180 before as_of |
| `txn_payroll_change_ratio` | yes | Payroll last 90 days / previous 90 days - 1 (income drop < 0) |
| `txn_days_since_payroll` | yes | Days since the last payroll credit (within 180 days) |
| `txn_debt_payments_30d` | yes | Loan + card payments out of deposit accounts, 30 days |
| `txn_outflow_90d` | yes | Debits (CAD), 90 days |
| `txn_inflow_90d` | yes | Credits excl. government benefits (CAD), 90 days |
| `txn_net_flow_90d` | yes | Inflow - outflow, 90 days |
| `txn_pad_debits_90d` | yes | Pre-authorised debits, 90 days |
| `txn_balance_last` | yes | Sum of the latest balance on each deposit account before as_of |

**cashflow_salary** (family `cashflow`, lookback 220 d)

| feature | decision_allowed | description |
|---|---|---|
| `salary_last_month_amount` | yes | Salary credits in the latest complete month before as_of |
| `salary_change_3m` | yes | Average of the last 3 months / previous 3 months - 1 |
| `salary_gap_months_6m` | yes | Months without the usual salary credit, last 6 months |
| `payroll_delay_days` | yes | Day of month of the latest first salary credit minus the average of the 6 months before (+ = paid later than usual) |

**bureau** (family `bureau`, lookback 730 d)

| feature | decision_allowed | description |
|---|---|---|
| `bureau_score_last` | yes | Latest bureau risk score before as_of |
| `bureau_score_6m_ago` | yes | Latest score pulled at least 180 days before as_of |
| `bureau_score_change_6m` | yes | Score change over ~6 months (- = deteriorating) |
| `bureau_util_last` | yes | Revolving utilisation on the latest bureau pull |
| `bureau_delinquent_trades_last` | yes | Delinquent trades on the latest pull |
| `bureau_hard_inquiries_6m_last` | yes | Hard inquiries in 6 months, latest pull |
| `bureau_days_since_pull` | yes | Days since the latest bureau pull |

**promises** (family `promises`, lookback 1095 d)

| feature | decision_allowed | description |
|---|---|---|
| `ptp_count_365d` | yes | Promises made in the 365 days before as_of |
| `ptp_kept_count` | yes | Promises kept (fully or partly) before as_of |
| `prior_broken_ptp_count` | yes | Promises broken before as_of (3 years) |
| `ptp_kept_ratio` | yes | Kept / (kept + broken) among promises resolved before as_of |
| `ptp_broken_90d` | yes | Promises that broke in the 90 days before as_of |
| `ptp_open_count` | yes | Promises still open at as_of |
| `ptp_open_amount` | yes | Amount (CAD) of promises open at as_of |
| `ptp_open_days_to_due` | yes | Days from as_of to the earliest open promise's due date |
| `ptp_last_to_overdue_ratio` | yes | Promise amount / overdue at creation, latest promise |
| `ptp_days_since_last` | yes | Days since the latest promise was made |

**contactability** (family `contactability`, lookback 365 d)

| feature | decision_allowed | description |
|---|---|---|
| `contacts_out_7d` | yes | Outbound contacts (all channels) in the 7 days before as_of |
| `contacts_out_30d` | yes | Outbound contacts, 30 days |
| `contacts_out_90d` | yes | Outbound contacts, 90 days |
| `contacts_inbound_90d` | yes | Customer-initiated contacts (inbound call / IVR / chat), 90 days |
| `call_attempts_90d` | yes | Outbound call attempts, 90 days |
| `call_rpc_rate_90d` | yes | Right-party-contact rate of outbound calls, 90 days |
| `call_rpc_rate_daytime_365d` | yes | RPC rate of outbound calls before 17:00 local, 365 days |
| `call_rpc_rate_evening_365d` | yes | RPC rate of outbound calls from 17:00 local, 365 days |
| `rpc_count_365d` | yes | Right-party contacts (any channel), 365 days |
| `days_since_rpc` | yes | Days since the last right-party contact (within 365 days) |
| `sms_reply_rate_365d` | yes | Replies / delivered SMS (contacts >= 7 days before as_of) |
| `payment_links_sent_365d` | yes | Payment links sent (>= 7 days before as_of) |
| `link_click_rate_365d` | yes | Payment-link click rate |
| `link_payment_rate_365d` | yes | Payment-link click -> payment rate (the honest digital signal; opens are inflated by Apple MPP) |
| `email_click_rate_365d` | yes | Email click rate among delivered emails (clicks, not opens) |
| `payments_on_contact_90d` | yes | Contacts where a payment was taken, 90 days |
| `payment_amount_on_contact_90d` | yes | Amount paid on contacts (CAD), 90 days |
| `disputes_raised_365d` | yes | Contacts where a dispute was raised, 365 days |
| `complaints_raised_365d` | yes | Contacts where a complaint was raised, 365 days |
| `cease_requested_365d` | yes | 1 if the customer asked to stop contact in the 365 days before as_of |
| `callbacks_requested_30d` | yes | Callbacks requested by the customer, 30 days |
| `hardship_mentioned_contacts_90d` | safeguard_only | Contacts where the agent coded a hardship mention, 90 days (safeguard only: may lower pressure, never raise it) |

**text** (family `text`, lookback 365 d)

| feature | decision_allowed | description |
|---|---|---|
| `text_docs_90d` | yes | Agent notes + call transcripts in the 90 days before as_of |
| `hardship_text_flag_90d` | safeguard_only | 1 if a note/call in 90 days states a concrete hardship cause (job loss, reduced hours, illness, separation, rate reset, disaster...) |
| `hardship_text_possible_90d` | safeguard_only | Notes/calls with possible hardship language ('money is tight'), 90 days |
| `hardship_text_flag_365d` | safeguard_only | 1 if a concrete hardship cause was stated in 365 days |
| `hardship_text_reason_last` | safeguard_only | Latest stated hardship reason (categorical) |
| `distress_text_90d` | safeguard_only | Notes/calls where the customer was distressed (crying, anxious), 90 days |
| `dispute_text_90d` | yes | Notes/calls raising a dispute (charge, late fee, payment not applied, fraud), 90 days |
| `complaint_text_90d` | yes | Notes/calls where the customer wants to complain, 90 days |
| `cease_request_text` | yes | 1 if a note/call in 365 days records a request to stop contact |
| `insolvency_text_365d` | yes | 1 if bankruptcy / consumer proposal was mentioned in 365 days |
| `broken_promise_language` | yes | Notes/calls with weak promise language ('maybe $X, not sure', 'will try to pay'), 90 days |
| `refusal_text_90d` | yes | Notes/calls where the customer refuses to pay, 90 days |
| `ptp_text_90d` | yes | Notes/calls with a promise amount, 90 days |
| `negative_sentiment_text_90d` | yes | Notes/calls with hostile or frustrated sentiment, 90 days |
| `stated_reason_text_last` | yes | Latest non-hardship stated delay reason: forgot / payroll_timing / travel / bank_error / dispute / refuses / other (categorical) |

## Text features (`features/text.py`, no LLM)

**What is extracted, per note / call:**
- `source` (agent_note / call_transcript), `source_id`, `case_id`, `crm_customer_id`, `golden_customer_id` (via
  `case_360`, falling back to the CRM crosswalk; 100% resolved), `ts`, `language`, `note_type`
- `hardship_flag` (= level `clear`), `hardship_level` (none / possible / clear), `hardship_reason`
- `hardship_evidence_quote`: an exact substring of the note or customer turn
- `stated_reason`, `ptp_amount`, `ptp_date`, `dispute_flag`, `dispute_type`, `complaint_flag`, `cease_request_flag`,
  `insolvency_flag`, `weak_promise_flag`, `refusal_flag`, `sentiment`, `extractor_version` (`text-rules-1.0`)

**How notes are matched (760,594, EN + FR + mixed):**
- Matching runs on a same-length normalised copy of the note (lower case, accents stripped, mojibake `U+FFFD` → `e`),
  so a match span maps back to the original. That is how the evidence quote stays an exact substring.
- **Hardship (`clear`)** needs a concrete cause stated by the customer, e.g. "position eliminated in May",
  "shifts cut at Boreal since Apr", "heures coupées à l'usine", "mis à pied en juil.", "house flooded".
- **Not hardship evidence:** agent codes such as "refer to hardship team" or "cust vulnerable - financial hardship".
  The labels agree.
- **`possible`** covers "money is tight", "c'est serré ce mois-ci" and similar.
- **Negation:** a cause preceded by a negation within 25 characters ("not unemployed") is ignored.
- **Promise dates** are resolved from the note date: "Aug 15", "the 9th" (next occurrence), "Thursday" (next weekday),
  and FR "le 2" / "18 juil.". "next payday" gives an amount with no date.
- **System notes** produce no facts.

**How transcripts are handled (25,000):**
- We import Layer 2's `insight.case_lookup.rules_extract` rather than copying it. It gives hardship, reason, dispute,
  promise, complaint, insolvency and cease.
- `_transcript_supplement` adds two things on top:
  - the note cause phrases applied to customer turns ("My pay got cut in Apr", "on medical leave", "split with my
    partner", "salaire a été réduit");
  - FR confirmations with decimal points ("un paiement de 578.52 $ le 23 juin") and amount-only promises.
- We also add the evidence quote (the customer sentence), sentiment (customer per-turn `sentiment_score` +
  keywords), the stated reason, and the weak-promise and refusal flags.

**How they become features:** the `text` view aggregates per customer with `ts < as_of`:
- 90-day counts / flags: `hardship_text_flag_90d`, `dispute_text_90d`, `broken_promise_language` (weak promise
  language), `cease_request_text` (365 d) and others.

**Evaluation** on the organisers' public labels (`labels/agent_notes_labels_public_500.csv`,
`labels/call_transcripts_labels_public_500.csv`). Full numbers per field and EN / FR are in
`data/features/text_eval.json`. P / R, with the keyword baseline in brackets:

| field | notes EN (421) | notes FR (79) | calls EN (426) | calls FR (74) |
|---|---|---|---|---|
| hardship clear | 1.00 / 1.00 (0.71 / 0.95) | 1.00 / 1.00 (1.00 / 0.80) | 0.99 / 1.00 (0.71 / 0.44) | 1.00 / 1.00 (1.00 / 0.19) |
| hardship any (clear+possible) | 1.00 / 1.00 (0.91 / 0.90) | 1.00 / 1.00 (1.00 / 0.50) | 0.97 / 1.00 (0.99 / 0.50) | 0.92 / 0.90 (1.00 / 0.18) |
| dispute | 0.88 / 1.00 (1.00 / 0.71) | 0.50 / 1.00 (0.50 / 1.00) | 1.00 / 1.00 (– / 0.00) | 1.00 / 1.00 (– / 0.00) |
| complaint | 1.00 / 1.00 (1.00 / 0.80) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| cease request | 1.00 / 1.00 (0.50 / 1.00) | n/a (0 positives) | 1.00 / 1.00 (0.19 / 1.00) | n/a |
| insolvency | 1.00 / 1.00 (1.00 / 0.80) | n/a | 1.00 / 1.00 (– / 0.00) | 1.00 / 1.00 |
| promise mentioned | 1.00 / 0.99 (0.99 / 0.81) | 1.00 / 0.97 (0.97 / 1.00) | 1.00 / 0.99 (0.98 / 0.59) | 1.00 / 0.96 (0.91 / 1.00) |

Overall:
- **Notes:** hardship level accuracy 1.00, reason accuracy 1.00 on true positives, evidence quote exact match 1.00,
  promise amount match 1.00 (within max($1, 1%); notes round amounts), promise date match 0.88, sentiment
  accuracy 0.70, stated reason accuracy 0.90.
- **Transcripts:** hardship level accuracy 0.97, evidence exact match 0.99, promise amount 1.00, promise date 0.98,
  sentiment 0.72, stated reason 0.55.
- **Caveat:** the rules were written while looking at these public labels (there is no held-out label set), so the
  numbers are in-sample. The notes are generated from a small set of templates (we checked the clause vocabulary
  over all 760k notes), which is why rules generalise. The two hardship false positives on calls are customers
  describing a family member's illness, labelled `possible`.
- Sentiment (cooperative vs neutral is often not observable from the text) and transcript stated reason are the weak
  fields. No decision feature uses sentiment except `negative_sentiment_text_90d` (hostile / frustrated).

On the full data: hardship `clear` in 89,780 notes and 8,596 calls; `possible` in 38,494 notes and 1,913 calls;
196k promises with an amount. 32,034 of the 96,000 open cases have `hardship_text_flag_90d = 1`.

## Interface for Layer 4

```python
from features.offline import load_training_set, compute_for
from features.online import get_online_features, online_meta
from features import definitions as d

df = load_training_set(splits=["train", "valid", "test"])   # pandas; columns below
X_cols = d.decision_features()           # 101 'yes' features (no safeguard-only, no protected/proxy)
cat_cols = d.categorical_features()      # ['product', 'case_open_reason', 'hardship_text_reason_last', 'stated_reason_text_last']
y = df["cure_30d"]                       # bool; NULL only in split 'immature'

feats = get_online_features("CS-2026-629664")   # dict: case_id, as_of_date '2026-09-28', golden_customer_id,
                                                # feature_snapshot_id, + all 107 features ({} if not an open case)
online_meta()["feature_snapshot_id"]            # 'fs-1.0.0:<registry hash>:2026-09-28' -> NBAResponse.feature_snapshot_id
compute_for(["CS-..."], as_of=date(2026, 9, 28))  # same registry at any as_of (replay); as_of=None -> case open
```

**Training-set columns:**
- **keys:** `case_id`, `as_of_date`, `golden_customer_id`
- **labels:** `cure_30d`, `cure_any`, `days_to_cure`, `dpd_at_day_30`, `overdue_at_day_30`, `recidivism_flag`,
  `outcome`, `label_mature`
- **metadata:** `case_open_date`, `split`, `assignment_method`, `test_cell`, `strategy_code`, `primary_product`,
  `entry_bucket`, `nba_recommendation_last`, `is_open_at_snapshot`, `days_since_open`
- **features:** the 107 in the table above

**Safeguard features for the hardship safeguard (S2):** `hardship_text_flag_90d` plus `text_insights` evidence
(`hardship_evidence_quote`, `source_id` = note id / transcript id) for `HardshipInfo.evidence_quote` / `evidence_ref`.
Read the latest one with `ts < as_of` from `data/features/text_insights.parquet` (golden_customer_id or case_id).
These may only lower pressure (monotone test).

## Gaps / next steps

- **N8: done (commit c1fb5fc).** `text_insights` is a dbt source; gold `c360_customer` now carries text hardship (`hardship_source` = `text_note`/`text_call`, `hardship_evidence_quote`) and a `cease_requested_text` review flag. 5,410 customers gained `hardship_flag` from text. Republish with `make data-push` after Layer 4's final changes.
- Optional: more decision points per case (open + 14 d) if Layer 4 wants mid-case training rows (see train / serve
  note).
- `transactions.returned_flag` is never true in this release, so NSF / PAD failures come from
  `loan_instalments.pad_result` only.
- `entry_dpd` is 1 for nearly every case (synthetic). It is harmless but carries no signal.
- Text rules are in-sample on the public labels. If the organisers release more labels, re-run
  `uv run python -m features.text --eval`.
