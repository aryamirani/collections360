# HANDOFF: read this first

Living handoff doc for **Collections360** (team TooManyCooks, CIBC hackathon build phase). If you are a teammate's AI assistant picking up this repo, read this file, then `PLAN.md` §6 for your layer, then `docs/handoff/<area>.md` for anything you build on.

**Deadline: 4 Oct 2026, 9:00 PM IST. Commits after that are ignored.** The extra benchmark questions drop at 7:00 PM IST on 4 Oct.

---

## 0. Quickstart (fresh clone → working system)

```bash
gh repo clone aryamirani/collections360 && cd collections360
gh auth login            # if not already: needed to pull the prebuilt data release
make bootstrap           # env + raw (HuggingFace) + prebuilt gold/identity/dq (release) + local silver + L2 cache
cp .env.example .env     # then set ANTHROPIC_API_KEY (Layer 2 LLM path, Layer 3 text extraction)
make test                # ~170 tests
make app                 # Streamlit on :8501 (role selector in the sidebar)
make api                 # FastAPI on :8000 (/docs)
```

- **Where the data comes from** (you get all of it from `make bootstrap`; nothing is copied from Arya's laptop):

  | Data | Source | Size / time |
  |---|---|---|
  | Raw dataset (`maple_data/`) | organisers' public HuggingFace dataset, downloaded by `make data-raw` | 2.3 GB zip, ~1 min |
  | `data/gold`, `data/identity`, `data/dq`, `data/quarantine` | **prebuilt**, GitHub release `data-v1` on this repo, pulled by `make data-pull` (needs `gh auth login` + repo access) | ~1.1 GB in 48 MB chunks, checksummed |
  | `data/silver` (31 tables) | **built locally** from raw by `make bronze silver`. Not published: 3 GB is too slow to upload from our network | ~10 min |
  | `data/cache/insight` (Layer 2) | built locally by `make insight-cache` | ~1 min |

- **Your local silver should match Arya's.** It is built only from the raw files and fixed rules: the one de-duplication breaks ties on the unique `contact_id`, exact duplicates are identical rows, and the silver code uses no clock or randomness. Only metadata columns like `_extract_ts` differ. *This was checked by reading the code, not yet by a side-by-side rebuild. Quick check: `make test` and `make contract-check` should pass, and silver row counts should match `docs/handoff/layer1_silver.md`.*
- If the release isn't reachable, `make bootstrap` falls back to `make rebuild`: everything from raw (~25 min), including identity resolution (Splink, seeded).
  - The only expected difference after a full rebuild is the identity `linked_at` timestamp.
  - Rebuilding identity yourself can in principle move a borderline match, because of floating-point order in multithreaded runs. Prefer the published identity/gold so everyone shares the same `golden_customer_id`s.
- Check what's published: `make data-status`. Republish after changing gold/identity/dq: `make data-push`.
- `make help` lists every target. All targets use `uv` (Python 3.12).

## 1. Who owns what / status

| Layer | Owner | Status |
|---|---|---|
| 1. Data Product Factory | Arya | **Done.** Bronze → silver (dbt) → gold C360, identity resolution + steward feedback, DQ report, drift monitor, data contract |
| 2. Insight and NLP | Arya | **Done.** Dev 20/21 with the LLM (gpt-oss-120b on DeepInfra), 17/21 offline. p50 ~4.5 s / p95 ~10 s. Per-role rules. `submission/benchmark_answers.csv` covers all 35 questions |
| Glue: governance, contract, API, app, CI | Arya | **Done.** Placeholders wired for Naman and Shardul |
| 3. Feature Store (structured + text features, Feast, parity test, LLM text extraction) | **Naman** | **Ready to start.** See §5 |
| 4. Models and Decisioning (guardrail, hardship safeguard, models, optimiser, explanations, review, backtest) | **Shardul** | **Ready to start.** See §6 |

## 2. Rules (non-negotiable)

- **No protected attributes in decisions:** gender, marital status, citizenship, household, newcomer, accessibility, vulnerability, accent, plus proxies (age/age_band, FSA/postal, `fsa_income_index`, `urban_rural`, child-benefit/pension flags, salutation, voice features…).
  - The authoritative list is `governance/column_tags.yaml`: 18 protected, 47 proxies, 65 columns with `decision_allowed: no`.
  - Protected columns may be used **only** for offline fairness tests (`model_risk` role).
- Every decision shown to an agent has a plain-English reason. A human can review anything that affects a customer. Financial hardship must be flagged (it can lower pressure, never raise it).
- **Commits:** plain messages, **no Claude/AI co-author lines** (AI usage is disclosed in the README at the end). Each teammate commits their own work under their own GitHub account.
- **Never commit data** (`maple_data/`, `data/`, `dist/` are gitignored). Publish gold/identity/dq through the release (`make data-push`).
- "Today" is the snapshot date **2026-09-28** everywhere, never the wall clock.

## 3. Environment and machine notes

- Python 3.12 via `uv` (`uv sync`). LLM models: `claude-sonnet-5-5` (reasoning/SQL) and `claude-haiku-4-5` (bulk extraction; use the Batches API).
- **8 GB laptop limits:** DuckDB `memory_limit` 3 GB or less, threads 4 or fewer. Develop on samples and run full-data jobs one at a time.
- **DuckDB locking:** layers exchange data through **Parquet under `data/`**. Only dbt writes `data/warehouse.duckdb`. Everyone else uses in-memory DuckDB over Parquet.
- **dbt** must be run from the repo root (`uv run dbt build --project-dir dbt --profiles-dir dbt`).
- **Optional:** Arya's IIIT Ada HPC (`ssh ada`, Slurm `-A research -p u22`, project at `~/c360` with the raw data and venv). It is only reachable on the campus network, and the Mac↔Ada link is slow, so use it only for jobs whose inputs are already there.

## 4. Data products (what exists under `data/`)

| Path | What | Key columns / notes |
|---|---|---|
| `maple_data/maple_collections_release/` | raw release (31 tables, transcripts, docs, labels, dictionary) | read ids as text; see §8 traps |
| `data/silver/<table>.parquet` (31) | typed, deduped, drift-mapped; **source column names** | `dq_flags VARCHAR[]` per row; unified `channel`; `*_recomputed` buckets; padded CIFs. Reader: `ingest/views.py::register_silver_views(con)` |
| `data/quarantine/` | rows held back (127,526 re-keyed duplicate contacts) | `quarantine_reason`, `duplicate_of_key` |
| `data/identity/identity_crosswalk.parquet` | source key → `golden_customer_id` | `system` ∈ crm/cards/lending/core/collections, `source_key`, `match_prob`, `rule` |
| `data/identity/account_crosswalk.parquet` | `account_id` → `golden_customer_id` | joins account-keyed tables directly |
| `data/identity/golden_summary.parquet`, `steward_queue.parquet` | per-customer match summary; 6,103 review items | `min_match_confidence`, `what_differs` |
| `data/gold/c360_customer.parquet` | **golden C360**: 1,017,474 rows, contract `contracts/c360_customer.yaml` | consents (most restrictive), `contact_restrictions`, exposure, worst DPD, open case/PTP, bureau, hardship, `field_lineage`, `dq_status` |
| `data/gold/case_360.parquet` | 367,229 cases with golden id + case state | guardrail inputs: case flags, bucket, queue, strategy/test cell |
| `data/gold/contact_events.parquet` | 2.56M deduped contacts with golden id | unified `channel`, outcomes, RPC, PTP |
| `data/dq/` | `dq_issues.parquet` (58 checks), `profile.parquet` | rendered to `docs/data_quality_report.md` |

**Joins:**
- CRM-keyed rows: `system='crm' AND source_key=crm_customer_id`
- Bureau / external: `system='core' AND source_key=lpad(bank_subject_ref,10,'0')`
- Accounts: via `account_crosswalk`

## 5. Naman: Layer 3 (Feature Store) starting point

Brief: `PLAN.md` §6 "Layer 3" + "Layer 3 text features". The interface contract is in `docs/handoff/glue.md` §5.

1. **Feature list:** write `features/feature_list.yaml` (`features:` list; each entry has `feature_name, entity, family, source: [table.column], decision_allowed: yes|safeguard_only|no, owner`).
   - CI (`tests/test_governance.py`) blocks protected/proxy sources and requires hardship-derived features to be `safeguard_only`.
2. **Structured features** come from **history tables only**, as-of the decision date: `account_monthly_snapshot` (quarter-end snapshots), `contact_history`/`contact_events`, `promises_to_pay`, `bureau_history`, `salary_credit_history`, `transactions`, `card_statements`, `loan_instalments`. Use silver Parquet.
   - **Never use current-state case columns for training** (leakage).
3. **Text features:** use `agent_notes` (760k) + `call_transcripts` (25k, JSON turns in `files/transcripts/`).
   - Evaluate on `labels/agent_notes_labels_public_500.csv` and `labels/call_transcripts_labels_public_500.csv`.
   - Layer 2 already has a rule-based transcript fact extractor that matches 400/500 public labels: `insight/case_lookup.py`. Reuse it.
   - Write `data/features/text_insights.parquet` (`note_id, case_id, golden_customer_id, hardship_prob, evidence_quote, stated_reason, ptp_amount, ptp_date, dispute, complaint, cease_request, sentiment, extractor_version, note_ts`).
4. **Serving:** offline store (Parquet) + online store (SQLite) with **one feature definition**, plus a parity test.
5. **Hook back into gold:** join `text_insights` into the gold C360 hardship evidence (`dbt/models/gold/int_c360_activity.sql`; ask Arya or edit it carefully).
6. Makefile target `features` runs `features/build.py` if present.

## 6. Shardul: Layer 4 (Models and Decisioning) starting point

Brief: `PLAN.md` §6 "Layer 4". The interface contract is in `docs/handoff/glue.md` §6.

1. **Recommendation function:** create `decisioning/nba.py` with `recommend(case_id, as_of) -> NBAResponse` (model in `api/schemas.py`). The API `/nba/{case_id}` and the Streamlit agent desktop pick it up automatically and stop showing the placeholder.
2. **Optional plug points:** `decisioning/plan.py: nightly_plan(team_id)` (team-lead approval page), `decisioning/review.py: supervisor_queue()`, `decisioning/replay.py: replay(entry)`.
   - The decision log is append-only: `api.decision_log` → `data/decisions/decision_log.jsonl`.
   - `ACTION_CATALOGUE` (pressure level 0–5) supports the monotone hardship test.
3. **Guardrail inputs** are in gold `c360_customer` (consents, `contact_restrictions`, permitted hours, language) and `case_360`. Capacity: `agent_shifts`, `channel_capacity`. Costs: `unit_cost_cad`. Baseline: `nba_recommendation_last`, `model_scores`. Randomised cells: `collections_cases.assignment_method/test_cell`.
4. **Training features** come from Naman's offline store (agree on the entity/as-of keys with him). Labels: cure within 30 days of `case_open_date` (see PLAN.md primary metric).
5. **Your UI areas:** the NBA card on the agent desktop, Team lead, Supervisor, and the Audit → fairness tab. Makefile targets: `train`, `nba`.

## 7. Arya: remaining items

- [x] README (`README.md`) + final architecture diagram (`docs/architecture.png/.pdf`, source `docs/architecture_src/draw.py`)
- [x] Layer 2 per-role enforcement (`insight/roles.py`), latency harness (`eval/latency.py`)
- [x] Steward decisions fed back into identity (`make identity-steward`), drift monitor (`make drift`, `docs/drift_report.md`)
- [x] LLM provider: DeepInfra (OpenAI-compatible) with a disk cache + hard spend cap. Details below
- [x] Layer 2 latency: model `openai/gpt-oss-120b-Turbo` (reasoning low); router skipped when the rules are confident. p50 ~4.5 s, p95 ~10 s
- [x] All 35 benchmark questions answered with the LLM and committed (`submission/benchmark_answers.csv`), 6 refusals; README + diagram updated with the model
- [ ] 4 Oct 19:00: `make benchmark QUESTIONS=<new file>` on the extra questions; commit before 20:30
- [ ] Join Naman's `text_insights` into gold; deck + video (team)

**LLM provider (Layer 2):**
- There is no Anthropic key. Arya's **DeepInfra** key is in Arya's local `.env` only, with about $4 of credit. **Don't burn it.**
- Provider order: `ANTHROPIC_API_KEY`, then `DEEPINFRA_API_KEY`, then offline (rules + certified templates).
- Default model `openai/gpt-oss-120b-Turbo` (fast and cheap; DeepSeek-V4-Flash was 15–60 s per call on DeepInfra); override with `INSIGHT_LLM_MODEL`.
- Every response is cached in `data/cache/llm/`, so re-runs are free. Spend is logged in `data/llm_spend.json`, with a hard cap `LLM_BUDGET_USD` (default 2.50). Over the cap, Layer 2 falls back to offline answers.
- Force offline: `INSIGHT_OFFLINE=1`. Tests never make real calls.
- Teammates without a key get the offline path, which still works end to end.

## 8. Key facts about the data (read before writing SQL)

- **Five source systems, no shared key:**
  - CRM `customers.crm_customer_id` (1.02M records for 1M people)
  - Cards `card_accounts.src_customer_ref`
  - Lending `loan_accounts.src_customer_ref`
  - Core banking 10-digit CIF (`deposit_accounts.src_customer_ref`, `external.bank_subject_ref`, `bureau_history.bank_subject_ref`)
  - Collections `collections_cases.coll_customer_ref` (= CRM id), plus `crm_customer_id` on contact_history, promises_to_pay and agent_notes
- **Raw-data gotchas:**
  - Read ids as text: 156,837 deposit CIFs lost their leading zeros (silver re-pads them).
  - `NA` is a real outcome code, and notes contain literal `N/A`.
- **Benchmark traps:**
  - `contact_history.channel` moved to `channel_v2` from 26 Sep: use `coalesce(channel_v2, channel)` (silver's `channel` is already unified).
  - `account_monthly_snapshot.month_end_date` comes in 4 formats (silver parses all of them).
  - `dpd` is missing in ~8% of rows and the bucket is inconsistent with `dpd` in ~4% (silver adds `*_recomputed`).
  - Superseded document versions exist; the current version wins.
  - FSA is a planted proxy.
- **Organiser gold answers use RAW semantics** (they include duplicate contacts and skip the MM/DD date rows). Layer 2's scored path uses raw-parity views, and the DQ-corrected figure goes in the caveat.
- **Benchmark files:**
  - `data/benchmark_questions.csv`: 35 questions, dev/test split.
  - `labels/benchmark_dev_answers.csv`: gold answers + SQL for the dev questions.
  - `labels/benchmark_answers_template.csv`: the submission format.

## 9. Log (newest first)

- **4 Oct ~02:00.** Layer 2 is final for now: gpt-oss-120b on DeepInfra, dev 20/21, ~5 s typical answer. Fixed BQ-014 (outcome window measured from the assignment date) and BQ-015 (small-group suppression only for groups that could identify people). Benchmark CSV regenerated. LLM spend $0.35 of the $2.50 cap. 345 tests pass.
- **4 Oct ~01:10.** README and architecture diagram are final. Layer 2 now enforces per-role rules and runs on DeepInfra with a spend cap: dev 20/21, $0.04 spent. Steward decisions feed back into identity (`make identity-steward`), and the drift monitor (`make drift`) flags INC-0923, REL-0926 and INC-0914. 316 tests pass.
- **3 Oct ~20:30.** Made the repo self-contained. `make bootstrap` gets raw data from HuggingFace, prebuilt gold/identity/dq from GitHub release `data-v1` (48 MB chunks, because the upload link is slow and flaky), and builds silver locally (deterministic). This doc was restructured for handover. Stashed (`git stash list`): an unfinished, untested steward-feedback change to `identity/` from a stopped agent.
- **3 Oct ~19:15.** Gold built (`c360_customer`, `case_360`, `contact_events`). Contract Q1–Q10 pass, pytest 169 passed. API and app serve from gold. Details in `docs/handoff/layer1_gold.md`.
- **3 Oct ~18:30.** Glue done: governance tags/roles/views, `contracts/c360_customer.yaml`, FastAPI, Streamlit (6 pages), Makefile, CI (green, blocking). Details in `docs/handoff/glue.md`.
- **3 Oct ~18:10.** Layer 2 built: `insight.answer(question, role)`. Offline dev score 17/21 (5/8 held out). All 12 dev gold SQL reproduce exactly. Details in `docs/handoff/layer2_insight.md`.
- **3 Oct ~17:45.** Bronze + silver + DQ done: 31 tables, 68M rows, dbt PASS 168 / ERROR 0, 45 DQ issues with counts. Details in `docs/handoff/layer1_silver.md`.
- **3 Oct ~17:40.** Identity resolution done: 3.2M records → 1,017,474 golden ids. Auto-link precision 99.961%, recall 99.739%. Demo customer `GC-00002938E115` (all 5 systems). Details in `docs/handoff/layer1_identity.md`.
- **3 Oct 14:30–16:50.** Stalled by the Claude usage limit. Earlier (12:50–13:50) paused for a network drop.
- **3 Oct 12:50.** Repo created, dataset downloaded, env set up; parallel L1/L2/glue workstreams started.
