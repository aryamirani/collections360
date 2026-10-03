# HANDOFF: read this first

This is the living handoff doc for **Collections360** (team TooManyCooks, CIBC hackathon build phase). If you are a teammate's AI assistant picking up this repo, read this file, then `PLAN.md`, then the area notes in `docs/handoff/` for the layer you are working on.

**Deadline: 4 Oct 2026, 9:00 PM IST. Commits after that are ignored.** Extra benchmark questions drop at 7:00 PM IST on 4 Oct.

---

## 1. Who owns what

| Layer | Owner | Status |
|---|---|---|
| 1. Data Product Factory (bronze/silver/gold, identity resolution, DQ report, data contract) | Arya | **done** (see `docs/handoff/layer1_*.md`) |
| 2. Insight and NLP (scope guard, NL→SQL, RAG, `run_benchmark.py`) | Arya | **built; LLM runs pending the API key** (see `docs/handoff/layer2_insight.md`) |
| Glue (governance tags, secure views, app shell, API interfaces, CI) | Arya | **done** (see `docs/handoff/glue.md`) |
| 3. Feature Store (structured + text features, Feast, parity test, LLM text extraction) | **Naman** | not started: picks up from this doc |
| 4. Models and Decisioning (guardrail, hardship safeguard, LightGBM, optimiser, explanations, human review, backtest) | **Shardul** | not started: picks up from this doc |

The full task list per layer is in `PLAN.md` §6, and the timeline is in §7.

## 2. Rules (non-negotiable)

- **No protected attributes in decisions:** gender, marital status, citizenship, household, newcomer, accessibility, vulnerability, accent, plus our proxies: age/age_band, `fsa_income_index`, `urban_rural`, child-benefit deposits, voice features. The tag list is in `governance/column_tags.yaml`. They may be used **only** for offline fairness tests.
- Every decision shown to an agent has a plain-English reason. A human can review anything that affects a customer. Financial hardship must be flagged.
- **Commits:** plain messages, **no Claude/AI co-author lines** (AI usage is disclosed in the README at the end). Each teammate commits their own work under their own GitHub account.
- **Never commit data.** `maple_data/` and `data/` are gitignored.
- Use the snapshot date **2026-09-28** as "today" everywhere, never the wall clock.

## 3. Environment

```bash
uv sync                       # Python 3.12 venv in .venv (machine python is 3.14: don't use it)
cp .env.example .env          # set ANTHROPIC_API_KEY
# dataset (already downloaded on Arya's machine; ~9.4 GB)
uv run hf download nuxsh/maple-collections-hackathon --repo-type dataset --local-dir maple_data --exclude "maple_collections_voice.zip"
cd maple_data && unzip maple_collections_release.zip
```

- **Raw data root:** `maple_data/maple_collections_release/` (`data/`, `files/`, `labels/`, `schema/`, `DATA_DICTIONARY.xlsx`)
- **LLM models:** `claude-sonnet-5-5` (Layer 2 reasoning/SQL) and `claude-haiku-4-5` (bulk extraction, use the Batches API)
- **Machine limits (Arya's Mac: 8 GB RAM, 8 cores):** set DuckDB `memory_limit` to 3 GB or less and threads to 4 or fewer per process. Develop on samples and run full jobs one at a time.
- **DuckDB file locking:** only one process can hold a `.duckdb` file for writing, so layers exchange data through **Parquet files under `data/`**, not a shared DB file. Services open DuckDB in-memory, or read-only after the build.

## 4. Data layout and interfaces

| Path | Written by | What |
|---|---|---|
| `data/bronze/<table>/` | L1 | raw → Parquet, plus `batch_id`, `record_hash`, `extract_ts` |
| `data/silver/<table>.parquet` | L1 (dbt) | typed, deduped, standardised, schema drift mapped |
| `data/identity/` | L1 | `party_records`, `match_pairs`, `identity_crosswalk`, `steward_queue` |
| `data/gold/` | L1 | `c360_customer`, `case_360`, `contact_events` |
| `data/dq/dq_issues.parquet` | L1 | issue register → `docs/data_quality_report.md` |
| `data/features/` | L3 (Naman) | offline store; SQLite online store |
| `data/decisions/` | L4 (Shardul) | decision log |

**Planned contracts** (PLAN.md §5): `governance/column_tags.yaml`, `contracts/c360_customer.yaml`, Pydantic `NBAResponse` / `AnswerCard` in `api/schemas.py`. These are updated as built (see §5).

## 5. Status board

_Updated as work lands. Newest first._

- **3 Oct ~19:15 IST: L1 GOLD DONE. Layers 1 and 2 and the glue are integrated end to end on real data.**
  - Gold tables in `data/gold/`: `c360_customer` (1,017,474 rows), `case_360` (367,229) and `contact_events` (2.56M). Contract Q1–Q10 all pass. `make contract-check` passes, pytest gives 169 passed.
  - The API `/c360/{id}` serves from gold, `/ask` (POST) answers through Layer 2, and refusals work.
  - Full rebuild: `uv run python -m ingest.pipeline` (bronze → profile → dbt silver+gold → DQ), then `uv run python -m identity.run`, then `uv run dbt build --project-dir dbt --profiles-dir dbt --select gold`. Details in `docs/handoff/layer1_gold.md`.
  - **For Naman:** join `text_insights` (the LLM hardship flag) into gold `int_c360_activity` when Layer 3 produces it.
  - **For Shardul:** gold `case_360` + `c360_customer` hold the guardrail inputs (consents, contact_restrictions, permitted hours, language) and the case state.
- **3 Oct ~18:30 IST: Glue DONE** (details in `docs/handoff/glue.md`). CI is green and every step is now blocking.
  - `governance/column_tags.yaml` covers 1,419 columns: 18 protected, 47 proxies, 65 blocked from decisions.
  - `governance/roles.yaml` (7 roles) + `views.py` (per-role masked views).
  - `contracts/c360_customer.yaml` (DC-COLL-360, 65 columns, Q1–Q10 with SQL; check with `make contract-check`).
  - FastAPI `api/`, Streamlit `app/` (6 pages), Makefile, CI.
  - Run: `make api`, `make app`, `make help`.
- **Interfaces for Naman (L3) and Shardul (L4).** Full detail in `docs/handoff/glue.md` §5–6.
  - **Naman:** write `features/feature_list.yaml` (`features:` list with `feature_name, entity, family, source: [table.column], decision_allowed: yes|safeguard_only|no, owner`). CI blocks protected/proxy features and requires hardship features to be `safeguard_only`.
  - **Shardul:** create `decisioning/nba.py` with `recommend(case_id, as_of) -> NBAResponse` (`api/schemas.py`); the API `/nba/{case_id}` and the agent desktop pick it up automatically.
    - Optional plug points: `decisioning/plan.py: nightly_plan(team_id)`, `decisioning/review.py: supervisor_queue()`, `decisioning/replay.py: replay(entry)`.
    - Decision log: `api.decision_log` → `data/decisions/decision_log.jsonl`. `ACTION_CATALOGUE` has a 0–5 pressure level for the monotone hardship test.
    - His UI areas: the NBA card, Team lead, Supervisor, and Audit → fairness.
- **3 Oct ~18:10 IST: L2 built** (details in `docs/handoff/layer2_insight.md`).
  - Interface: `from insight import answer, recompile, AnswerCard`; `answer(question, role)` never raises.
  - Routes: certified-metric templates (14 of 15 metrics), LLM NL→SQL with a sqlglot validator, BM25 policy RAG with gold-style citations, case look-up over transcripts, ops/incident questions, and a scope guard (rules → LLM router → heuristic fallback).
  - **Offline dev score (no LLM): 17/21 overall, 5/8 held out.** All 12 dev gold SQL reproduce exactly on the catalog views.
  - The LLM path is tested with a mock but has **never made a real call: it needs `ANTHROPIC_API_KEY` in `.env`**. A full run is estimated at $1–2.
  - Benchmark: `uv run python eval/run_benchmark.py --questions <csv> --out submission/benchmark_answers.csv`, then `eval/score_dev.py`.
  - Decisions: "Can we sue…" is refused as legal advice (no document covers it); FSA/postal breakdowns are refused as a proxy; the scored answer uses raw-parity semantics and the DQ-corrected figure goes in the caveat.
- **3 Oct ~17:45 IST: L1 bronze + silver + DQ DONE** (full data). Details in `docs/handoff/layer1_silver.md`.
  - Bronze: 31 tables, 68M rows, row counts match the README.
  - Silver: `data/silver/<t>.parquet` with source column names, proper types and a `dq_flags` array per row. Read it via `ingest/views.py::register_silver_views(con, raw_parity=False)`.
  - dbt: 64 models, PASS 168 / WARN 13 / ERROR 0.
  - DQ report: `docs/data_quality_report.md` (45 issues, with record counts).
  - Run everything: `uv run python -m ingest.pipeline` (~12 min). Run dbt from the repo root, because dbt-duckdb can't handle the apostrophe in the path.
  - **The organisers' gold answers use RAW semantics** (they include duplicate contacts and miss one date format). The benchmark path therefore uses `raw_parity=True` views, and the DQ-corrected figure goes in the answer card's caveat.
  - **In progress:** gold `c360_customer` / `case_360` / `contact_events` (dbt, building on silver + identity).
- **3 Oct ~17:40 IST: L1 identity resolution DONE**, run on the full data in 7 min on the Mac. Details in `docs/handoff/layer1_identity.md`.
  - 3.2M source records → **1,017,474 golden ids**. 63k of them span all 5 systems.
  - Auto-link (p ≥ 0.95) precision **99.961%**, recall 99.739%, measured against in-data ground truth that matching never uses.
  - Steward queue: 6,103 items.
  - Outputs: `data/identity/{identity_crosswalk, account_crosswalk, golden_summary, steward_queue, ...}.parquet`
  - Demo customer: `GC-00002938E115` (CRM `EUH-5504`), with keys in all 5 systems.
  - Run: `uv run python -m identity.run`
  - **Next:** gold `c360_customer` (needs silver) + survivorship.
- **3 Oct 16:55 IST.** Work was stalled 14:30–16:50 by the Claude usage limit (four parallel agents used it up). Resumed with 3 agents (L1 silver, L1 identity, L2).
  - Committed since: identity standardised party records + exact link rules (`6f7216b`); governance tests, `contracts/c360_customer.yaml` + contract validator (`1338065`).
  - On disk but not committed yet: bronze Parquet (3 GB, done), dbt project in progress, L2 scope guard + validator.
  - Glue still to do: `api/`, `app/`, Makefile, CI.
  - Ada reachable again, but the Mac↔Ada link is slow (~120 KB/s up, ~70 KB/s down). Only use Ada for jobs whose inputs already live there (the raw data does) and whose outputs are small.
- **3 Oct 13:50 IST: RESUMED.** The same four workstreams continue from the WIP commit. On Ada, the data is unzipped at `~/c360/maple_data/maple_collections_release` and the env check passed (job 4752). Ada is **unreachable off the campus network** (its DNS doesn't resolve), so work runs on the Mac for now: develop on samples, run full-data jobs one at a time. `ANTHROPIC_API_KEY` is not set yet, so Layer 2's LLM steps are pending.
- **3 Oct 12:50 IST: PAUSED** (Arya went offline). All four agents were stopped mid-task. Their partial work is committed as WIP and has **not been run or tested yet**:
  - `ingest/`: bronze loader + profiler written (`bronze.py`, `profile.py`, `common.py`, `keys.py`). Not run yet. dbt silver (`dbt/`) and DQ register (`dq/`) not started.
  - `identity/`: config + nickname map only. Standardise, exact links, Splink, cluster and evaluate are not started.
  - `insight/` + `eval/`: catalog (views over raw/silver with trap fixes), config, models (AnswerCard), formatting, governance helper, and `eval/scoring.py`. Scope guard, SQL generation, RAG, case look-up and `run_benchmark.py` are not started.
  - `governance/`: tags (`column_tags.yaml` built from the dictionary), roles, views and checks are done and working. Still to do: governance tests, `contracts/c360_customer.yaml`, `api/`, `app/`, Makefile, CI.
  - **To resume:** continue each workstream from its brief in PLAN.md §6. Each area should also write its `docs/handoff/<area>.md` (none exist yet).
- **Ada HPC (IIIT, Arya's account) is set up for heavy full-data runs.** The Mac has 8 GB RAM, so use it for sample/dev work only.
  - Code: `~/c360` on Ada, synced with `rsync -a --exclude .venv --exclude maple_data --exclude data --exclude .git ./ ada:~/c360/`
  - Environment: the uv venv at `~/c360/.venv` (uv binary at `~/.local/bin/uv`), built on a compute node.
  - Data: downloaded on Ada to `~/c360/maple_data/`. Slurm job **4752** (`c360-unzip`) unzips it and verifies the env; its log is `~/c360/ops/c360-unzip-4752.out`.
  - Slurm: `-A research -p u22` (the `u22-cpu` partition rejects this account). Limits: 10 CPU, 32 GB RAM, 1 GPU.
  - Run compute only via `sbatch`/`srun`, never on the login node.
- **3 Oct 13:05 IST.** Four Arya-owned workstreams are running in parallel. Each keeps its own notes in `docs/handoff/`:
  - `layer1_silver.md`: bronze → silver (dbt, Parquet) + DQ issue register → `docs/data_quality_report.md`
  - `layer1_identity.md`: standardise → exact links → Splink → clusters → `identity_crosswalk` + steward queue + match eval
  - `layer2_insight.md`: `insight.answer(question, role)` (scope guard, NL→SQL, doc RAG, case look-up) + `eval/run_benchmark.py`
  - `glue.md`: `governance/column_tags.yaml`, roles + secure views, `contracts/c360_customer.yaml`, `api/` (FastAPI + Pydantic interfaces incl. `NBAResponse` stub for Shardul), `app/` Streamlit shell, Makefile, CI

  **Next**, after silver + identity land: build `gold.c360_customer`, `case_360` and `contact_events`, then repoint Layer 2 to silver/gold.
- **3 Oct 12:50 IST.** Repo created (private: github.com/aryamirani/collections360). Dataset downloaded. Env set up (`uv`, Python 3.12). Starting the Arya-owned build: L1 silver + DQ, L1 identity, L2 insight + benchmark, and glue (governance, contract, app shell), run as parallel workstreams.

## 6. Key facts about the data (read before writing SQL)

- **Five source systems, no shared customer key:**
  - CRM `customers.crm_customer_id` (1.02M records for 1M people, so some people have 2 CRM records)
  - Cards `card_accounts.src_customer_ref`
  - Lending `loan_accounts.src_customer_ref`
  - Core banking 10-digit CIF in `deposit_accounts.src_customer_ref`, `external.bank_subject_ref` and `bureau_history.bank_subject_ref`
  - Collections `collections_cases.coll_customer_ref` (a CRM ID), plus `crm_customer_id` on contact_history, promises_to_pay and agent_notes
- **Read IDs as text.** The CIF has leading zeros. `NA` is a real outcome code, and notes contain literal `N/A`, so don't let CSV readers turn them into null.
- **Benchmark traps** (from `labels/benchmark_dev_answers.csv` trap notes):
  - From 26 Sep, `contact_history.channel` moved to `channel_v2`, so always use `coalesce(channel_v2, channel)`.
  - `account_monthly_snapshot.month_end_date` comes in several formats (`%Y-%m-%d`, `%d/%m/%Y`, `%Y%m%d`).
  - `dpd` is missing in ~8% of rows, and `dpd_bucket` is inconsistent with `dpd` in ~4%.
  - Superseded document versions exist (e.g. SCR-MID-STD-EN v1.0 vs v2.0, FAQ vs POL-COLL-004 v4.2), and the current version wins.
  - FSA is a planted proxy for protected grounds.
- **Benchmark:** 35 questions in `data/benchmark_questions.csv` (dev and test splits). Gold answers and SQL for dev questions are in `labels/benchmark_dev_answers.csv`. The submission format is in `labels/benchmark_answers_template.csv` (`question_id,answer,sql_or_sources,refused`). Some questions must be refused.
- **Text NLP labels:** `labels/agent_notes_labels_public_500.csv` and `labels/call_transcripts_labels_public_500.csv`.
