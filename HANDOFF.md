# HANDOFF: read this first

Living handoff doc for **Collections360** (team TooManyCooks, CIBC hackathon build phase). If you are a teammate's AI assistant picking up this repo, read this file, then `PLAN.md` §6 for your layer, then `docs/handoff/<area>.md` for anything you build on.

**Deadline: 4 Oct 2026, 9:00 PM IST. Commits after that are ignored.** The extra benchmark questions drop at 7:00 PM IST on 4 Oct.

> **Team change (4 Oct):** Shardul Joshi has left the team. The team is now **Naman Aggarwal** and **Arya Mirani**; Layer 4 is owned by Naman. Older entries below that name Shardul are history.
>
> **COMMIT OFTEN, UNDER YOUR OWN NAME.** Teamwork is 15% of the grade and is judged from the commit history. Both members (Arya, Naman) keep a steady stream of small commits under their own accounts until 20:30. One giant commit at the end looks bad. Rules in §2a.

---

## 0. Quickstart (fresh clone → working system)

```bash
gh repo clone aryamirani/collections360 && cd collections360
gh auth login            # if not already: needed to pull the prebuilt data release
make bootstrap           # env + raw (HuggingFace) + prebuilt gold/identity/dq (release) + local silver + L2 cache
cp .env.example .env     # optional: an LLM key (see §7). Without one, Layer 2 runs offline (rules + certified metrics)
make test                # ~345 tests with data (CI runs ~170 without data)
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
| Glue: governance, contract, API, app, CI | Arya | **Done.** Layer 3 and 4 placeholders now replaced by the real layers |
| 3. Feature Store (structured + text features, one definition, parity test) | Naman (built in Arya's session) | **Done.** 111 features (6 safeguard-only), training set 367k cases, SQLite online store (96k open cases), parity 0 mismatches, rule-based text extraction. `make features` (~60 s). Notes: `docs/handoff/layer3_features.md` |
| 4. Models and Decisioning (guardrail, hardship safeguard, model, NBA + explanations, human review, backtest) | Naman | **Done.** Part 1: 24 contact + 7 hardship rules with citations, monotone safeguard. Part 2 (Naman): calibrated LightGBM P(cure 30d) + action-response model, SHAP reasons, nightly plan under capacity (`make nba`), team-lead/supervisor queues, replay (40/40), kill-switch, backtest + fairness (`docs/model_card.md`, `docs/backtest_report.md`, `docs/fairness_report.md`). Run `make train` after bootstrap (models aren't committed, ~40 s) |

## 2. Rules (non-negotiable)

- **No protected attributes in decisions:** gender, marital status, citizenship, household, newcomer, accessibility, vulnerability, accent, plus proxies (age/age_band, FSA/postal, `fsa_income_index`, `urban_rural`, child-benefit/pension flags, salutation, voice features…).
  - The authoritative list is `governance/column_tags.yaml`: 18 protected, 47 proxies, 65 columns with `decision_allowed: no`.
  - Protected columns may be used **only** for offline fairness tests (`model_risk` role).
- Every decision shown to an agent has a plain-English reason. A human can review anything that affects a customer. Financial hardship must be flagged (it can lower pressure, never raise it).
- **Commits:** plain messages, **no Claude/AI co-author lines** (AI usage is disclosed in the README at the end). Each teammate commits their own work under their own GitHub account, **small and often** (§2a).
- **Never commit data** (`maple_data/`, `data/`, `dist/` are gitignored). Publish gold/identity/dq through the release (`make data-push`).
- "Today" is the snapshot date **2026-09-28** everywhere, never the wall clock.

## 2a. Commit rules (teamwork = 15% of the grade, read from git history)

1. **Your own identity, once per machine.** The email must be one attached to your GitHub account, or the commits won't count as yours:
   ```bash
   git config user.name  "Your Name"
   git config user.email "you@example.com"
   git log -1 --format='%an <%ae>'      # check after your first commit
   ```
2. **Commit small and often:** every working step (a feature family, a rule plus its test, a page change), roughly every 30–60 minutes. Each commit should run (`make test` passes, or at least your own tests pass).
3. **Push right away** so others can build on it and it shows on GitHub. Always rebase first, because three people push to `main`:
   ```bash
   git pull --rebase && git push
   ```
4. **Commit only your own files:** `git add <your paths>`, never `git add -A`. Never commit `data/`, `maple_data/`, `.env`.
5. **Message style:** plain, imperative, layer-prefixed, e.g. `Layer 3: point-in-time payment features` or `Layer 4: contact-hours guardrail rule + tests`. **No AI co-author or attribution lines** (AI use is disclosed once in the README).
6. **Target:** by 20:30, Naman should have a meaningful share of commits across the day (dozens of small commits, not a few big ones), all touching their own layer.

## 3. Environment and machine notes

- Python 3.12 via `uv` (`uv sync`). LLM: `openai/gpt-oss-120b-Turbo` via DeepInfra (Arya's key, small budget; see §7). There is no Anthropic key.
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
| `data/dq/` | `dq_issues.parquet` (101 checks), `profile.parquet` | rendered to `docs/data_quality_report.md` |

**Joins:**
- CRM-keyed rows: `system='crm' AND source_key=crm_customer_id`
- Bureau / external: `system='core' AND source_key=lpad(bank_subject_ref,10,'0')`
- Accounts: via `account_crosswalk`

## 5. Naman: what's left (Layer 3, Feature Store)

**What the organisers require for Layer 3:** "Features from structured data and from text or voice. One definition used for both training and live scoring."

Brief: `PLAN.md` §6 "Layer 3". Interface contract: `docs/handoff/glue.md` §5. **Status: all of N1-N9 done** (see §1, §9 and `docs/handoff/layer3_features.md`); the table below is kept as the original brief.

| # | Task | Done when |
|---|---|---|
| N1 | `features/feature_list.yaml`: every feature with `feature_name, entity, family, source: [table.column], decision_allowed: yes\|safeguard_only\|no, owner` | `make test-governance` passes (CI blocks protected/proxy sources; hardship-derived features must be `safeguard_only`) |
| N2 | **Feature definitions in one place** (`features/definitions.py` or a Feast repo), used by both the offline and online paths. Families: delinquency & payments, promises, cash flow & bureau, contactability (PLAN §6 has the list) | One function/SQL per feature; no copy-paste between offline and online |
| N3 | **Offline store:** point-in-time training set, one row per `(case_id, as_of_date)` from **history tables only** (`account_monthly_snapshot`, `contact_events`, `promises_to_pay`, `bureau_history`, `salary_credit_history`, `transactions`, `card_statements`, `loan_instalments`; silver/gold Parquet) → `data/features/offline/*.parquet` | No current-state case columns as features (leakage); label `cure_30d` included (agreed with Layer 4) |
| N4 | **Online store:** latest values per case → `data/features/online.sqlite`; `get_online_features(case_id) -> dict` | Returns in under 50 ms for a case id |
| N5 | **Parity test** `tests/test_features_parity.py`: offline as-of today == online for a sample of cases | Test passes. This is the demo proof of "one definition" |
| N6 | **Text features** → `data/features/text_insights.parquet` (`note_id/transcript_id, case_id, golden_customer_id, hardship_flag/prob, evidence_quote, stated_reason, ptp_amount, ptp_date, dispute, complaint, cease_request, sentiment, extractor_version, note_ts`) from `agent_notes` + `call_transcripts` | Evaluated on `labels/*_public_500.csv` (P/R reported). Reuse `insight/case_lookup.py` (its rules reproduce 400/500 transcript labels). Rules first: the LLM budget is tiny (§7) |
| N7 | `features/build.py` so `make features` builds everything | Runs end to end from a fresh `make bootstrap` |
| N8 | Tell Arya when `text_insights` exists; Arya joins it into gold hardship evidence (`dbt/models/gold/int_c360_activity.sql`) | Gold `hardship_source='llm_flag'/'text'` populated |
| N9 | `docs/handoff/layer3_features.md` + update §1/§9 of this file; your lines in README "AI tools used" + "Who built what" | A teammate's AI can continue from your doc |

**Suggested timing (4 Oct):** N1–N4 + training set to Layer 4 **by ~13:00**, N5–N6 by ~15:00, freeze at 17:00.

## 6. Layer 4, Models and Decisioning (originally Shardul's; now Naman's): done

**What the organisers require for Layer 4:** "A working model or agent for your use case. A plain-English explanation of each decision. A point where a human reviews or overrides." The rules also say: every decision shown to an agent has a plain-English reason; no protected attributes in decisions; flag financial hardship.

Brief: `PLAN.md` §6 "Layer 4". Interface contract: `docs/handoff/glue.md` §6. **Status: all of S1-S7 done** (see §1, §9 and `docs/handoff/layer4_decisioning.md`); the table below is kept as the original brief.

| # | Task | Done when |
|---|---|---|
| S1 | **Guardrail** `decisioning/guardrail.py` + versioned rules in `governance/policy_rules/*.yaml` (cease/stay/deceased, representative-only, dispute, consents, permitted hours, contact caps, language; `national_dncl_flag` is NOT a blocker). Inputs: gold `c360_customer` (consents, `contact_restrictions`, permitted hours, language) + `case_360` | Outputs allowed actions + a rule trace; one unit test per rule |
| S2 | **Hardship safeguard**: financial hardship limits the case to supportive actions and routes to a specialist. Uses `ACTION_CATALOGUE` pressure levels (0–5) in `api/schemas.py`. **No vulnerability/accessibility columns** (organiser-protected) | `tests/test_decisioning_monotone.py`: flipping any hardship signal never raises pressure |
| S3 | **Model** `models/train.py` (`make train`): LightGBM P(cure within 30 days) on Naman's training set, time split, calibrated; optional P(roll), P(PTP kept) | AUC + Brier score + calibration reported; model + version saved; no protected/proxy features (CI) |
| S4 | **`decisioning/nba.py: recommend(case_id, as_of) -> NBAResponse`**: guardrail → safeguard → score allowed actions → pick (greedy by expected value − cost) → explanation | Agent desktop + `/nba/{case_id}` show a real recommendation (the placeholder disappears automatically) with `explanation`, top-3 `reasons` (SHAP → plain-English templates), `blocked_actions` + `rule_trace`, `alternatives` ("why not X"), hardship evidence |
| S5 | **Human review**: agent accept/modify/reject (already wired to `data/decisions/decision_log.jsonl`); `decisioning/plan.py: nightly_plan(team_id)` for the team-lead approval page; `decisioning/review.py: supervisor_queue()` | Team lead approves the plan before any (simulated) SMS/email; supervisor queue shows hardship plans/settlements |
| S6 | **Evaluation for the deck**: backtest vs incumbent `nba_recommendation_last` on random-assignment cases; fairness check with protected attributes offline only (model_risk) | Numbers in `docs/handoff/layer4_decisioning.md` |
| S7 | `docs/handoff/layer4_decisioning.md` + update §1/§9 here; your lines in README "AI tools used" + "Who built what" | A teammate's AI can continue from your doc |

**Suggested timing (4 Oct):** S1–S2 now (they don't need Naman), S3–S4 once the training set lands (~13:00), working in the app **by ~15:00**, freeze 17:00. If features are late, train first on gold `case_360` + `c360_customer` snapshot columns as a stopgap and swap later.

## 7. Arya: status (all buildable work done) and LLM budget

**Done:** Layer 1 (bronze → silver → identity + steward feedback → gold, DQ report, drift monitor, data contract), Layer 2 (dev 20/21, refusals, per-role rules, benchmark CSV for all 35 questions), glue (governance, API, app, CI), data handover, README + architecture diagram.

**Left for Arya:**
- [ ] **19:00**: extra benchmark questions. The submission needs ALL questions (35 released + extras) in one CSV:
  ```bash
  make benchmark QUESTIONS="maple_data/maple_collections_release/data/benchmark_questions.csv <path/to/extra_questions.csv>"
  make score-dev                                   # dev must still be 20/21
  git add submission/benchmark_answers.csv && git commit -m "Benchmark answers incl. extra questions" && git pull --rebase && git push
  ```
  - The runner merges the files, drops repeated `question_id`s, and accepts a `question_text` or `question` column.
  - The LLM key is in Arya's `.env`; spend is capped and cached (about $0.35 used so far).
  - Check the new rows: no `ERROR`, and refusals only for protected grounds, bulk PII or out-of-scope questions. Commit **before 20:30**.
- [ ] Join Naman's `text_insights` into gold when it lands (N8), then `make data-push`
- [ ] Final README pass ("AI tools used", "Who built what"); submit the form by 20:45

**LLM provider (Layer 2):**
- There is no Anthropic key. Arya's **DeepInfra** key is in Arya's local `.env` only, with about $4 of credit. **Don't burn it.**
- Provider order: `ANTHROPIC_API_KEY`, then `DEEPINFRA_API_KEY`, then offline (rules + certified templates).
- Default model `openai/gpt-oss-120b-Turbo` (fast and cheap; DeepSeek-V4-Flash was 15–60 s per call on DeepInfra); override with `INSIGHT_LLM_MODEL`.
- Every response is cached in `data/cache/llm/`, so re-runs are free. Spend is logged in `data/llm_spend.json`, with a hard cap `LLM_BUDGET_USD` (default 2.50). Over the cap, Layer 2 falls back to offline answers.
- Force offline: `INSIGHT_OFFLINE=1`. Tests never make real calls.
- Teammates without a key get the offline path, which still works end to end.

## 7b. Team schedule for 4 Oct (deadline 21:00 IST; commits after 21:00 are ignored)

| Time | Who | What |
|---|---|---|
| now–13:00 | Naman | N1–N4 (features + training set) / S1–S2 (guardrail + safeguard) |
| 13:00–17:00 | Naman | N5–N6 (parity, text) / S3–S5 (model, `recommend()`, review flow); Arya integrates and tests |
| **17:00** | all | **Feature freeze.** Only fixes after this. `make test` green |
| 17:00–19:00 | all | Record the demo video on real data (≤ 5 min, PLAN §8 script) and finish the deck (≤ 10 slides, PDF) |
| 19:00–20:15 | Arya | Extra benchmark questions → run unchanged → commit CSV |
| 20:15–20:45 | all | README final, last commit by 20:30, submit the form |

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

- **4 Oct ~18:35: Layer 4 cure model v2 (branch `l4-model-v2`; main changes only if merged).**
  - The cure model now trains on mid-case decision points (case open and every ~30 days while open; label = cured within 30 days of that date) plus `days_since_open`, the way production scores open cases.
  - Fair evaluation (every case open on 2026-08-28, features via `compute_for`): AUC 0.9531 / Brier 0.0557 vs v1 0.9186 / 0.0720; also better at 08-16 and 07-29 and in every case-age band. Details in `docs/model_card.md`.
  - `data/models/cure_30d/current.json` points at `cure_30d-v2-lgbm-575342ef35`. Revert = point it back at `cure_30d-lgbm-c7a8f5c1d8` (still on disk).

- **4 Oct ~15:40 (Arya's session): final state before the 19:00 run.**
  - DQ repairs flow into gold, features and models: 101 DQ checks, contract Q1–Q12, 111 features, retrained models (test AUC 0.896).
  - Backtest: 70.0% of incumbent recommendations break a rule; +$9.79 net per contact off-policy. Fairness: age band, marital status and vulnerability flagged for review.
  - `pytest` 581 passed; CI green; benchmark byte-identical (dev 20/21); LLM spend $0.35.
  - Demo cases verified: CS-2026-629664 wait (team lead), CS-2026-385188 hardship-specialist call 17:00–19:00 (team lead), CS-2026-153817 stop contact (supervisor).
  - Data release `data-v1` republished with the new gold.
  - README, deck and this doc carry the new figures.
  - **Left:** the video (record now), deck PDF export, the 19:00 extra benchmark run (§7), the form by 20:45.
- **4 Oct (Naman's session): team change and full verification.** Shardul has left the team, so the docs now show Naman and Arya, with Layer 4 owned by Naman (README AI tools and "Who built what" are complete). The whole pipeline was re-verified from a fresh clone on a second machine:
  - **Tests:** `make test` 566 passed, 1 skipped. CI is green; it runs 375 tests without data, plus the governance and API blockers.
  - **Contract:** `make contract-check` Q1-Q8 and Q10 pass, 0 rows (Q9 is a dbt test).
  - **Layer 2 benchmark:** offline 17/21; the committed `submission/benchmark_answers.csv` scores 20/21 on dev and covers all 35 questions.
  - **Nightly plan, all 96,000 rows:**
    - every row has a plain-English explanation;
    - hardship cases are at most pressure 1;
    - no protected or proxy column appears;
    - settlement, legal and final demand are never auto-picked;
    - every SMS, email, push and letter is gated.
  - **Live cards (300 cases):** all have model reasons; there are no placeholders, and hardship cases are always routed to a specialist.
  - **App:** all 7 pages render with no exceptions for each allowed role (Streamlit AppTest).
  - **Hardship approvals:** they follow each programme's approver level (POL-COLL-004 §4.2). Agent-level programmes are confirmed by a team lead and specialist-level ones by a supervisor; the README wording now matches.
  - **Lint:** CI's advisory step reports 221 errors, all in Layer 1 and 2 files (`dq/`, `insight/`). The Layer 3 and 4 code is clean.
  - **Still open:** the 19:00 extra benchmark run, the demo video, the deck PDF export and the form.
- **4 Oct (Naman's session, after the part 2 commits).** A verified multi-agent code review of Layer 4 part 2 found 8 defects. All are fixed, with regression tests:
  - replay now honours its kill-switch mode;
  - a supervisor decision releases only its own plan item;
  - fairness results are shown to model risk only;
  - the kill-switch never offers a hardship plan without hardship;
  - 7,248 `offer_hardship_plan` incumbents now map;
  - capacity-deferred items are never released;
  - fallback rows carry the new action's cost.
  The plan, backtest and fairness reports were regenerated (incumbent breaks a rule on 70.0% of today's book; off-policy +$10.40 net per contact). `make test`: 566 passed with all data; CI green. New targets: `make backtest`, `make fairness`, `make decisions` (train + nba + backtest + fairness). `/health` reports the kill-switch.
- **4 Oct ~07:10.**
  - Data release republished: gold changed, identity unchanged. Run `make data-pull` for the new gold.
  - README now covers Layers 3 and 4 as built.
  - Pitch deck (10 slides; speaker notes hold the timed script) is in Arya's claude.ai account. Ask Arya to share it, or export it as a PDF for the submission.
  - Video plan: `docs/demo_script.md`.
  - Left: record the video (a person), finalise README "AI tools" + "Who built what", the 19:00 extra benchmark run, submit the form.
- **4 Oct ~06:15.** Layer 4 part 2 is done (Naman's commits 03:57–04:36).
  - Local `make train` (~40 s) + `make nba` (~3 min) work; the demo card now shows model scores and reasons.
  - Data release `data-v1` is being republished: gold changed (text hardship + name casing), identity unchanged. **After it lands, run `make data-pull` to get the new gold** (the stamp check re-downloads only the changed groups).
  - **Next:** full demo walkthrough, README update, deck + video script, then the 19:00 benchmark run.
- **4 Oct ~06:20.** DQ register gained 22 entries (DQ-059–080) for format issues the identity standardiser already fixes: phones not in E.164, postal formats, name order, masked card phones, all-caps names. All counts are computed from bronze. Gold re-cases all-caps display names (23,117). Gold was rebuilt; contract checks pass; 560 tests pass. Gold changed again, so the data release must be republished at the end.
- **4 Oct ~03:50.** Layer 4 part 1 done (542 tests pass). The guardrail normalises legacy `province_code` values in gold ('PQ', 'Quebec', 'Ont.'), which would otherwise skip Québec rules. Part 2 started.
- **4 Oct ~03:30.** Layer 3 text hardship is joined into gold (N8): +5,410 customers flagged from notes/calls with evidence quotes; `cease_requested_text` is a review-only flag. Contract Q1–Q10 pass. **The gold data release still needs republishing (`make data-push`) after Layer 4's final changes.**
- **4 Oct ~03:40.** Layer 3 done.
  - Interface for Layer 4: `features.offline.load_training_set()`, `features.online.get_online_features(case_id)`, `features.offline.compute_for(case_ids, as_of)`.
  - Caveat: `cure_30d` base rate falls from 0.59 (train) to 0.25 (test months), because recent cases are mostly still open, so test AUC needs context.
  - Caveat: the text-extraction P/R is in-sample on the public 500 labels (the rules were written against them).
  - Next: joining `text_insights` into gold (N8), then Layer 4 part 2 (model, review flow, backtest).
- **4 Oct ~02:50.** Layers 3 and 4 are now being built directly in Arya's session: L3 feature store, and L4 part 1 (guardrail + hardship safeguard + rule baseline `recommend()`), in parallel.
- **4 Oct ~02:40.** Added the commit rules (§2a): Naman and Shardul must commit small and often under their own accounts. All 58 commits so far are Arya's.
- **4 Oct ~02:30.** Arya's buildable work is complete; CI green. This doc now has per-person checklists for Naman (§5) and Shardul (§6) and today's team schedule (§7b).
- **4 Oct ~02:00.** Layer 2 is final for now: gpt-oss-120b on DeepInfra, dev 20/21, ~5 s typical answer. Fixed BQ-014 (outcome window measured from the assignment date) and BQ-015 (small-group suppression only for groups that could identify people). Benchmark CSV regenerated. LLM spend $0.35 of the $2.50 cap. 345 tests pass.
- **4 Oct ~01:10.** README and architecture diagram are final. Layer 2 now enforces per-role rules and runs on DeepInfra with a spend cap: dev 20/21, $0.04 spent. Steward decisions feed back into identity (`make identity-steward`), and the drift monitor (`make drift`) flags INC-0923, REL-0926 and INC-0914. 316 tests pass.
- **3 Oct ~20:30.** Made the repo self-contained. `make bootstrap` gets raw data from HuggingFace, prebuilt gold/identity/dq from GitHub release `data-v1` (48 MB chunks, because the upload link is slow and flaky), and builds silver locally (deterministic). This doc was restructured for handover. 
- **3 Oct ~19:15.** Gold built (`c360_customer`, `case_360`, `contact_events`). Contract Q1–Q10 pass, pytest 169 passed. API and app serve from gold. Details in `docs/handoff/layer1_gold.md`.
- **3 Oct ~18:30.** Glue done: governance tags/roles/views, `contracts/c360_customer.yaml`, FastAPI, Streamlit (6 pages), Makefile, CI (green, blocking). Details in `docs/handoff/glue.md`.
- **3 Oct ~18:10.** Layer 2 built: `insight.answer(question, role)`. Offline dev score 17/21 (5/8 held out). All 12 dev gold SQL reproduce exactly. Details in `docs/handoff/layer2_insight.md`.
- **3 Oct ~17:45.** Bronze + silver + DQ done: 31 tables, 68M rows, dbt PASS 168 / ERROR 0, 45 DQ issues with counts. Details in `docs/handoff/layer1_silver.md`.
- **3 Oct ~17:40.** Identity resolution done: 3.2M records → 1,017,474 golden ids. Auto-link precision 99.961%, recall 99.739%. Demo customer `GC-00002938E115` (all 5 systems). Details in `docs/handoff/layer1_identity.md`.
- **3 Oct 14:30–16:50.** Stalled by the Claude usage limit. Earlier (12:50–13:50) paused for a network drop.
- **3 Oct 12:50.** Repo created, dataset downloaded, env set up; parallel L1/L2/glue workstreams started.
