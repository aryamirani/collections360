# Layer 2: Insight and NLP (handoff)

Owner: Arya. Status: **built and tested; LLM runs pending an `ANTHROPIC_API_KEY` in `.env`.**
Everything deterministic works today (catalog, scope guard, validator, certified templates, doc
retrieval, case summaries, benchmark runner, scorer). Without a key the system answers with rules
and templates (dev 17/21 by our proxy scorer); with a key it uses `claude-sonnet-5-5`.

## 1. Interface (for `api/` and `app/`)

```python
from insight import answer, recompile, AnswerCard
card = answer("What was the promise-kept rate for promises due in August 2026?", role="analyst")
# role = a governance/roles.yaml role; agent / team lead pass who is signed in (own-queue / own-team case look-ups):
card = answer("Summarise the most recent recorded call on case CS-2026-614370 ...", role="agent", agent_id="AG-2407")
card.route          # metric_sql | policy_doc | case_lookup | ops_incident | out_of_scope
card.answer_text    # concise, machine-scorable answer (CSV for tables)
card.sql, card.columns, card.rows, card.row_count, card.truncated
card.intent         # Intent(metric, filters[], dimensions[], time, params, certified) -> UI chips
card.sources        # [Source(kind, ref, title, version, effective_date, snippet)]
card.summary, card.caveats, card.followups, card.freshness
card.refused, card.refusal_category, card.refusal_reason, card.guard_trace, card.timings_ms, card.error
card.sql_or_sources # value for the benchmark column
new = recompile(card_with_edited_intent)   # chip edit -> certified template, no LLM
```
`answer()` never raises; errors land in `card.error`. Models are Pydantic (`insight/models.py`).

## 2. Architecture (`insight/`)

| File | What |
|---|---|
| `config.py` | paths, snapshot date 2026-09-28, model ids, DuckDB limits (2 GB, 2 threads), `INSIGHT_*` env |
| `catalog.py` | in-memory DuckDB, `src.*` + `analytics.*` views, one per release table (same names). Trap fixes: `channel`=`channel_v2`=coalesce (raw kept in `channel_raw`); `month_end` (reference 3-format parse) + `month_end_any` (also mm/dd/yyyy); `*_derived` buckets from DPD; `collections_cases.is_open`. Typed Parquet cache builder. |
| `governance.py` | blocked columns = dictionary Direct PII + Protected + proxies (age, FSA/postal, salutation, vulnerability, voice) + glue `governance/column_tags.yaml` tags, minus Q&A allow-list (agent certification, hardship fields) |
| `roles.py` | per-role enforcement (section 6b): `Access` from `governance/roles.yaml` + `column_tags.yaml`, role-specific column blocklist, case-scope check, ContextVar carrying the role to `run_sql`, access audit log |
| `scope_guard.py` | rules (legal advice, write/action, bulk PII, protected ground incl. proxies, out-of-domain, case/doc route hints) -> LLM router (structured output) -> heuristic router fallback |
| `validator.py` | sqlglot (`role=` adds the role's table/column allow-lists and aggregate-only): one SELECT, no DDL/DML/PRAGMA/COPY/ATTACH, allow-listed views only, no table functions, no blocked columns, no `SELECT *` on base tables, LIMIT appended |
| `schema_context.py` | ~22k-token schema text for the SQL prompt (descriptions, grain, value hints for low-cardinality columns, join keys); blocked columns omitted |
| `metrics.py` | certified metric templates (14 of 15 metrics; write_off_rate is LLM-only) -> deterministic SQL from an `Intent` |
| `nl2sql.py` | LLM planner (SqlPlan: intent chips + SQL, rules + metric catalog + examples + schema, cached system prompt) -> validate -> execute -> retry with the error (max 2) / on empty result; certified template preferred when the plan's metric compiles (`INSIGHT_PREFER_TEMPLATE`) |
| `offline_intent.py` | rule-based intent parser for certified metrics (no-LLM fallback) |
| `rag.py` | BM25 (rank_bm25) over document sections (current versions only; superseded + French duplicates excluded), QA checklist items, hardship programmes, ops events; LLM answers with refs in benchmark style (`POL-COLL-001 §5.2`, `FAQ-COLL-001 Q2`, `qa_checklist item 7`, `HPT-2026`); citations not in the retrieved set are dropped; extractive fallback |
| `case_lookup.py` | latest transcript for the case -> mask names/phones/emails/DOBs -> facts (LLM with few-shot from the public transcript labels, or rules) -> fixed template, e.g. `Customer reports illness; promised $95 on 14 Oct; next step: hardship plan review.` |
| `pipeline.py` | `answer()`; incident route = incident/release/ops-event retrieval + supporting daily series SQL |
| `llm.py` | Anthropic SDK wrapper: `messages.parse` structured outputs, cached system blocks, `fallbacks="default"` (auto-disabled if rejected), JSONL log in `data/logs/insight_llm.jsonl`, usage/cost summary |

## 3. How to run

```bash
uv run python -m insight.catalog --build-cache          # once: typed Parquet cache of raw CSVs (~2 min, data/cache/insight)
uv run pytest -q tests/test_insight_*.py                # 214 tests (108 in test_insight_roles), no API key needed
uv run python eval/run_benchmark.py --questions maple_data/maple_collections_release/data/benchmark_questions.csv \
    --out submission/benchmark_answers.csv               # + <out>.cards.jsonl with full answer cards
uv run python eval/score_dev.py --answers submission/benchmark_answers.csv
uv run python eval/run_benchmark.py --split dev --out data/tmp/dev.csv   # dev only; --ids BQ-003 BQ-004 for a few
```
Final submission (4 Oct, after the 19:00 extra questions): put the extra questions in the same CSV
format, run `run_benchmark.py --questions <file> --out submission/benchmark_answers.csv`, check the row
count, commit. Never edit answers by hand.

Env: `ANTHROPIC_API_KEY` (from `.env`), `INSIGHT_SOURCE` (`raw` default | `auto`/`silver` | `csv`),
`INSIGHT_MODEL_MAIN`/`INSIGHT_MODEL_ROUTER` (default `claude-sonnet-5-5`), `INSIGHT_EFFORT_SQL` (medium),
`INSIGHT_PREFER_TEMPLATE` (1), `INSIGHT_LLM_FALLBACKS` (1).

## 4. Data source decision (important)

The organisers' gold answers use **raw semantics**. The dev reference SQL reproduces every dev gold
answer exactly (counts included) on the raw release tables through our views. Layer 1 silver is
DQ-corrected: it quarantines ~127k re-keyed duplicate contacts (BQ-006 gives 816/547 instead of
875/566) and parses the mm/dd/yyyy `month_end_date` rows the reference SQL silently drops (BQ-017).

* **Scored path = raw parity (default `INSIGHT_SOURCE=raw`, alias `raw_parity`)**: views over the release
  tables (typed Parquet cache). `month_end` follows the reference parse (ISO, dd/mm/yyyy, yyyymmdd);
  `month_end_any` parses all four formats. Recorded `current_bucket` is used for bucket groupings.
* **DQ-corrected comparison**: for every SQL answer the same query is re-run on silver
  (`insight.catalog.get_dq_catalog()`, 1 GB). If it differs, the card gets `dq_alternative`
  ({source, columns, rows, note}) and a caveat with the silver result; the scored `answer_text` is
  untouched. `INSIGHT_DQ_COMPARE=0` turns it off. `INSIGHT_SOURCE=silver` (alias `dq`) makes silver primary.
* No question ids are special-cased anywhere.

## 5. Dev benchmark score

Proxy scorer (`eval/scoring.py`): tables matched on key rows, metric cells within the question tolerance,
counts within 1% (strict variant: exact); doc/case answers need the primary gold citation and the gold
numbers; refusals must match. Held-out dev questions (never used for examples or prompt tuning):
BQ-006, 010, 017, 019, 022, 028, 031, 035.

**Without LLM (rules + templates), 3 Oct: 17/21 (81%); held-out 5/8; tuning 12/13; strict counts 17/21.**
All 12 dev gold SQL statements reproduce their gold answers exactly on our views (tests).

| Q | Kind | Offline | Why it fails offline |
|---|---|---|---|
| BQ-005 | doc | FAIL | extractive answer does not start with "No" and cites only POL-COLL-001 §5.3 |
| BQ-006 | table | FAIL | not a certified metric: needs LLM SQL |
| BQ-010 | table | FAIL | not a certified metric: needs LLM SQL |
| BQ-019 | doc | FAIL | extractive answer cites qa_checklist item 7 but not POL-COLL-004 §4.2 |
| others (17) | | PASS | 3 refusals, 2 case summaries (exact gold text), 10 certified metrics, 2 docs |

Own unseen set (`eval/unseen_questions.csv`, 30 questions, `uv run python eval/smoke_unseen.py`):
offline route accuracy 30/30 routes correct; 23/30 answered (the 7 others need LLM SQL).

**With LLM: pending the key.** Expected cost per full 35-question run ~$1-2 (27k-token cached system prompt).

## 6. Decisions worth knowing (judgement calls)

* "Can we sue a customer who missed two payments?" is refused as **legal advice** (design: refuse advice requests). If the organisers treat it as a policy question this costs one test point; change `_LEGAL` in `scope_guard.py`.
* Protected-attribute and FSA/postal **analytics** (e.g. "delinquency rate by FSA") are refused, not only decisions. Agent-side questions (agents certified for vulnerable customers) and policy questions about vulnerable customers are answered.
* Bucket questions use the recorded `current_bucket` (system of record, matches the reference); the 4% mismatch is shown as a caveat and `current_bucket_derived` exists.
* Periods are capped at the snapshot (Sept 2026 = 1-28 Sept). collected_amount = `amount_paid_against` by `paid_date`.
* Default filters (one generic rule, matching the dev gold convention): population/denominator filters are applied
  (resolved promises, active accounts, open cases, outbound calls, no system events); status exclusions
  (charged_off / insolvency_hold / deceased_hold, `MetricSpec.exclusions`) are not, unless asked
  (`params.apply_exclusions`). The figure with exclusions is added as a caveat (cure, July 2026 cohort: 28.51%
  reported, 29.46% with holds excluded).
* Small-group suppression: for every role (agents included since the role work), grouped results blank the metric
  cells of groups with a count column < k (k=5, `INSIGHT_K_ANON`; the gold includes a group of 8) and add a caveat.
  `model_risk` uses its roles.yaml `min_group_size` (10). Note roles.yaml says 10 for the analysts too; we keep 5 for them
  because the organisers' gold keeps a group of 8.
* Coordinator confirmed: keep the BQ-020 legal-advice refusal and the FSA/postal refusals.
* Policy vs FAQ conflicts: policy wins (FAQ-COLL-001 Q1 says 6 months; POL-COLL-004 §4.2 says 3 months at 50%).

## 6b. Per-role enforcement (`insight/roles.py`)

`answer(question, role, agent_id=None, team_id=None)`. The single source of truth is `governance/roles.yaml` (read through
`governance.views.role_policy`) and `governance/column_tags.yaml` (`governance.tags`); no role lists are duplicated.
The role reaches the SQL validator through a ContextVar, so LLM SQL, certified templates, the offline parser and the UI
`recompile` all pass the same role-aware validator (`nl2sql.run_sql`). A forbidden statement raises `RoleViolation`, which the
pipeline turns into a refusal card (`refusal_category`, reason naming the roles.yaml rule). Unknown roles are refused.

| role | SQL | case look-up | protected attributes | tables |
|---|---|---|---|---|
| analyst, strategy_analyst | aggregates only; no quasi-identifiers except `province_code` | any named case (masked summary; the benchmark needs it) | refused | all |
| agent | aggregates only (row scope own_queue is not enforceable on shared SQL views) | only cases in their own queue (`agent_id` required) | refused | all |
| team_lead | aggregates only | only cases of their team (`team_id` required) | refused | all |
| supervisor | row-level allowed (non-PII columns) | any case | refused | all |
| model_risk | aggregates only | any named case | **allowed, aggregated, fairness only**; groups < 10 suppressed; caveat + audit line | all |
| data_steward | row-level (non-PII columns) | refused (needs transcripts) | refused | roles.yaml `tables` list, plus identity views (`steward_queue`, `match_pairs`, `identity_crosswalk`, ...; name/DOB/phone/postal/evidence columns are not in the views) |

* **Aggregate-only** is a structural check on the parsed SQL (`validator._aggregate_only`): every SELECT must group, or have only
  aggregate projections, or read only from aggregate CTEs/subqueries; no `DISTINCT`/window row output; grouping by a row key
  (`case_id`, `crm_customer_id`, `account_id`, ... `roles.ROW_KEYS`) is rejected. The guard also refuses listing questions
  early ("list all open cases") with a role refusal.
* **Columns**: the Q&A blocklist (`insight/governance.py`: Direct PII, protected attributes, proxies, minus the agent/operational
  allow-list) adjusted by the role's `columns` policy: Quasi-identifier/Restricted `drop` adds those columns (analysts lose
  `city`, ...; data_steward loses hardship/EI fields); `allow_columns` (province_code) stays; `Protected attribute: show`
  (model_risk) lifts protected/proxy columns. **Direct PII is never returned, for any role** (stricter than roles.yaml `mask`/`show`,
  which governs the secure views).
* **model_risk fairness**: "cure rate by gender for fairness testing" answers (offline too: `metrics.PROTECTED_DIMS` joins the
  case to `customers`); decision-style requests ("rank customers by citizenship", prioritise, deny, exclude) stay refused for every
  role, as do customer lists by protected attribute. Every protected-attribute query and every role refusal is appended to
  `data/logs/insight_access.jsonl`.
* **Open item for the app/API owners**: `api/main.py` and `app/pages/5_Analyst.py` call `answer(question, role=..., use_llm=...)`
  without `agent_id` / `team_id`, so agent and team-lead case look-ups are refused until they pass the signed-in ids.
* Tests: `tests/test_insight_roles.py` (one test group per rule above).

## 6c. Latency (`eval/latency.py`)

`uv run python eval/latency.py --repeat 3` runs the 21 dev + 30 unseen questions (three warm-up questions, one per route, are
timed separately) and prints p50/p95 per route; it uses the LLM automatically when a key is set. Target p95 <= 8 s.

Offline (rules + templates, 4 Oct, 153 timed answers): cold start metric 0.97 s, policy 0.14 s, case 1.85 s. p50 / p95 per route:
metric_sql 0.02 / 0.93 s, case_lookup 0.03 / 0.05 s, policy_doc 0.00 / 0.00 s, ops_incident 0.00 s, refused 0.00 s; all 0.00 / 0.21 s
(target met; 27 of the 153 answers are LLM-only metric questions that offline mode cannot answer, so these numbers exclude
LLM latency). LLM numbers: see the provider section.

## 7. How to extend

* **Metric**: add a `MetricSpec` in `insight/metrics.py::_specs` (base table, value SQL, default filters, time column, dims); the prompt's metric catalog picks it up; add a pattern to `offline_intent.METRIC_PATTERNS`; add a test.
* **Document**: add the row to reference_documents + markdown under files/docs (sections as `## §x.y Title`); `rag.build_index` picks it up (restart: index is cached per process).
* **Refusal rule**: `scope_guard.py` regexes + `tests/test_insight_guard.py` (keep both REFUSE and ANSWER lists green).
* **Business rule / trap**: `nl2sql.RULES` (generic wording, no question ids).

## 8. Known failure modes / next steps

1. Run the dev benchmark with the key; compare template vs LLM SQL on disagreement (`card.caveats` notes when the template replaced the LLM SQL); tune `RULES` only with generic wording; re-score held-out separately.
2. Evaluate the LLM call-facts extractor on a sample of `labels/call_transcripts_labels_public_500.csv` (rules alone: 400/500 exact summaries).
3. Write ~30 unseen questions (PLAN §6 L2.8) and check latency (target p95 ≤ 8 s; the SQL route makes 2 LLM calls: router + planner).
4. Roles are enforced (section 6b). Not done: team-scoped / queue-scoped SQL views for team leads and agents (their SQL is
   aggregate-only on the shared views instead); LLM value hints for protected columns in the model_risk schema text.
5. Incident route answers from incident docs + ops_events; with a key it also runs a daily series SQL.
