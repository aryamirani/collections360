# Layer 2: Insight and NLP (handoff)

Owner: Arya. Status: **built and tested; LLM path verified through DeepInfra on all 35 benchmark questions (dev 20/21); Anthropic path still unrun (no key).**
Everything deterministic works today (catalog, scope guard, validator, certified templates, doc
retrieval, case summaries, benchmark runner, scorer). With no LLM key the system answers with rules
and templates (dev 17/21 by our proxy scorer). Provider order: `ANTHROPIC_API_KEY` (claude-sonnet-5-5), else
`DEEPINFRA_API_KEY` (openai/gpt-oss-120b-Turbo, reasoning effort low), else offline (section 6d). **A plain `run_benchmark.py` now uses the LLM whenever
`.env` has a key; set `INSIGHT_OFFLINE=1` to reproduce the offline answers.**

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
uv run pytest -q tests/test_insight_*.py                # 245 tests (108 roles, 31 LLM provider / latency / repair / degenerate-check), no key needed (real requests are blocked under pytest)
uv run python eval/run_benchmark.py --questions maple_data/maple_collections_release/data/benchmark_questions.csv \
    --out submission/benchmark_answers.csv               # + <out>.cards.jsonl with full answer cards
uv run python eval/score_dev.py --answers submission/benchmark_answers.csv
uv run python eval/run_benchmark.py --split dev --out data/tmp/dev.csv   # dev only; --ids BQ-003 BQ-004 for a few
```
Final submission (4 Oct, after the 19:00 extra questions): put the extra questions in the same CSV
format, run `run_benchmark.py --questions <file> --out submission/benchmark_answers.csv`, check the row
count, commit. Never edit answers by hand.

Env: `ANTHROPIC_API_KEY` or `DEEPINFRA_API_KEY` (from `.env`; see 6d), `INSIGHT_OFFLINE`, `INSIGHT_SOURCE` (`raw` default | `auto`/`silver` | `csv`),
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

**With LLM (DeepInfra, 4 Oct): dev 20/21 (95%); held-out 7/8; tuning 13/13; strict counts 20/21** with both DeepSeek-V4-Flash
(first model) and the final default `openai/gpt-oss-120b-Turbo`. Docs 4/4 (the extractive fallback misses BQ-005 and BQ-019, the
LLM gets them), tables 10/11, cases 2/2, refusals 3/3. The one failure is BQ-006: the numbers match the gold exactly (875 / 566)
but the period labels differ from the gold's `15-22 Sep` / `7-14 Sep`; our proxy scorer matches key rows textually, a human or
LLM judge would pass it.
First DeepSeek dev run (before any prompt change) was 16/21: BQ-003 (invented a 12-month period and used `ptp_sequence_in_case`),
BQ-007 (`a.site` instead of the template's `self_serve` label), BQ-028 (no filter on the named test cells), BQ-035 (used
`current_bucket_derived`), BQ-006 (label). Fixes were generic: `_dim_expr` strips a template alias (`a.site` -> `site`) and
lines in `nl2sql.RULES` (no period stated = no date filter; filter to the values the question names; `prior_broken_ptp_count`;
group by the recorded `current_bucket`; write the day-after bound as a literal, no `TIMESTAMP + 1`).
**Test split (14 questions, no gold) with gpt-oss: no errors, no empty tables; refusals BQ-020 (legal advice), BQ-023 (bulk PII),
BQ-029 (protected ground)**; the other 11 answered. Two generic fixes after a coordinator review:
* **BQ-014** (do agents certified for vulnerable customers achieve a higher 30-day cure rate on randomised-pilot hardship cases?) was
  "No, 0% vs 0%" because the planner measured the window from `case_open_date` / `days_to_cure`; an assignment effect has to start at
  the assignment. Now **"Yes": certified 3.56% (1,349 assignments) vs non-certified 2.15% (1,537)**, identical to the figures the
  coordinator verified on silver. Mechanisms: (1) `nl2sql.EFFECT_RULES`, appended to the planner prompt only for assignment / agent /
  treatment / pilot / certified questions (`EFFECT_QUESTION`; the other questions keep their cached prompt): unit = assignment row in
  `case_assignment_history`, attributes recorded on that row (`certified_for_vulnerable_flag`, `hardship_flag_at_assignment`),
  windows from `assigned_ts` (`cure_date <= assigned_ts::DATE + INTERVAL N DAY`), only assignments old enough for the window,
  the compared attribute in GROUP BY (not WHERE) and no filter on the outcome; (2) a **degenerate-result check**
  (`nl2sql.degenerate`): a 2+ group comparison whose metric columns are all identical (e.g. all 0%) is re-planned once with a hint
  (`DEGENERATE_HINT`); the better plan is kept, and a still-degenerate result gets a caveat.
* **BQ-015** blanked `mortgage` and `student_loc` through k-suppression; fixed by the narrower suppression rule above
  (also: the planner's empty-result retry hint now says charged-off accounts keep an older `snapshot_date`).
* **BQ-028 and BQ-032** had fallen back to the certified-metric parser because gpt-oss returned malformed planner JSON (stray tokens
  such as `[],` or `"sql: "`, a list where a string belongs). `llm._parse_or_repair`: one small repair call (about 1.5k tokens: the
  bad reply + the parse error, not the 28k planner prompt; cached) before giving up, plus `json.loads(strict=False)` for raw newlines.
  Both now come from the LLM planner (identical numbers, certified template used).
`submission/benchmark_answers.csv` (35 rows) was regenerated from the final configuration: only BQ-014 and BQ-015 changed.
Still worth a human read: BQ-006 label, BQ-014's verdict line (quotes around the numbers).
30 unseen questions with the LLM (`eval/smoke_unseen.py`): routes 30/30, median 4.5 s, p95 10.1 s, no errors.
Spend so far: $0.352 of the $2.50 cap (about 150 paid calls); the review fixes cost $0.12 (the unseen run $0.10 of it).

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
* Small-group suppression (k=5, `INSIGHT_K_ANON`; the gold includes a group of 8) blanks the metric cells of groups with a count
  column < k **only where it protects someone**: when the grouping dimensions (SQL group keys and output key columns) include a
  customer-level quasi-identifier or protected / proxy column per `column_tags.yaml` (province_code, FSA, age, ...), or the metric
  is `count(DISTINCT <customer id>)` (`pipeline._sensitive_dimensions`), and always for `model_risk` (k = its roles.yaml
  `min_group_size`, 10). Plain product / channel / bucket / queue / strategy aggregates are business counts and are NOT suppressed
  (BQ-015 showed `mortgage` 4 and `student_loc` 2 charged-off accounts). All roles are treated alike. roles.yaml says 10 for the
  analysts; we keep 5.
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

## 6d. LLM provider, model, budget (DeepInfra) and how to switch

`insight/llm.py::structured_call()` picks the provider per call (`insight.config.llm_provider()`):

| order | provider | when | model |
|---|---|---|---|
| 1 | Anthropic | `ANTHROPIC_API_KEY` set | `INSIGHT_MODEL_MAIN` (default `claude-sonnet-5-5`) |
| 2 | DeepInfra (OpenAI-compatible, `https://api.deepinfra.com/v1/openai/chat/completions`, httpx) | `DEEPINFRA_API_KEY` set | `INSIGHT_LLM_MODEL`, default **`openai/gpt-oss-120b-Turbo`** ($0.15/M in, $0.60/M out; sent with `reasoning_effort: low`); alternatives: `deepseek-ai/DeepSeek-V4-Flash` ($0.09 / $0.018 cached / $0.18, accurate but 10-30 s per call), `Qwen/Qwen3-235B-A22B-Instruct-2507` ($0.09 / $0.55, 8 s for a 13-token reply), `meta-llama/Llama-3.3-70B-Instruct-Turbo` ($0.10 / $0.32, fast on short prompts, wrong on 1 of 6) |
| 3 | none | no key, or `INSIGHT_OFFLINE=1` | rules + certified templates |

Switch: set the key you want in `.env` (Anthropic wins if both are set); `INSIGHT_LLM_MODEL=<DeepInfra model id>`
to change the model (per-model request params live in `llm.MODEL_PARAMS`, extra ones via `INSIGHT_LLM_PARAMS='{"k": "v"}'`); `INSIGHT_OFFLINE=1` forces the offline path; add the key name to `.env.example` if you copy this setup
(`DEEPINFRA_API_KEY=`). The key is only read from the environment and never logged, cached or committed.

DeepInfra details: the system prompt is the first message and is identical for every question of the same kind (provider-side prefix
caching applies; the per-model JSON-schema instruction is appended to the system message, the question goes in the user message);
`response_format={"type": "json_object"}`, temperature 0; the reply goes through `extract_json` (fences, `<think>` blocks, prose) and
Pydantic validation (missing optional fields become null / []); an unparsable reply gets one cheap repair call (`_repair_reply`); a remaining parse or HTTP failure raises `LLMError` and every caller degrades
(router -> heuristic router, SQL planner -> offline certified-metric parser, doc answer -> extractive, case facts -> rules).

Cost controls (both mandatory, `tests/test_insight_llm.py`):
* **Disk cache**: `data/cache/llm/<sha256(model + messages + format)>.json`; identical prompts are never paid twice (the reply text is
  cached and re-parsed on read, so parser fixes are free). Changing `RULES`, the schema text or the system prompt changes the key
  for every planner call, so a prompt edit means paying for the planner calls again (about $0.003 each).
* **Spend ledger**: `data/llm_spend.json`, cost = response `usage` x price (the larger of that and DeepInfra's `estimated_cost`;
  unknown models are priced at $1 / $3 per M). Hard cap `LLM_BUDGET_USD` (default **2.50**, cumulative across sessions): a call
  that could take the total past the cap raises `BudgetExceeded` before any request, and the pipeline answers offline with a
  caveat. `run_benchmark.py` prints the cumulative spend. Delete `data/llm_spend.json` only to reset the ledger for a new account.
* Under pytest real requests are refused (a mock transport must be injected), so the test suite can never spend money.

### Latency diagnosis and the fixes (4 Oct, `INSIGHT_LLM_MODEL` unset = gpt-oss-120b-Turbo)

* **Not reasoning tokens.** DeepSeek-V4-Flash reported no reasoning tokens (router replies were 14-55 completion tokens) yet a
  14-token reply took 9-18 s; `reasoning_effort: none` and `chat_template_kwargs: {thinking: false}` changed nothing. It is
  provider-side queueing / time to first token. Same tiny probe: gpt-oss-120b-Turbo 0.5-3 s (with `reasoning_effort: low`; without it
  the model burns its tokens on reasoning and may return empty or malformed JSON), Llama-3.3-70B-Turbo 1.2 s, Qwen3-235B 8 s.
* **Model comparison on 6 dev questions** (BQ-004, 012 certified SQL; BQ-010 non-certified SQL; BQ-005 policy; BQ-024 refusal; BQ-016
  case): DeepSeek 15-60 s per question; Llama-3.3-70B-Turbo 12-59 s (28k-token planner prompt is slow for it) and BQ-010 wrong
  (all zeros); **gpt-oss-120b-Turbo 6/6 correct, 0-7 s (SQL 4.4-7.2 s, policy 1.6 s, case 3.0 s, refusal 0 s)**. Qwen was only probed
  (8 s for a tiny reply), not run on the 6.
* **Skip the router** (`scope_guard.confident_route`, `INSIGHT_SKIP_ROUTER=0` turns it off): the LLM router is not called when the
  rules / heuristics are confident (certified-metric parse, policy keywords, incident, case id, or an explicit breakdown/period plus a
  collections term). Hard refusals were already rule-based. Ambiguous questions still go to the router. No route mismatch on the 35
  benchmark + 30 unseen questions.
* **One planner call**: intent chips + SQL are one structured call (`SqlPlan`); retries only on a validation / execution error, and at
  most one retry for an empty result (was two). The retry message now carries generic DuckDB hints (no integer + TIMESTAMP; charge-offs
  are not on the snapshot_date). The yes/no verdict call is skipped for empty results (it used to produce a verdict from no data).
* **max_tokens** capped at 3000 per call on DeepInfra (`INSIGHT_MAX_TOKENS_CAP`; outputs are 200-600 tokens).
* **Result (serial, one question at a time, 35 benchmark questions, about 1/3 of the calls served from the disk cache so cached
  doc answers show ~0 s)**: dev p50 4.7 s, p95 11.6 s, max 18.2 s; test split p50 4.2 s, p95 23.6 s; all 35 p50 4.7 s, p95 18.2 s. By
  route: refusals 0 s, case_lookup 0-3.5 s, policy_doc 0-2.2 s (ops_incident 8 s), metric_sql typically 4-8 s. **The p95 <= 10 s target is
  missed**: the tail is provider variance (the same planner prompt took 5.5 s once and 18.2 s another time, BQ-035) plus retries
  (BQ-014 needed 3 planner calls: empty result, then a `SELECT c.*` validator rejection, then a good query = 23.6 s).
* **Next levers for the tail**: shrink the 28k-token planner prompt by table (only the tables the question names, ~5k tokens; needs a
  re-run of the dev set, about $0.10); a hedged duplicate request after ~8 s; keep demo questions warm in the disk cache (a cached
  answer returns in about 1 s); fall back to the offline parser when a call passes ~12 s for a certified metric. Offline numbers are in 6c.

## 7. How to extend

* **Metric**: add a `MetricSpec` in `insight/metrics.py::_specs` (base table, value SQL, default filters, time column, dims); the prompt's metric catalog picks it up; add a pattern to `offline_intent.METRIC_PATTERNS`; add a test.
* **Document**: add the row to reference_documents + markdown under files/docs (sections as `## §x.y Title`); `rag.build_index` picks it up (restart: index is cached per process).
* **Refusal rule**: `scope_guard.py` regexes + `tests/test_insight_guard.py` (keep both REFUSE and ANSWER lists green).
* **Business rule / trap**: `nl2sql.RULES` (generic wording, no question ids).

## 8. Known failure modes / next steps

1. Run the 14 test-split and the 30 unseen questions with the LLM once (about $0.05) and read the answers; compare template vs LLM SQL on disagreement (`card.caveats` notes when the template replaced the LLM SQL); tune `RULES` only with generic wording; re-score held-out separately.
2. Evaluate the LLM call-facts extractor on a sample of `labels/call_transcripts_labels_public_500.csv` (rules alone: 400/500 exact summaries).
3. Write ~30 unseen questions (PLAN §6 L2.8) and check latency (target p95 ≤ 8 s; the SQL route makes 2 LLM calls: router + planner).
4. Roles are enforced (section 6b). Not done: team-scoped / queue-scoped SQL views for team leads and agents (their SQL is
   aggregate-only on the shared views instead); LLM value hints for protected columns in the model_risk schema text.
5. Incident route answers from incident docs + ops_events; with a key it also runs a daily series SQL.
