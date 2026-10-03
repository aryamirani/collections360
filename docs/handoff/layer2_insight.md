# Layer 2: Insight and NLP (handoff)

Owner: Arya. Status: **built and tested; LLM runs pending an `ANTHROPIC_API_KEY` in `.env`.**
Everything deterministic works today (catalog, scope guard, validator, certified templates, doc
retrieval, case summaries, benchmark runner, scorer). Without a key the system answers with rules
and templates (dev 17/21 by our proxy scorer); with a key it uses `claude-sonnet-5-5`.

## 1. Interface (for `api/` and `app/`)

```python
from insight import answer, recompile, AnswerCard
card = answer("What was the promise-kept rate for promises due in August 2026?", role="analyst")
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
| `scope_guard.py` | rules (legal advice, write/action, bulk PII, protected ground incl. proxies, out-of-domain, case/doc route hints) -> LLM router (structured output) -> heuristic router fallback |
| `validator.py` | sqlglot: one SELECT, no DDL/DML/PRAGMA/COPY/ATTACH, allow-listed views only, no table functions, no blocked columns, no `SELECT *` on base tables, LIMIT appended |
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
uv run pytest -q tests/test_insight_*.py                # 106 tests, no API key needed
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
* Small-group suppression: for every role except `agent`, grouped results blank the metric cells of groups with a
  count column < k (k=5, `INSIGHT_K_ANON`; the gold includes a group of 8) and add a caveat.
* Coordinator confirmed: keep the BQ-020 legal-advice refusal and the FSA/postal refusals.
* Policy vs FAQ conflicts: policy wins (FAQ-COLL-001 Q1 says 6 months; POL-COLL-004 §4.2 says 3 months at 50%).

## 7. How to extend

* **Metric**: add a `MetricSpec` in `insight/metrics.py::_specs` (base table, value SQL, default filters, time column, dims); the prompt's metric catalog picks it up; add a pattern to `offline_intent.METRIC_PATTERNS`; add a test.
* **Document**: add the row to reference_documents + markdown under files/docs (sections as `## §x.y Title`); `rag.build_index` picks it up (restart: index is cached per process).
* **Refusal rule**: `scope_guard.py` regexes + `tests/test_insight_guard.py` (keep both REFUSE and ANSWER lists green).
* **Business rule / trap**: `nl2sql.RULES` (generic wording, no question ids).

## 8. Known failure modes / next steps

1. Run the dev benchmark with the key; compare template vs LLM SQL on disagreement (`card.caveats` notes when the template replaced the LLM SQL); tune `RULES` only with generic wording; re-score held-out separately.
2. Evaluate the LLM call-facts extractor on a sample of `labels/call_transcripts_labels_public_500.csv` (rules alone: 400/500 exact summaries).
3. Write ~30 unseen questions (PLAN §6 L2.8) and check latency (target p95 ≤ 8 s; the SQL route makes 2 LLM calls: router + planner).
4. Role-specific views (`governance/roles.yaml`) are not enforced in the validator yet: every role uses the same allow-list minus blocked columns.
5. Incident route answers from incident docs + ops_events; with a key it also runs a daily series SQL.
