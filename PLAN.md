# Collections360: End-to-End Build Plan

> **Team change (4 Oct):** Shardul Joshi left the team; Layer 4 is now owned by Naman. The plan below is kept as written.

Sources:
- `TooManyCooks_SystemDesign.pdf` (our Round 1 design)
- `CIBC Hackathon Build Phase - Instructions.pdf` (organisers' rules and deliverables)

This plan turns the design into a working system by the deadline. Where the two PDFs disagree, the instructions win, and each change is logged in §10 so it can go straight into the README.

> **Clock:** the build started 3 Oct, 9:00 AM IST. **Submission deadline is 4 Oct, 9:00 PM IST, and commits after that are ignored.** From 12:00 PM on 3 Oct that leaves **~33 hours**. Our own target is everything committed by **8:30 PM, 4 Oct**.

---

## 0. What we are graded on

| Criterion | Weight | What it means for the plan |
|---|---|---|
| Technical quality and working demo | 30% | All 4 layers connected end to end on **real data**. The **benchmark answers score counts here**, and judges also ask **unseen questions live**. |
| Business understanding | 20% | Cure-rate framing, guardrail metrics and the $ sizing from the design, backed by numbers from the real data |
| Presentation and storytelling | 20% | Demo video of 5 minutes or less, pitch deck of 10 slides or less. Budget real time for both (§7). |
| Innovative ideas | 15% | Precision-first matching with a steward queue, a hardship safeguard that can only lower pressure, editable intent chips, "Why not X?", decision replay |
| Team work | 15% | **Every member commits under their own GitHub account, all the way through.** Use small PRs, and the README says who built what. |

**Hard rules from the organisers.** Each one needs a test or something visible in the demo:
1. Every decision shown to an agent has a plain-English reason.
2. A human can review anything that affects a customer.
3. No protected attributes in decisions: gender, marital status, citizenship, household, newcomer, **accessibility, vulnerability**, accent.
4. Financial hardship is flagged.

**Required deliverables:**
- **Layer 1:** a raw → curated → golden C360 pipeline in code, ID matching across the **five source systems** with a match confidence, and DQ checks
- **Layer 2:** plain-English Q&A over the C360, with the SQL or sources shown and out-of-scope questions refused
- **Layer 3:** features from structured data **and** from text or voice, with one definition used for both training and live scoring
- **Layer 4:** a working model or agent, a plain-English explanation of each decision, and a human review or override point

---

## 1. Submission checklist

Everything except the video and deck goes in the repo.

| # | Deliverable | Where | Owner | Due |
|---|---|---|---|---|
| S1 | Private GitHub repo, organisers added as collaborators (details TBC by organisers), commits throughout | GitHub | Arya | **Done 3 Oct** |
| S2 | README: how to run, **what changed from the design and why**, **which AI tools we used and for what**, who built what | `README.md` | All (Arya edits) | 4 Oct 6 PM |
| S3 | Final architecture diagram | `docs/architecture.pdf` or `.png` | Arya | 4 Oct 5 PM |
| S4 | Data contract for golden C360, based on the example **DC-COLL-001** in `files/docs/data_contracts/`: owner, schema, quality rules, allowed uses, refresh | `contracts/c360_customer.yaml` | Arya (L1) | 4 Oct 2 PM |
| S5 | DQ report: each issue found, **how many records it affected**, how we handled it. Generated from pipeline counts. | `docs/data_quality_report.md` | Arya (L1) | 4 Oct 4 PM |
| S6 | Benchmark answers CSV in the release's template format (`question_id, answer, sql_or_sources, refused`), covering **all released questions plus the extras released 4 Oct 7 PM**, produced by the system with no hand edits | `submission/benchmark_answers.csv` | Arya (L2) | 4 Oct 8:15 PM |
| S7 | Demo video, ≤ 5 min, unlisted YouTube or Drive, on real data | link in form | All | 4 Oct 7 PM |
| S8 | Pitch deck, ≤ 10 slides, PDF | form | All | 4 Oct 7 PM |
| S9 | Submit the form | — | Arya | 4 Oct 8:45 PM |

---

## 2. The data

```bash
pip install -U huggingface_hub
hf download nuxsh/maple-collections-hackathon --repo-type dataset --local-dir maple_data
cd maple_data && unzip maple_collections_release.zip
```

- The download is ~10 GB unzipped (we have 42 GB free). **Skip `maple_collections_voice.zip`** (2.4 GB of WAVs). Acoustic features were QA-only in our design, and the transcripts JSON already gives us text features.
- **Read `maple_collections_release/README.md` first.** It covers file conventions, loading code, each system's customer key, and the benchmark format.
- **Contents:**
  - 31 tables (CSV and Parquet)
  - call transcripts (JSON)
  - policy documents
  - a data dictionary
  - **500 public labels each for notes and transcripts**, which we use to evaluate the text extractor instead of hand-labelling
  - the benchmark questions, a dev answers file and the answers template
- **Scale:** Maple Bank has 1,000,000 customers, data from Oct 2016 to Sep 2026, and a **snapshot date of 28 Sep 2026**. Use the snapshot date as "today" for every as-of computation, never the wall clock.
- **Known issues, deliberately planted:** duplicates, missing values, mixed date formats, mismatched IDs, schema drift. Each one we handle becomes a row in the DQ report.
- **Tooling:** use DuckDB or Polars only. Never load whole tables into pandas.
- **Dataset problems** go to the organisers' doubts channel.
- Add `maple_data/` to `.gitignore` and never commit the data.

---

## 3. Stack (demo vs production)

**Python: pin 3.12 with `uv`.** The machine has 3.14, which spaCy, Splink, Feast and LightGBM may not have wheels for yet.

| Concern | Demo choice | Fallback if it costs too much time | Production (slide only) |
|---|---|---|---|
| Storage / compute | DuckDB on Parquet (Polars where convenient) | — | Spark / Delta |
| Transformations | dbt-duckdb (bronze → silver → gold) | — | same dbt on Spark |
| Orchestration | Dagster (dbt assets + Python assets) | Makefile targets | Dagster + Kafka CDC |
| Data quality | dbt tests + quarantine tables → auto-generated DQ report | — | + Great Expectations |
| Drift / anomaly | Evidently on row counts, nulls, distributions | pandas stats on samples | Evidently, scheduled |
| Identity resolution | Splink 4 (DuckDB backend) | — | Splink on Spark |
| PII redaction | Presidio (EN+FR) + regex recognisers | regex only (the data is synthetic, so this is governance theatre, not a blocker) | Presidio service |
| Text extraction | `claude-haiku-4-5` via the Batches API, structured output | Sonnet on a stratified sample | self-hosted 8B in-region |
| Layer 2 LLM | `claude-sonnet-5-5` | — | in-region endpoint |
| Embeddings / RAG | bge-m3 + DuckDB `vss` + DuckDB FTS, fused with RRF | FTS only | pgvector |
| Semantic layer | Our own `metrics.yaml` (seeded from `metric_definitions`) → Jinja SQL | — | dbt Semantic Layer |
| SQL validation | sqlglot | — | + Unity Catalog / RLS |
| Feature store | Feast (file offline store, SQLite online store) | Our own module with the same API | Feast + Redis |
| Models | LightGBM + isotonic calibration, SHAP, MLflow | pickle + version hash | MLflow registry |
| Optimiser | greedy under capacity → OR-Tools CP-SAT | greedy only | OR-Tools |
| Fairness | Fairlearn (offline only) | — | — |
| Services / UI | FastAPI + Streamlit | — | — |

**API costs are ours.** Before any batch job, count the tokens and set a budget cap.

---

## 4. Repo layout

```
collections360/
  maple_data/                # gitignored: the release
  data/                      # gitignored: bronze/ silver/ gold/ parquet, c360.duckdb
  governance/
    column_tags.yaml         # from the data dictionary: Direct PII / Quasi-ID / Protected / Restricted
    roles.yaml               # agent / team_lead / supervisor / analyst / model_risk → views, columns
    policy_rules/            # versioned guardrail rules (YAML)
  contracts/c360_customer.yaml   # S4, built from DC-COLL-001
  ingest/                    # bronze loaders (batch_id, record_hash, extract_ts)
  dbt/                       # silver, gold, tests, contract enforcement
  identity/                  # exact links, Splink, clustering, survivorship, steward queue
  nlp/                       # redact.py, extract.py, rag/
  insight/                   # Layer 2: scope_guard, intent, compiler, validator, executor, answer_card
  features/                  # Feast repo
  models/                    # training, calibration, SHAP, action effects, backtest
  decisioning/               # guardrail, safeguard, optimiser, explain, decision_log
  api/                       # FastAPI
  app/                       # Streamlit pages
  orchestration/             # Dagster
  eval/                      # match F1, AUC, backtest, fairness, refusal accuracy
    run_benchmark.py         # S6: questions file → answers CSV, no hand edits
  docs/                      # architecture diagram, DQ report, design_changes.md
  submission/                # benchmark_answers.csv
  tests/                     # CI blockers: protected cols, monotone safeguard, prompt injection
```

---

## 5. Interfaces to freeze by 1:30 PM, 3 Oct

Write these from the **real** release README and data dictionary, not the PDF's guesses.

1. **`governance/column_tags.yaml`**: generated from the data dictionary's sensitivity column. The protected list must include *at least* the organisers' eight attributes, plus our proxies (age/age_band, `fsa_income_index`, `urban_rural`, child-benefit deposits, voice features). *(Arya)*
2. **Source-key map**: for each of the five source systems, its customer key and its table. Taken from the README. *(Arya)*
3. **Gold tables**: `c360_customer` (per contract), `identity_crosswalk`, `case_360`, `contact_events`, `text_insights`. Schemas as in v1 of this plan.
4. **Feature list**: `feature_name, entity, family, source, decision_allowed, owner`.
5. **`NBAResponse`**, **`AnswerCard`** and **`decision_log`**: Pydantic models, as in v1 of this plan.
6. **Benchmark I/O**: `run_benchmark.py --questions <file> --out <csv>`, which calls the same `/ask` pipeline the UI uses. The `refused` column comes straight from the scope guard.

---

## 6. Workstreams

**Owners** (in build order):

| Layer | Owner | Includes |
|---|---|---|
| 1. Data Product Factory | **Arya** | bronze/silver/gold, identity resolution, DQ report, data contract |
| 2. Insight and NLP | **Arya** | scope guard, NL→SQL, RAG, answer card, `run_benchmark.py` |
| 3. Feature Store | **Naman** | structured features, redaction + LLM text extraction (notes and transcripts), Feast, parity test |
| 4. Models and Decisioning | **Naman** (originally Shardul) | guardrail, hardship safeguard, models, optimiser, explanations, review flow, backtest |
| Glue: app shell, governance, CI, README, deck | **Arya** (whatever is left) | secure views, Streamlit shell, fairness, audit replay |

Each person commits their own layer's work under their own GitHub account (teamwork is 15% of the grade).

### Layer 1: Data Product Factory (Arya)

1. **Bronze**
   - Load all 31 tables as-is, adding `batch_id`, `record_hash` and `extract_ts`.
   - Profile each table: rows, null %, key cardinality, date-format mix and drifted columns.
   - Every issue found gets an entry in the **issue register** (`dq_issues` table: issue, table, column, rows affected, handling). The DQ report (S5) is rendered from this table.
2. **Silver (dbt)**
   - Cast types, dedupe and keep history.
   - Standardise names, DOB (all formats plus a day/month-swap ambiguity flag), phone (E.164), postal code (A1A 1A1 and FSA) and employer.
   - Recompute buckets from DPD.
   - Map schema-drifted columns through the contract (e.g. `channel` → `channel_v2`).
3. **Identity resolution across the five source systems**
   - **Exact links:** `national_id_hash`; collections ref → CRM; loan PAD account → deposit holder. Duplicate-of hints are features, not links.
   - **Splink:** tight blocking rules, because there are 1M+ records per system. Pairs are scored on name with nicknames, DOB with swaps, phone, postal, email and employer. Train with EM.
   - **Clusters:**
     - auto-link at p ≥ 0.95
     - a national-ID conflict goes to the steward
     - joint holders become relationships, not merges
     - the oldest ID persists, and every change is logged
   - **Steward queue:** 0.70–0.95, with an LLM "what differs" note.
   - **Precision gate:** check the README for ground-truth match labels. If there are none, hand-label ~300 pairs, report P/R/F1 per threshold, and gate auto-links at ≥ 99.5% precision.
4. **Gold**
   - `c360_customer`, `case_360` and `contact_events`, with `field_lineage` and `dq_status`.
   - Survivorship: the most recent verified value wins, except for consents and protections, which take the most restrictive value.
5. **Quality**
   - dbt tests Q1–Q8, with failing rows sent to `quarantine.*`.
   - Evidently drift report.
   - Data contract YAML (S4).
6. **AI engineering copilot (light)**
   - Use Claude to draft dbt models and tests for 2–3 tables, and keep the PR to show.
   - Feeds the README's "AI tools used" section.

**Done when:** `make build` runs on the full 1M-customer data, the steward queue has items, match P/R/F1 is reported, and the DQ report is generated.

### Layer 3: Feature Store (Naman)

1. **Feast entities:** `golden_customer_id`, `case_id`, `agent_id`, `account_key`.
2. **Structured families**, from history tables only, as of the decision date:
   - delinquency and payments
   - promises
   - cash flow and bureau
   - contactability (RPC by channel × time band; click→payment, not opens)
3. **Text family** (required by the brief), from `text_insights` over notes **and call transcripts**:
   - hardship likelihood + evidence
   - stated reason
   - promise amount and date
   - dispute, complaint, cease request
   - sentiment

   Hardship features are `safeguard_only`. Notes count only if edited before the decision timestamp.
4. **Point-in-time training set:** one row per case per decision date, labelled with cure within 30 days.
5. **Serving and tests:**
   - Materialise to the SQLite online store.
   - **Parity test** that online equals offline. This is the demo proof of "one definition for training and serving".
   - CI test: training columns must not overlap protected attributes, proxies, or features tagged `decision_allowed=no`.

**Done when:** `get_online_features(case_id)` takes under 20 ms and the parity test passes.

### Layer 3 text features: redaction and LLM extraction (Naman)

1. Run Presidio + regex redaction to set `redaction_status`. The data is synthetic, so this demonstrates governance rather than being a requirement. **Cut it if it is slow.**
2. **Scope:** open-case notes and transcripts from the last 90 days before 28 Sep 2026. Count tokens and estimate cost first. **Submit the Haiku batch by ~6 PM on 3 Oct** so it finishes overnight.
3. **Structured output** with the `text_insights` schema.
   - Note text is treated as untrusted data, and the model gets no tools.
   - `evidence_quote` must be an exact substring of the note, otherwise the flag is dropped.
   - Include a prompt-injection test set.
4. **Evaluate on the 500 public labels** each for notes and transcripts. Report P/R overall and split EN vs FR, against a keyword baseline.

### Layer 2: Insight and NLP (Arya)

**This layer carries the benchmark score and the judges' live questions, so it gets the most iteration time.**

**Pipeline:** `/ask` → scope guard → intent chips → compile → sqlglot validate → execute on role views → answer card.

1. **Scope guard**
   - Hard rules run first: protected attributes, bulk PII, write or advice requests, and groups smaller than k.
   - Then an LLM router returns `metric | policy | case_lookup | out_of_scope` plus a reason.
   - **Refusals must be precise.** Over-refusing loses benchmark points just like wrong answers do.
2. **Intent**
   - The LLM fills `{metric, filters, dimensions, time}`, constrained to enums from `metrics.yaml`.
   - The UI shows these as chips. Editing a chip recompiles without calling the LLM.
3. **Compile**
   - Certified metrics compile deterministically.
   - Anything else gets LLM SQL over gold views, with the schema and column descriptions from the data dictionary in the prompt.
   - On an execution error, retry once with the error message.
4. **Validate** (sqlglot)
   - SELECT only
   - role allow-list
   - no PII or protected columns
   - inject `LIMIT`
   - cost cap
   - small-group suppression
5. **Answer card**
   - result, SQL, sources, freshness and follow-ups
   - The summary's numbers are checked against the result.
   - The `answer` field for the benchmark is a **concise, machine-scorable** value (match the dev answers file's style). The narrative goes in the UI only.
6. **RAG** over the policy documents (current versions only) and hardship programs.
   - Hybrid BM25 + bge-m3.
   - The answer cites document IDs, or says "not found".
   - For the benchmark, `sql_or_sources` lists the documents used.
7. **Benchmark loop**
   - Run `run_benchmark.py` on the dev questions, diff against the dev answers file, fix and repeat.
   - Keep a held-out slice we don't tune on, so we can estimate the score honestly.
   - Run it **every few hours from 3 Oct night onward**, not just at the end.
8. **Live-question robustness**
   - Write ~30 of our own unseen questions in the brief's style (metrics, strategy comparisons, roll-rate drivers, policy look-ups, and refusals).
   - p95 latency target is ≤ 8 s.

### Layer 4: Models and decisioning (Naman; originally Shardul). This is where we go deep.

1. **Guardrail**
   - Deterministic, versioned YAML rules covering every rule in the design's table, with one unit test per rule.
   - Outputs the allowed actions plus a rule trace.
2. **Hardship safeguard (design change, see §10)**
   - Driven by **financial hardship only**: cash-flow signals, the LLM text flag with evidence, and agent-coded hardship.
   - Restricts the case to supportive actions, routes it to a specialist, and checks hardship-program eligibility by rules.
   - **Monotone:** a CI counterfactual test flips each hardship signal and asserts that pressure never rises.
   - **Vulnerability and accessibility are no longer used anywhere in the decision path**, because the organisers class them as protected.
3. **Models**
   - Calibrated LightGBM for P(cure), P(roll), P(PTP kept), P(contact | channel, slot) and expected amount.
   - Time-split train/validation/test. Report AUC, Brier score and calibration.
4. **Action effects**
   - S-learner + propensity model.
   - Low overlap → `confidence_flag = low`.
   - Doubly robust estimates for offline evaluation on randomly assigned cells.
5. **Optimiser**
   - `value = recovery − unit_cost_cad − friction`, under agent and channel capacity.
   - Greedy first, then CP-SAT for the nightly plan.
6. **Explanation** (required)
   - Top-3 SHAP features as plain-English templates.
   - The rule trace for every blocked option.
   - Hardship evidence quote.
   - "Why not X?" for each alternative.
   - No LLM on the real-time path.
7. **Human review** (required)
   - **Agent:** accept, modify or reject with a reason.
   - **Team lead:** approves the nightly plan before any (simulated) SMS or email.
   - **Supervisor:** approves hardship plans, settlements, legal and stop-contact.
   - Every decision is written to `decision_log` and can be replayed.
8. **Real-time `/nba/{case_id}`**, p95 under 300 ms.
9. **Backtest** against the incumbent `nba_recommendation_last` on randomly assigned cases.
   - Cure-rate lift, with guardrail metrics alongside it.
   - These numbers feed the business slide.

### App, governance and audit (Arya)

- **Secure views** per role, generated from the tags.
- **Streamlit pages:** agent (worklist, C360 with lineage and match confidence, NBA card, override), team lead, supervisor, steward, analyst ask box, audit (replay, fairness, monitoring, kill-switch).
- **Fairness:** Fairlearn on the protected attributes (offline only) — parity of recommended action intensity, plus proxy tests.
- **CI** (GitHub Actions): pytest, dbt tests, protected-column test, monotone test, injection set.

---

## 7. Timeline: clock times, IST

> **Status 4 Oct 02:30:** Arya's layers (1, 2, glue) are done. The live schedule and per-person checklists for the rest of 4 Oct are in `HANDOFF.md` §5, §6, §7b, which supersede the table below.

**Approach:** get one real customer working end to end through all four layers by **10 PM on 3 Oct**, then replace each stub with the real component. Long jobs (full Splink run, LLM batch, training) run **overnight** while people sleep in shifts.

| When | Arya: L1 Data | Arya: L2 Insight + glue | Naman: L3 Features + text | L4 Decisioning (Shardul, later Naman) | Checkpoint |
|---|---|---|---|---|---|
| **Sat 12:00–13:30** | Download + unzip, read README, source-key map | GitHub repo, `uv` env, `column_tags.yaml`, stubs | Count notes/transcripts, read public labels | Read dictionary, define cure label on real columns | **13:30 interfaces frozen** |
| 13:30–17:00 | Bronze + profiling + issue register | Benchmark files + format; `metrics.yaml`; FastAPI + Streamlit shell | Redaction; extraction prompt tuned on public labels | Guardrail rules + tests | |
| 17:00–22:00 | Silver + exact links + Splink v1 + naive gold | Scope guard, intent, compiler, validator; secure views | **Submit Haiku batch (~18:00)**; structured feature views v1 | Agent page on stub NBA → real C360; PIT training set (with Naman) | **22:00 thin slice end to end on real data** |
| 22:00–02:00 | Clustering, survivorship, Q1–Q8, quarantine | **`run_benchmark.py` v1 on dev questions**; RAG index | Feast + SQLite online store, PIT joins | LightGBM + calibration + SHAP; decision log, override flow | |
| **02:00–08:00** | Staggered sleep, about 5 h each. Overnight jobs: full Splink, batch results, model training. One person is always awake to watch the jobs. | | | | |
| **Sun 08:00–13:00** | Match P/R/F1, steward queue, data contract YAML | Benchmark loop, answer card, analyst + steward + audit pages | text_insights load + eval; text feature view; parity test | Safeguard + monotone test, optimiser, real `/nba`, team lead + supervisor pages, backtest | **13:00 all components real** |
| 13:00–17:00 | DQ report generated, Evidently | Our own unseen-question set; fairness; architecture diagram; README; CI green | Online/offline parity proof for demo; help Layer 4 | Action effects, CP-SAT plan, latency test | **17:00 feature freeze** |
| 17:00–19:00 | Rehearse the demo script on real data and record the video. Finish the deck. Fix bugs only. | | | | **19:00 video + deck done** |
| **19:00–20:15** | Extra benchmark questions released → run `run_benchmark.py` unchanged → check CSV format → commit | | | | **20:15 CSV committed** |
| 20:15–21:00 | Final README pass, last commit by **20:30**, submit the form by **20:45**. No commits after 21:00. | | | | **Submitted** |

---

## 8. Demo script (≤ 5 min, real data)

1. **(0:30)** The problem: up to 9 screens and different IDs for one customer, and hardship gets missed. One sentence on the business sizing.
2. **(0:45) Layer 1:** a real customer with keys in all five systems → one golden ID with match confidence and field lineage. Show one steward-queue item and the DQ report headline numbers.
3. **(1:30) Layer 4:** an agent opens a case → NBA card with reasons, blocked rules and "Why not X?". The agent overrides with a reason, and the override is logged.
   - Hardship case: the evidence quote from a note or transcript → supportive actions only → specialist routing → supervisor approval.
   - The team lead approves the nightly plan.
4. **(1:00) Layer 2:** three brief questions, each with chips, an answer card and the SQL. Fix a misread chip. Show one refusal.
5. **(0:30) Layer 3:** the same feature values offline and online (parity test), and the text features feeding the card.
6. **(0:45) Trust:** decision replay, fairness check, monotone test, kill-switch. End on the eval numbers.

---

## 9. Evaluation checklist (numbers for the deck)

| Area | Metric |
|---|---|
| Identity | P/R/F1 per threshold; auto-link precision |
| DQ | Issues × records affected × handling; Q1–Q8 pass rate |
| Text | Hardship P/R on the 500 public labels, EN vs FR, vs keyword baseline |
| Layer 2 | Dev benchmark accuracy, refusal P/R, latency |
| Models | AUC, Brier score, calibration |
| Decisioning | Backtest cure lift vs incumbent; guardrail breaches = 0 |
| Fairness | Parity gaps per protected attribute; proxy tests |
| Serving | `/nba` p95; online/offline parity |
| Audit | Replay match = 100% |

---

## 10. What changed from the design (copy into README)

| Change | Why |
|---|---|
| Vulnerability and accessibility removed from the decision path. The safeguard uses financial-hardship signals only. | The organisers list both as protected attributes, not to be used in decisions. |
| Model IDs: `claude-sonnet-5-5` for Layer 2, `claude-haiku-4-5` (Batches) for extraction | The current model names differ from the design. |
| The data-residency question is closed. Redaction is kept as a governance demonstration but can be cut. | The data is synthetic, and the organisers allow any API. |
| Text extractor is evaluated on the organisers' 500 public labels instead of a hand-labelled set | Faster, and comparable across teams |
| Text features come from notes **and** call transcripts. Voice WAVs are not used. | The brief accepts text or voice. Acoustic features were QA-only in our design and could proxy protected attributes. |
| Benchmark is run through the dev answers / template flow plus a held-out slice | Matches the organisers' scoring |
| Demo uses our own `metrics.yaml` compiler and DuckDB `vss`/FTS instead of the dbt Semantic Layer and pgvector | Fewer moving parts. The production path is unchanged. |
| *(add as we go)* | |

---

## 11. Risks, cut list, open questions

**Cut in this order if behind:**
1. CP-SAT
2. Great Expectations and Evidently
3. Dagster (use Makefile targets)
4. Doubly robust estimates
5. Feast (use our own module with the same API)
6. Presidio (use regex only)
7. The near-real-time path

**Never cut:**
- the guardrail
- the hardship safeguard
- human review
- SQL validation
- the protected-attribute test
- the decision log
- `run_benchmark.py`

| Risk | Mitigation |
|---|---|
| Benchmark format or scoring surprises | Read the README's benchmark section first thing. Run the dev loop from Saturday night onward. |
| 1M-customer scale slows Splink or dbt | Tight blocking; run on a 50k sample until 22:00, then the full run overnight |
| LLM batch cost or latency | Estimate first, submit by 18:00 Saturday, Sonnet fallback on a sample |
| Label leakage | PIT joins only; CI test that no current-state case columns are in training |
| Final-hour rush | Feature freeze at 17:00, CSV committed by 20:15, last commit by 20:30 |

**Open questions:**
1. **Ground-truth match labels:** are they in the release? This decides whether we hand-label pairs.
2. **"Five source systems":** confirm which five from the README. The design assumes CRM, cards, loans, deposits and bureau, with collections linked by `coll_customer_ref`.
