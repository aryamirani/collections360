# Collections360

Team TooManyCooks (Naman Aggarwal, Arya Mirani). CIBC Hackathon build phase, on the Maple Bank synthetic dataset.

Collections agents work from five systems that share no customer key, so one person looks like five customers and
nobody can say why a call was or was not made. Collections360 builds one trusted customer view (a golden C360 over
1,017,474 people, matched across CRM, cards, lending, core banking and collections with a confidence on every link),
answers plain-English questions over it with the SQL or sources shown, and recommends a next best action for every
open case with a plain-English reason. A policy guardrail runs first, a hardship safeguard can only lower pressure,
a person reviews anything that affects a customer, and protected attributes never enter a decision (a CI test
enforces it).

| Submission item | Where |
|---|---|
| Code | this repository |
| Run instructions, design changes, AI tools | this README |
| Architecture diagram | [`docs/architecture.png`](docs/architecture.png), [`docs/architecture.pdf`](docs/architecture.pdf) |
| C360 data contract (from DC-COLL-001) | [`contracts/c360_customer.yaml`](contracts/c360_customer.yaml) |
| Data quality report | [`docs/data_quality_report.md`](docs/data_quality_report.md) |
| Benchmark answers | [`submission/benchmark_answers.csv`](submission/benchmark_answers.csv) |
| Phase 1 design, pitch deck | [`TooManyCooks_SystemDesign.pdf`](TooManyCooks_SystemDesign.pdf), [`docs/Collections360_pitch_deck.pdf`](docs/Collections360_pitch_deck.pdf) |
| Model, backtest and fairness reports | [`docs/model_card.md`](docs/model_card.md), [`docs/backtest_report.md`](docs/backtest_report.md), [`docs/fairness_report.md`](docs/fairness_report.md) |

## How to run

Needs `uv` (it installs Python 3.12), `make` and the GitHub CLI `gh` (the prebuilt data is a release asset of this
private repository).

```bash
gh repo clone aryamirani/collections360 && cd collections360
gh auth login            # once: needed to pull the prebuilt data release
make bootstrap           # environment, raw data, prebuilt gold/identity/DQ, local silver, Layer 2 cache
cp .env.example .env     # optional: DEEPINFRA_API_KEY or ANTHROPIC_API_KEY for the Layer 2 LLM path
make features            # Layer 3 feature store (~1 min)
make train               # Layer 4 models (~1 min)
make nba                 # nightly plan for every open case (~5 min)
make test                # ~570 tests; data-dependent tests skip when the data is absent
make app                 # Streamlit app on http://localhost:8501 (choose a role in the sidebar)
make api                 # FastAPI on http://localhost:8000 (docs at /docs)
make benchmark QUESTIONS="maple_data/maple_collections_release/data/benchmark_questions.csv submission/benchmark_questions_extra.csv"
make score-dev           # score the answers against the dev gold answers
```

`make help` lists every target. `make backtest fairness` regenerates the Layer 4 reports.

| Data | Source |
|---|---|
| `maple_data/` (raw) | the organisers' HuggingFace dataset `nuxsh/maple-collections-hackathon` (`make data-raw`, 2.3 GB zip, voice pack excluded) |
| `data/gold`, `data/identity`, `data/dq`, `data/quarantine` | prebuilt, GitHub release `data-v1` (`make data-pull`, ~1.1 GB in checksummed chunks) |
| `data/silver` | built locally from raw (`make bronze silver`, ~10 min, deterministic) |
| `data/features`, `data/models`, `data/decisions` | built locally (`make features`, `make train`, `make nba`) |

Without the release, `make rebuild` builds everything from raw (~25 min). "Today" is the snapshot date 2026-09-28
everywhere, never the wall clock. Without an LLM key, Layer 2 answers with rules and certified metrics (17/21 on the
dev set); with a key it adds the LLM router and NL to SQL (20/21). Layers 1, 3 and 4 use no LLM.

## Architecture

![Collections360 architecture](docs/architecture.png)

Four layers take the source systems to agent decisions, with governance around all of them. "AI" marks where AI/ML
is used and "HUMAN" where a person reviews, approves or overrides. The diagram is drawn by
[`docs/architecture_src/draw.py`](docs/architecture_src/draw.py).

### Layer 1: data product factory (`ingest/`, `dbt/`, `identity/`, `dq/`)

- **Bronze and silver:** 31 tables, 68,162,322 raw rows landed as immutable Parquet with batch id, record hash and
  extract time. Silver (dbt-duckdb) types, de-duplicates and maps schema drift, and keeps a `dq_flags` list on every
  row. Bad rows are quarantined, not dropped (127,526 re-keyed duplicate contacts).
- **Identity resolution** across the five systems: exact keys, then Splink probabilistic matching, then constrained
  clusters, with uncertain pairs sent to a data steward. 3,198,426 source records resolve to 1,017,474 golden ids
  (63,463 span all five systems). Auto-links (p ≥ 0.95) have 99.961% precision and 99.739% recall against ground
  truth found in the data that matching never uses. 6,103 pairs wait for a steward, and steward decisions feed back
  into matching. Every link has a confidence, a rule and a timestamp.
- **Gold:** `c360_customer` (one row per golden id), `case_360` (367,229 cases) and `contact_events` (2,560,811
  contacts). Consents take the most restrictive value across linked records and every field keeps its lineage. The
  contract's quality rules Q1 to Q12 pass with 0 failing rows (`make contract-check`).
- **Data quality:** a register of 101 checks (80 with findings), each with the records affected and how it was
  handled, rendered to the DQ report from pipeline counts. Examples: 1,255,152 non-ISO snapshot dates parsed,
  1,005,143 missing DPD values, 461,396 bucket/DPD mismatches recomputed, 156,837 CIFs re-padded, 9,918 shifted
  bureau columns repaired. A drift monitor (PSI on counts, nulls and distributions) writes `docs/drift_report.md`.

### Layer 2: insight and NLP (`insight/`, `eval/`)

- `insight.answer(question, role)` returns an answer card: the result, the SQL or cited sources, freshness and a
  short summary.
- A scope guard refuses with a reason: legal advice, protected grounds and their proxies (e.g. FSA breakdowns), bulk
  PII, write actions, out of scope.
- Editable intent chips, then a certified metric (14 of 15 metrics compile deterministically) or LLM NL to SQL,
  then a sqlglot validator (one SELECT, approved views, no blocked columns), role views and small-group suppression.
- Policy questions use BM25 retrieval over the current policy versions with section citations; case questions
  summarise the latest call transcript with names and phones masked.
- Dev set: 20/21 with the LLM, 17/21 without; all 12 dev gold SQL statements reproduce. All 50 questions (35
  released, 15 extra) are answered in `submission/benchmark_answers.csv`, produced only by `eval/run_benchmark.py`.

### Layer 3: feature store (`features/`)

- One registry (`features/definitions.py`) computes the offline training set and the online store, so training and
  serving share one definition. A parity test recomputes 200 open cases × 111 features offline and finds 0
  mismatches with the online store.
- 111 features in 7 families; 105 may be used in decisions and 6 hardship-derived ones are safeguard-only. Every
  feature reads only data from before its as-of date and no protected or proxy column (CI checks
  `features/feature_list.yaml`).
- Text features from 760,594 agent notes and 25,000 call transcripts, in English and French: hardship with the exact
  evidence quote, promise amount and date, dispute, complaint, cease request, sentiment. Extraction is rule-based. On
  the organisers' 500 public labels, hardship precision and recall are 0.99 to 1.00 (in-sample: the rules were written
  against those labels).

### Layer 4: models and decisioning (`decisioning/`, `models/`)

- **Policy guardrail:** 24 versioned contact rules (`governance/policy_rules/contact_rules.yaml`), each citing its
  policy section: stays, deceased, representatives, disputes, consents, local permitted hours, Sundays and holidays,
  the 7-day call cap, voicemail, contact at work, French service. Every decision carries the full rule trace.
- **Hardship safeguard:** financial hardship limits a case to supportive actions, checks programme eligibility,
  routes to a specialist and needs approval. A property test over 2,695 counterfactual pairs finds 0 cases where
  hardship raised pressure.
- **Models:** a calibrated LightGBM P(cure within 30 days) trained on decision points through the life of each case,
  and an action-response model (P(promise or payment) for each contact action) that ranks the allowed actions by
  expected recovery net of channel cost. Each recommendation shows its policy reason, the value comparison and the
  top TreeSHAP drivers in plain English. Details: `docs/model_card.md`.
- **Human review:** agents accept, modify or reject with a reason. The nightly plan for all 96,000 open cases is
  allocated under channel and agent-shift capacity, and automated messages are held until a team lead approves.
  Supervisors approve settlements, legal referrals, stop-contact and specialist-level hardship programmes. Every
  decision is logged and can be replayed field by field, and a kill-switch reverts to the incumbent engine.
- **Backtest:** on today's 96,000 open cases, 70.0% of the incumbent's recommendations break a contact rule or the
  hardship safeguard, against 0 for Collections360; mean pressure falls from 2.35 to 0.70 (2.44 to 0.45 on hardship
  cases). Off-policy on 128,757 historical contacts of randomly assigned cases, the estimated response rate rises
  from 11.9% to 13.0% and cost per contact falls from $1.48 to $0.56. No cure-rate lift is claimed: the randomised
  strategy cells cure at the same rate, so that needs a live randomised trial. Details: `docs/backtest_report.md`.
- **Fairness (offline, model risk only):** pressure gaps and disparate-impact ratios by protected group, against the
  incumbent. Flags are reviewed by model risk; vulnerable customers get less pressure because the hardship safeguard
  applies to them more often. Details: `docs/fairness_report.md`.

### Governance, API and app (`governance/`, `api/`, `app/`)

1,419 columns tagged (18 protected, 47 proxies, 65 blocked from decisions); seven roles with masked, row-scoped
secure views. FastAPI exposes the C360, Q&A, NBA, plan, approvals, decision log, replay and steward endpoints. The
Streamlit app has a page per role: agent desktop, team lead, supervisor, data steward, analyst and audit. GitHub
Actions runs the tests, with the governance and API tests blocking.

## What changed from the phase 1 design, and why

| Change | Why |
|---|---|
| Vulnerability and accessibility are out of the decision path; the safeguard uses financial-hardship signals only, and `hardship_reason` is treated as a proxy | The organisers list both as protected attributes |
| Splink 5 instead of Splink 4 | The version `uv` resolved; the precision-first design is unchanged |
| A Makefile and GitHub Actions orchestrate instead of Dagster | Fewer moving parts on an 8 GB laptop; Dagster was on the planned cut list |
| BM25 retrieval only, no embeddings or vector store | The document set is small and keyword search with citations was enough |
| Our own certified-metric compiler instead of the dbt Semantic Layer | Deterministic, unit-tested SQL with fewer moving parts |
| The benchmark path uses raw-parity views, with the DQ-corrected figure in the caveat | The organisers' gold answers use raw semantics (they count duplicate contacts) |
| Our own PSI drift monitor instead of Evidently; dbt tests and our DQ register instead of Great Expectations; rule-based masking instead of Presidio | Cheaper and enough for the scope; all were on the cut list |
| Gold, identity and DQ ship as a GitHub release and silver is built locally | The upload link was too slow for the 3 GB silver layer, which builds deterministically |
| Identity is evaluated on ground truth found in the data instead of hand-labelled pairs | The release contains usable ground truth (account snapshots, a shared national-id hash) |
| Layer 2 LLM is `openai/gpt-oss-120b-Turbo` on DeepInfra instead of Claude Sonnet (Anthropic remains supported) | Cost and latency on our budget; responses are cached and spend is capped |
| Text extraction is rule-based instead of an LLM batch, from notes and transcripts, not voice | No cost, deterministic, evaluated on the public labels; acoustic features could proxy protected attributes |
| Our own feature registry (Parquet offline, SQLite online) instead of Feast; greedy allocation instead of OR-Tools; our own fairness metrics instead of Fairlearn | Lighter for the time available; the registry keeps Feast's concepts and a parity test proves train = serve |
| The NBA ranks actions with a contact-level response model, not a cure-uplift model | The randomised strategy cells show no cure difference, so cure outcomes cannot rank actions; contact outcomes can |

## AI tools used

- **Claude Code (Anthropic)** was the coding assistant throughout: it wrote and ran code, dbt models, tests, the
  diagram script and documentation under the team's direction, and was used for code review. Every change was
  reviewed before commit and each person committed under their own account; commits carry no AI attribution lines.
- **LLM at runtime (Layer 2 only):** `openai/gpt-oss-120b-Turbo` on DeepInfra for routing when the rules are not
  confident, NL to SQL, document answers and call summaries, with a disk cache and a spend cap. Without a key the
  system uses rules and certified metrics.
- **No LLM on the decision path:** the guardrail and safeguard are rules, the models are LightGBM, and the reasons are
  fixed templates over TreeSHAP values. Text extraction is rule-based.
- **No AI edited the benchmark answers:** `submission/benchmark_answers.csv` is produced only by
  `eval/run_benchmark.py`.

## Who built what

| Person | Built |
|---|---|
| Arya Mirani | Layer 1 (bronze, silver, identity resolution, gold, DQ report, drift monitor, data contract), Layer 2 (scope guard, NL to SQL, RAG, roles, benchmark runner), Layer 3 (feature store, text extraction), the Layer 4 guardrail and hardship safeguard, governance, API, app shell, CI, data release tooling |
| Naman Aggarwal | Layer 4 models and decisioning (cure and action-response models, value scorer and reasons, nightly plan under capacity, review queues, replay, kill-switch, backtest, fairness), the team lead, supervisor and audit pages, and a full rebuild from a fresh clone as a reproducibility check |

Shardul Joshi was part of the team for the phase 1 design.

## Repository layout

| Path | What |
|---|---|
| `ingest/`, `dbt/`, `identity/`, `dq/` | Layer 1: bronze, silver and gold, identity resolution, DQ register and drift monitor |
| `insight/`, `eval/` | Layer 2: Q&A pipeline; benchmark runner and scorer |
| `features/` | Layer 3: feature registry, offline and online stores, text extraction |
| `decisioning/`, `models/` | Layer 4: guardrail, safeguard, scorer, plan, review, replay; training, backtest, fairness |
| `governance/`, `contracts/` | column tags, roles, secure views, policy rules; the C360 data contract and its validator |
| `api/`, `app/` | FastAPI service and Streamlit app |
| `scripts/` | data release packaging |
| `tests/` | unit, data, governance and API tests |
| `docs/` | architecture diagram, DQ, drift, model, backtest and fairness reports, pitch deck |
| `submission/` | benchmark answers and the extra questions |
