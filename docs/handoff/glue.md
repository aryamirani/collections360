# Glue: governance, data contract, API, app, CI

Owner: Arya (glue workstream). Last updated: 3 Oct 2026, evening IST.
Read `HANDOFF.md` and `PLAN.md` first. This file is the contract between the glue code and the other layers. **§5 (Layer 3) and §6 (Layer 4) are the interfaces the layers implement; both are built.**

## 1. Status

| Piece | Path | Status |
|---|---|---|
| Column tags (from the dictionary + our protected/proxy rules) | `governance/build_tags.py` → `governance/column_tags.yaml` | done |
| Roles and per-role secure views | `governance/roles.yaml`, `governance/views.py` | done |
| Tag lookup, feature-list and contract checks | `governance/tags.py`, `governance/checks.py` | done |
| CI blocker tests | `tests/test_governance.py`, `test_governance_views.py`, `test_governance_contract.py` | done (49 pass, 2 skip until features/gold exist) |
| Gold C360 data contract (deliverable S4) | `contracts/c360_customer.yaml`, `contracts/validate.py` | done; validator waits for `data/gold/c360_customer.parquet` |
| Shared Pydantic interfaces | `api/schemas.py` | done |
| FastAPI | `api/main.py` (+ `services.py`, `decision_log.py`, `nba_provider.py`) | done; `/nba` serves Layer 4 (`decisioning.nba.recommend`) |
| Streamlit shell | `app/Home.py`, `app/pages/1..6_*.py`, `app/common.py`, `app/components.py` | done; NBA / plan / supervisor / fairness areas are placeholders |
| Makefile | `Makefile` | done (`make help`) |
| CI | `.github/workflows/ci.yml` | done: uv sync, ruff (advisory), governance blocker + API tests (blocking), all tests (advisory: `tests/test_insight_validator.py` needs `schema.json`, which CI does not have; it should skip without `maple_data/`, then make the step blocking) |

## 2. Commands

```bash
make tags              # regenerate governance/column_tags.yaml (needs maple_data/)
make test-governance   # the CI blocker
make test-api          # API tests on synthetic data
make contract-check    # contract rules Q1-Q10 on data/gold/c360_customer.parquet
make api               # uvicorn api.main:app on :8000, docs at /docs
make app               # streamlit on :8501
uv run python -m governance.views --role agent --table customers --source data/silver/customers.parquet --agent-id AG-7224
```

Demo customer with keys in all five systems: `GC-00002938E115` (CRM `EUH-5504`, open case `CS-2026-629664`, agent `AG-7224`).

## 3. Governance

**Tags** (`governance/column_tags.yaml`, 1,419 columns in 31 tables: every dictionary column plus `deposit_accounts.overdraft_dpd*` from `schema.json`). Each entry has `tag`, `decision_allowed`, optional `proxy`, `ground`, `dictionary_tag` (when we changed it) and `reason`.

| tag | count | | decision_allowed | count |
|---|---:|---|---|---:|
| Direct PII | 38 | | yes | 1,236 |
| Quasi-identifier | 20 | | safeguard_only | 19 |
| Protected attribute | 18 | | no | 164 |
| Restricted (financial hardship) | 20 | | | |
| none | 1,323 | | | |

There are 47 proxies and **65 columns blocked from decisions** (Protected attribute or proxy). 26 tags were changed from the dictionary.

- **Protected (the organisers' list):** gender_code, marital_status, citizenship_status, household_size, dependants_count, newcomer_program_flag and newcomer_arrival_date, accessibility_needs_flag and accessibility_type, all `vulnerability_*` columns (including `collections_cases.vulnerable_customer_flag` and `contact_history.vulnerability_disclosed_flag`, which the dictionary leaves untagged), `customer_accent_region`, and `ccb_deposit_flag` (child benefit).
- **Proxies** (`proxy: true`, `decision_allowed: no`), each with a reason in the YAML:
  - age: `age`, `age_band`, `employment_status` (retired/student), `income_source` (pension_cpp_oas), `cpp_oas_deposit_flag`
  - gender and marital status: `salutation`, `third_party_relationship`, `collections_cases.hardship_reason` (its values include separation, disability, illness and bereavement)
  - citizenship: `id_document_type` (passport, pr_card)
  - household: `transactions.benefit_type`
  - accessibility: `provincial_benefit_flag`
  - geography/income: FSA, `urban_rural`, `geo_lat/lon`, and in `geo_reference`: `fsa`, `fsa_income_index`, `urban_rural`, `majority_language`, centroids
  - vulnerability: `escalation_reason`, `assignment_reason`, `certified_for_vulnerable_flag`
  - accent/voice: `language_used`, `interpreter_used_flag`, ASR confidence/WER/diarization/code-switch in transcripts, and every acoustic column of `voice_samples`
- **Restricted** (financial hardship; `safeguard_only`, meaning it may only lower pressure): `collections_cases.hardship_*`, card/loan `hardship_program_*`, `contact_history.hardship_mentioned_flag`, `case_assignment_history.hardship_flag_at_assignment`, `deposit_accounts.ei_deposit_flag` and `ei_first_deposit_date`.
- **Quasi-identifiers** default to `decision_allowed: no`, except `province_code` (a contact-rule input). Lineage columns (`batch_id`, `record_hash`, `extract_ts`, ...) are `no`.
- To change a rule, edit the tables at the top of `governance/build_tags.py` and run `make tags`. Never hand-edit the YAML.

**Lookup from code:** `from governance.tags import lookup, is_blocked`. `lookup(table, column)` also resolves silver/gold names, gold contract columns, bare column names (most restrictive wins) and name heuristics (e.g. `customer_is_newcomer` → blocked).

**Roles** (`governance/roles.yaml`): agent (own queue, PII masked), team_lead (own team, masked), supervisor (all rows, masked), analyst / strategy_analyst (aggregates only, k ≥ 10; no PII or quasi-IDs except `province_code`), model_risk (read-only audit; the only role that sees protected attributes and proxies, aggregated, for offline fairness tests), data_steward (identity tables and source customer tables, unmasked; no hardship data). Protected attributes and proxies are dropped for every role except model_risk.

**Secure views** (`governance/views.py`):
- `view_sql(table, source, role, scope=..., cases_source=...)` returns a `CREATE VIEW`.
- `role_connection(role, sources, scope)` returns an in-memory DuckDB (2 GB, 4 threads) with one view per table.
- Masking: phone → `***-***-0142`, email → `r***@example.ca`, names → initials, DOB → `****-**-**`, free text → `[EMAIL]` / `[PHONE]` / `[NUMBER]` redaction.
- Row scope: agents see cases where `assigned_agent_id` matches and the customers on those cases. Customer tables with no scoping column return no rows. Reference tables stay visible.
- DuckDB has no RLS, so in production the Layer 2 validator must allow-list view names and block `read_parquet()`.

**Checks** (`governance/checks.py`): `check_feature_list(features)` (rules F1–F5, §5), `check_contract(contract)` and `check_schema_columns(table, cols)` (Q8).

## 4. Gold C360 data contract (`contracts/c360_customer.yaml`)

- Contract `DC-COLL-360` v1.0.0. It mirrors DC-COLL-001: the same three sections (§1 owner/refresh, §2 quality rules, §3 allowed/not allowed) and the same document metadata (doc_type, version, effective_date, owner, section_ids, confidentiality, related_table).
- Grain: one row per `golden_customer_id` per `as_of_date` (2026-09-28). The file is `data/gold/c360_customer.parquet`.
- Owners: Head of Collections Strategy (business), Collections Data Engineering (technical), Collections Data Steward.
- Refresh: daily by 06:00 ET; intraday every 15 minutes is the production target. Freshness SLA: 24 h.
- Retention: 7 years. Versioning: SemVer with 30 days' notice. Sources: the five systems with their real key columns, plus `identity_crosswalk` and `text_insights`.
- Schema: 65 columns, each with type, sensitivity, `decision_allowed`, `identity_resolution` (derived from identity), real `sources` (`table.column`, validated in CI against the tags), survivorship and definition. Sections:
  - identity: golden id, source_keys, min_match_confidence, match_status
  - contact details (Direct PII)
  - guardrail inputs: consents (most restrictive), permitted hours, contact_restrictions mapped from the real cease/stay/deceased/representative/dispute flags. `national_dncl_flag` is deliberately not mapped.
  - exposure and DPD: the bucket is recomputed from DPD
  - collections state
  - cash flow and bureau: `external.risk_score` 300–900, `bureau_history` 300–850
  - hardship: Restricted, safeguard_only
  - lineage and DQ
- Quality rules: Q1–Q8 from the design, plus Q9 (referential) and Q10 (code lists) in DC-COLL-001's style. Each has its SQL (run by `make contract-check`), threshold and action.
- Allowed and prohibited uses come from the design. Marketing is not allowed, the same as DC-COLL-001.
- **Changes from the design** (listed in the YAML): vulnerability_flag and vulnerability_review_date are removed (organiser rule, PLAN §10). `hardship_review_date` replaces the review date. `hardship_reason` is out because it is a proxy. `postal_code` stays for servicing with `decision_allowed: no`.
- **For whoever builds gold:**
  - Use the contract's column names.
  - `source_keys` is `list<struct<system, source_table, source_key, match_confidence, match_rule, linked_ts>>`.
  - `field_lineage` is `map<field, struct<source_table, source_column, source_key, source_extract_ts>>`.
  - Then run `make contract-check`.
  - The API and app switch from the identity fallback to gold automatically once the file exists.

## 5. Interfaces for Naman (Layer 3: features)

**`features/feature_list.yaml`**: the governance CI test reads it as soon as it exists (until then the test skips):

```yaml
features:
  - feature_name: worst_dpd_trend_3m          # also accepted: name
    entity: case_id                           # golden_customer_id | case_id | agent_id | account_key
    family: delinquency                       # delinquency | payments | promises | cashflow | bureau | contactability | text
    source: [card_accounts.dpd_m01, loan_accounts.dpd_m01]   # release table.column list (or a comma string)
    decision_allowed: yes                     # yes | safeguard_only | no   (bare yes/no are fine)
    owner: naman
  - feature_name: hardship_text_flag
    entity: case_id
    family: text
    source: [agent_notes.note_text, call_transcripts.turn.text]
    decision_allowed: safeguard_only
    owner: naman
```

Rules (a violation fails CI; check locally with `make test-governance`):
- **F1:** a decision feature (`yes` or `safeguard_only`) must not be named like a protected attribute or proxy.
- **F2:** it must not read any Protected or proxy source column. Examples: age, FSA, urban_rural, `fsa_income_index`, child benefit, voice features, `hardship_reason`, `employment_status`, `income_source`, `id_document_type`, `salutation`.
- **F3:** a feature reading hardship data (Restricted / safeguard_only sources) must be `safeguard_only` (or `no`).
- **F4:** a decision feature must not read Direct PII, quasi-identifiers or lineage columns. The exception is `family: text` features over free text (`agent_notes.note_text`, `call_transcripts.turns` / `turn.text`, `contact_history.sms_reply_text`).
- **F5:** `decision_allowed` must be one of yes / safeguard_only / no. Features registered with `no` (e.g. for fairness analysis) are allowed.

Derived sources such as `text_insights.*` or `gold.c360_customer.*` resolve through the contract or by name. Prefer real release columns in `source` so the check is meaningful. Entity key for customer features: `golden_customer_id` from `data/identity/identity_crosswalk.parquet` (`account_crosswalk.parquet` maps account_id → golden id).

## 6. Interfaces for Layer 4 (decisioning)

**Plug point:** create `decisioning/nba.py` with

```python
def recommend(case_id: str, as_of: datetime.date = AS_OF_DATE) -> api.schemas.NBAResponse: ...
```

`api/nba_provider.get_nba()` imports it automatically. `/nba/{case_id}`, the Agent desktop card, the review form and the decision log then use it with no other change. Until then a fixture with `is_placeholder=True` is served.

**`NBAResponse`** (`api/schemas.py`):

| field | type | notes |
|---|---|---|
| `recommendation_id` | str | auto `REC-…` |
| `case_id`, `golden_customer_id` | str | |
| `as_of_date`, `generated_at_utc` | date, datetime | as_of = 2026-09-28 |
| `action` | str | key of `ACTION_CATALOGUE` (proposed; extend freely) |
| `channel` | call / sms / email / push / letter / none | |
| `timing` | `ContactWindow{day, start_local, end_local, time_zone}` | |
| `explanation` | str, required | plain-English reason (organiser rule 1) |
| `reasons` | list[`ReasonCode{code, text, feature, value, contribution}`] | top-3 SHAP as templates |
| `rule_trace` | list[`RuleTraceItem{rule_id, rule_version, description, outcome, columns_read, detail}`] | outcome: pass / blocked / modified / not_applicable |
| `blocked_actions` | list[`BlockedAction{action, rule_id, reason}`] | |
| `alternatives` | list[`AlternativeAction{action, channel, expected_value_cad, why_not}`] | "Why not X?" |
| `hardship` | `HardshipInfo{flag, source, evidence_quote, evidence_ref, safeguard_applied, specialist_routing, eligible_programs, review_date}` | |
| `scores` | dict[str, float] | p_cure, p_roll, p_ptp_kept, p_contact |
| `expected_value_cad`, `confidence_flag` | float, high / low | |
| `requires_approval`, `approval_reason` | none / team_lead / supervisor | |
| `incumbent_action` | str | `collections_cases.nba_recommendation_last` |
| `model_version`, `rule_version`, `feature_snapshot_id`, `latency_ms` | | needed for replay |
| `is_placeholder` | bool | set False in the real one |

`ACTION_CATALOGUE` gives each action a channel, a `pressure` from 0 to 5 and an approval level. The monotone hardship test can assert that pressure never rises when a hardship signal turns on.

**Other plug points** (all optional, picked up automatically by `api/nba_provider.py`):
- `decisioning/plan.py`: `nightly_plan(team_id) -> list[dict]`, used by the Team lead page and `GET /plan/nightly`
- `decisioning/review.py`: `supervisor_queue() -> list[dict]` with `case_id` and `approval_type` (hardship_plan / settlement / legal_referral / stop_contact), used by the Supervisor page and `GET /approvals/supervisor`
- `decisioning/replay.py`: `replay(entry: dict) -> {"nba": ..., "match": bool}`, used by the Audit page and `GET /replay/{decision_id}`

**Decision log**:
- File: `data/decisions/decision_log.jsonl`, append-only.
- Write with `api.decision_log.append(DecisionCreate(...))` or `POST /decisions`.
- Read with `read(case_id=, user_id=, decision=, stage=)` or `GET /decisions`.
- Export with `export_parquet()` → `data/decisions/decision_log.parquet`.
- `DecisionLogEntry` fields: `decision_id`, `logged_at_utc`, `as_of_date`, `stage` (agent / team_lead / supervisor), `role`, `user_id`, `subject_type` (nba / nightly_plan / hardship_plan / settlement / legal_referral / stop_contact), `case_id`, `golden_customer_id`, `recommendation_id`, `plan_id`, `decision` (accept / modify / reject), `reason_code` (`REASON_CODES`), `reason`, `recommended_action`, `recommended_channel`, `final_action`, `final_channel`, `final_timing`, `model_version`, `rule_version`, `feature_snapshot_id`, `nba_snapshot` (full NBAResponse JSON), `is_placeholder_recommendation`, `is_override`, `source`.
- Validation: modify and reject need a reason, and modify needs `final_action`.

**Layer 4 pages (filled; see `docs/handoff/layer4_decisioning.md` §10):**
- the NBA card area of `app/pages/1_Agent_desktop.py` (`app/components.render_nba`): real recommendations with model reasons.
- `app/pages/2_Team_lead.py`: the real nightly plan, with the hold on automated messages until the team lead approves.
- `app/pages/3_Supervisor.py`: the real supervisor queue.
- the Fairness and monitoring tab of `app/pages/6_Audit.py`: kill-switch, model metrics and calibration, fairness (model risk only), backtest, replay check.

The placeholders below still exist as fallbacks when Layer 4 is not installed. Makefile targets: `features`, `train`, `nba`, `backtest`, `fairness`, `decisions`.

## 7. API (`make api`, docs at `/docs`)

Role and identity are passed as query parameters for the demo (`role`, `agent_id`, `team_id`).

| endpoint | what |
|---|---|
| `GET /health` | data availability, Layer 2 / Layer 4 availability |
| `GET /c360/{id}` | golden id, CRM id, source key or case id → `C360View` (gold, else identity fallback); 503 if nothing is built, 404 if outside the role's scope |
| `GET /cases/{case_id}/c360` | C360 of the case's customer |
| `GET /worklist` | open cases through the role's view |
| `POST /ask` | `{question, role, use_llm}` → Layer 2 AnswerCard dict; 503 if `insight` is missing |
| `GET /nba/{case_id}` | NBAResponse from `decisioning.nba.recommend` (placeholder only if Layer 4 is missing) |
| `GET /plan/nightly`, `GET /approvals/supervisor` | Layer 4 nightly plan for a team, supervisor queue |
| `POST /decisions`, `GET /decisions`, `GET /replay/{decision_id}` | decision log and replay |
| `GET /steward/queue`, `POST /steward/decisions` | identity steward queue; labels go to `data/identity/steward_decisions.parquet` (`steward_item_id`, `decision` same_person / different_people / unsure, `reviewer`, `note`, pair ids, probability, reason, `decided_at_utc`) |
| `GET /governance/roles`, `/governance/tags/summary`, `/contract` | governance metadata |

The C360 identity fallback (until gold exists) builds the view from:
- `golden_summary` + `identity_crosswalk`: source keys, confidence, systems
- the primary CRM record in silver `customers`, through the role view: contact details, consents (most restrictive across the person's CRM records), restrictions
- the worst open case in silver `collections_cases`: DPD, recomputed bucket, overdue, hardship

Each field records its lineage.

## 8. App (`make app`)

All pages call `api.services` directly, so they use the same views as the API. The sidebar role selector applies the role's views and row scope, and the agent/team selector supplies the demo sign-in.

| page | roles | contents |
|---|---|---|
| Home | all | headline numbers, pipeline status per layer, who works where |
| Agent desktop | agent, team_lead, supervisor | worklist (select a row) and customer lookup; C360 panel (match confidence, five-system chips, restrictions, hardship, consents, source keys, field lineage, hidden-for-role list); NBA card (placeholder) with accept / modify / reject + reason → decision log |
| Team lead | team_lead, supervisor | nightly plan (placeholder) approval → decision log; agent overrides |
| Supervisor | supervisor | approval queue (placeholder) → decision log |
| Data steward | data_steward | real steward queue (6,103 pairs): filter by reason, side-by-side values, comparison levels, what_differs; same / different / unsure → `steward_decisions.parquet` |
| Analyst | analyst, strategy_analyst, model_risk (+ operational roles) | ask box → AnswerCard: refusal with reason and guard trace, intent chips, answer, table, SQL, sources, freshness, editable intent → `insight.recompile` |
| Audit | model_risk, supervisor | decision log with filters and replay (placeholder), governance counts, protected grounds, role matrix, DQ register; fairness tab (placeholder) |

## 9. Known gaps / next steps

- **Gold `c360_customer` is not built yet** (coordinator). After it lands, run `make contract-check` and fix any column-name drift against the contract.
- The steward labels in `steward_decisions.parquet` are applied by `uv run python -m identity.apply_steward` (or the next `identity.run`); see `docs/handoff/layer1_identity.md` §7.
- Analyst page: "edit intent" is a JSON box over `insight.recompile`; it could become proper chip widgets.
- Fairness (Fairlearn), monitoring and the kill-switch belong to Layer 4 + glue after the models exist.
- The API trusts query-string roles (demo only).
