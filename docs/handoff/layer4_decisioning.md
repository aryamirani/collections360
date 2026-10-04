# Layer 4 handoff: decisioning (guardrail, hardship safeguard, NBA)

Owner: Shardul (part 1 built with an AI assistant). Code: `decisioning/`, `governance/policy_rules/`,
`tests/test_decisioning*.py`. Outputs: no tables yet (the learned-timing cache lives in `data/decisions/`).

## Status (4 Oct): part 1 and part 2 done

| Part | What | Status |
|---|---|---|
| 1 | Versioned contact rules (`contact_rules.yaml`, 24 rules) + deterministic guardrail | **done**, one test per rule |
| 1 | Financial hardship safeguard (`hardship_rules.yaml`, 6 signals, 7 rules) + programme eligibility | **done** |
| 1 | Monotone property test (hardship never raises pressure) | **done**: 2,695 counterfactual pairs, 0 violations |
| 1 | Action space + channel costs (`actions.py`) | **done** |
| 1 | Rule-only baseline `recommend()` with explanation, rule trace, why-not, hardship card | **done**, live in `/nba/{case_id}` and the agent desktop |
| 1 | Learned call timing (RPC rate by true local hour) | **done** |
| 2 | Model-based value scoring, SHAP reasons, nightly plan, review queues, replay, kill-switch, backtest, fairness | **done** (commits c997ba5..ad28919): see `docs/model_card.md`, `docs/backtest_report.md`, `docs/fairness_report.md`; code in `models/` and `decisioning/{scorer,explain,plan,nightly,review,replay,killswitch}.py` |

## 1. How to run

```bash
uv run pytest -q tests/test_decisioning_*.py          # 162 tests; data tests skip when gold is absent
uv run pytest -q                                        # full suite: 542 passed (4 Oct, rebuilt gold)
make api   # then: curl localhost:8000/nba/CS-2026-629664
make app   # Agent desktop: type CS-2026-629664 in the look-up box (or a case id from the worklist)
uv run python -c "from decisioning.nba import recommend; print(recommend('CS-2026-629664').explanation)"
```

The API and the app pick up `decisioning.nba.recommend` automatically (`api/nba_provider.py`). There is no other wiring.
If a case is not in gold, for example because gold is not built, `recommend()` serves glue's clearly marked placeholder
(`is_placeholder=True`). A case that is unknown everywhere gets a safe "no recommendation" card with `confidence_flag=low`.

## 2. Pipeline

```
load_case_context(case_id, as_of)   gold case_360 + c360_customer, silver customers (raw restriction flags),
        |                           contact_events (7-day attempts), primary account, Layer 3 text_insights
        v
guardrail.evaluate(ctx, candidates, now_local)     contact_rules.yaml: block / route / approval / modify / time
        |   -> allowed (action, channel, window), blocked (rule id + version + citation + columns), trace, routes
        v
safeguard.apply(ctx, guardrail, text_insight)      hardship_rules.yaml: only REMOVES actions (monotone)
        |   -> supportive set, eligible programmes, approval, specialist routing, script, levers
        v
nba.decide(ctx)  routes win -> score_actions(ctx, allowed) [heuristic now, model in part 2] -> pick
        |        -> hardship pick capped at the pressure of the same case with every hardship signal off
        v
nba.to_response(decision) -> api.schemas.NBAResponse (explanation, reasons, rule_trace, blocked, alternatives, hardship)
```

- "Now" is the as-of day (2026-09-28) at 09:00 in the **customer's own time zone**. It never comes from the wall clock or from contact timestamps.
- Everything is deterministic. There is no LLM on this path.
- Warm latency on 200 open cases: p50 205 ms, p95 280 ms (target 300 ms). The first call in a process is about 1.3 s, because DuckDB starts cold.

## 3. Contact rules (`governance/policy_rules/contact_rules.yaml`, rule_version 2026.10.3, owner Compliance)

Citations are to current documents only: POL-COLL-001 v3.0, POL-COLL-004 v4.2, POL-COLL-007 v2.0, PRC-COLL-012 v1.4, REG-SUM-001 v2026.1 and the QC annex. A test enforces the versions.

| Rule | Effect | Citation | Reads |
|---|---|---|---|
| GR-STAY-01 | block all collection; route to representative (trustee) | POL-COLL-001 §7.3 | restrictions `insolvency_stay`, `bankruptcy_flag`, `consumer_proposal_flag`, `insolvency_hold_flag`, `case_status` |
| GR-DECEASED-01 | block all collection; route `stop_contact` | DC-COLL-360 Q4 | `deceased`, `deceased_flag`, `deceased_hold_flag` |
| GR-REP-01 | block direct customer contact; route `route_to_representative` | POL-COLL-001 §5.4 | `representative_only`, `credit_counselling_agency_flag`, `legal_representative_flag`, `third_party_rep_flag` |
| GR-CEASE-01 | block call/SMS/email/push (letters continue); route `stop_contact` | POL-COLL-001 §5.4 | `cease`, `cease_communication_flag`, `cease_contact_flag` |
| GR-CEASE-REVIEW-01 | **review flag, not a block**: a Layer 3 text cease request (`cease_requested_text`) sends every recommendation on the case to a supervisor | POL-COLL-001 §5.4 | `contact_restrictions` |
| GR-DISPUTE-01 | block payment requests; route `dispute_investigation` | PRC-COLL-012 §6.1 | `dispute_hold`, `dispute_status='open'` |
| GR-FRAUD-01 | block payment requests; route `dispute_investigation` | PRC-COLL-012 §6.1 | `fraud_review`, `fraud_victim_flag` |
| GR-COMPLAINT-01 | team-lead approval for customer contact | POL-COLL-007 §8.1 | `complaint_flag` |
| GR-DNC-01 | block calls | POL-COLL-001 §5.3 | `internal_do_not_call(_flag)` |
| GR-CONSENT-CALL/SMS/EMAIL/PUSH-01 | block that channel (a missing consent counts as no consent) | POL-COLL-001 §5.3 | `consent_call` (+ `consent_call_mobile` for mobiles), `consent_sms`, `consent_email` + `email_bounce_flag`, `consent_push` |
| GR-AUTODIAL-01 | modify: manual (preview) dialling | POL-COLL-001 §5.3 | `consent_autodialer` |
| GR-REACH-01 | block channels with no contact point on file | DC-COLL-360 Q6 | phone / email presence only (no values) |
| GR-HOURS-01 | window inside `permitted_call_start/end_local` (never wider than 07:00-21:00), customer time zone | POL-COLL-001 §5.1 | permitted hours, `time_zone`, province, `contact_rule_set` |
| GR-SUNDAY-01 | Sunday calls/texts only if `sunday_contact_permitted` and the province allows (none in QC/NL/NS/PE), 13:00-17:00 | POL-COLL-001 §5.1, REG-SUM-001-QC §1 | `sunday_contact_permitted`, province |
| GR-HOLIDAY-01 | no contact on statutory holidays (the calendar is in the YAML; 30 Sep is in it) | POL-COLL-001 §5.1 | `stat_holidays` |
| GR-CAP-01 | max 3 outbound call attempts in a rolling 7 days; payment-asking reminders count; reports when the cap frees | POL-COLL-001 §5.2 | `contact_events` (UTC → customer zone), `contact_cap_7d` |
| GR-VOICEMAIL-01 | modify: no voicemail | POL-COLL-001 §5.4 | `voicemail_permitted` |
| GR-WORK-01 | modify: don't call at work (block if the only number is a work line) | POL-COLL-001 §5.4 | `contact_at_work_permitted`, `primary_phone_type` |
| GR-LANG-01 | modify: serve in French (Montréal, RR-FR-01); QC defaults to French | POL-COLL-001 §5.5, REG-SUM-001-QC §1 | `preferred_language`, `language_of_service`, province |
| NB-DNCL-01 | **not a blocker**: traced as pass | POL-COLL-001 §5.3 | `national_dncl_flag` |
| NB-CASL-01 | **not a blocker**: traced as pass | POL-COLL-001 §5.3 | `casl_express_consent_email` |

Route priority follows YAML order: stay > deceased > representative > cease > dispute > fraud. A represented customer
with a cease request is therefore routed to the representative.

## 4. Hardship safeguard (`governance/policy_rules/hardship_rules.yaml`, rule_version 2026.10.3)

**Signals (FINANCIAL only):**

| Signal | Source |
|---|---|
| HS-SIG-CASE | `case_360.hardship_flag` with its source |
| HS-SIG-CUSTOMER | `c360_customer.hardship_flag`; gold `hardship_source` may be `text_note` / `text_call` (Layer 3 joined into gold), read as clear and shown as `llm_flag`; gold `hardship_evidence_quote` is the card's evidence when no `text_insights` row is loaded |
| HS-SIG-PLAN | `hardship_program_active` |
| HS-SIG-PAYROLL | `payroll_delay_days >= 10` |
| HS-SIG-NSF | `nsf_count_mtd >= 2` |
| HS-SIG-TEXT | Layer 3 `text_insights` in the last 90 days: `hardship_flag` / `hardship_level` in possible or clear, plus `hardship_evidence_quote` and `source_id` |

**Level:**
- `clear`: agent-coded, customer form, active plan, or text level `clear`
- `possible`: model, cash flow, or text level `possible`

**Never read:** vulnerability, accessibility, `text_insights.hardship_reason` (gold drops it, because it can encode protected grounds), and any column that `governance/column_tags.yaml` tags as protected or proxy. A test checks this.

**Rules** (all cite POL-COLL-004 v4.2):

| Rule | Effect |
|---|---|
| HS-RESTRICT-01 §4.2 | supportive actions only, with pressure <= 2: wait, hardship-skilled call, hardship review, payment plan, the routing actions |
| HS-OFFER-FIRST-01 §4.2, QA item 7 | no payment-asking action (for example `offer_payment_plan`) until `hardship_program_offered`; adds an agent script |
| HS-ELIG-01 §4.2 | `hardship_programs` (current version at as-of) checked by rules: product, max DPD, months on book, uses in 12 months, insolvency, broken plan in 90 days, hardship level; HP-DMP needs a credit counsellor; HP-SETTLE is not a hardship option |
| HS-EVIDENCE-01 §4.3 | flags programmes that need income evidence |
| HS-INSURANCE-01 §4.2 | card `balance_protection_insurance_flag` / loan `creditor_insurance_flag`: "check whether a claim can cover the payments". An option only, applied only under hardship |
| HS-ROUTE-01 §4.4 | hardship_specialist queue (RR-HARD-01) |
| HS-APPROVAL-01 §4.4 | a person confirms: at least team lead; `approver_level` maps agent → none, team_lead → team_lead, hardship_specialist → supervisor |

**Monotone by construction:**
- The safeguard only removes actions.
- `nba.decide` caps the hardship pick at the pressure the same case would get with every hardship signal off. This holds whatever the scorer does; it is tested with an adversarial "most pressure" scorer.
- `tests/test_decisioning_monotone.py` runs 300 random cases × 6 signals, plus OFF-direction checks: 2,695 pairs and 0 violations. Hardship lowered the max allowed pressure in 1,320 pairs and the recommended pressure in 750.

**Prevalence:** in the data, 36% of open cases carry a case-level hardship flag (99% of the hardship_specialist queue, 52% of late stage). On a 200-case sample, the safeguard applies to 55% of open cases. Cash-flow-only triggers are about 6%.

## 5. Action space (`decisioning/actions.py`)

Every action maps to a key of `api.schemas.ACTION_CATALOGUE`, on its 0–5 pressure scale. Three internal actions are added at import time, and existing entries are never changed: `route_to_representative`, `dispute_investigation` and `complaint_escalation`, all at pressure 0.

| Design action | Key | Pressure |
|---|---|---|
| wait | `no_contact_wait` | 0 |
| stop contact / route to the representative | `stop_contact` (supervisor) / `route_to_representative` | 0 |
| dispute investigation; escalation (complaint) | `dispute_investigation`; `complaint_escalation` (team lead) | 0 |
| call by a hardship-skilled agent; hardship review | `refer_hardship_specialist`; `offer_hardship_plan` | 1 |
| push / email with a payment link; SMS reminder | `push_reminder`, `email_payment_link`, `sms_reminder` | 1 |
| SMS with a payment link; letter; payment plan | `sms_payment_link`, `send_letter`, `offer_payment_plan` | 2 |
| call by a standard agent; settlement | `call_daytime`, `call_evening`; `offer_settlement` (supervisor) | 3 |
| call by a senior agent | `escalate_senior_agent` | 4 |
| escalation (legal); final demand | `legal_referral` (supervisor), `final_demand_letter` | 5 |

Attributes the rules use: `asks_payment`, `customer_contact`, `counts_toward_cap`, `time_band`, `agent_skill`.

`channel_costs()` reads `channel_capacity.unit_cost_cad` at the latest date on or before the as-of date: call 2.40, letter 1.10, SMS 0.01, email 0.001, push 0.001.

## 6. Rule-only baseline (`decisioning/nba.py`, `model_version=None`)

1. **Routing wins** (stay, representative, cease, dispute or fraud, deceased).
2. **Target pressure** from `stage_target`:
   - an open promise not yet due → 0 (wait)
   - an open promise due within 2 days → 1 (reminder, PRC-COLL-010 §3.2)
   - DPD ≤ 30 → 1 (digital), or 2 after two or more ignored nudges in 14 days
   - DPD 31–90 → 3 (agent call)
   - DPD > 90 → 4 (senior agent)
3. **`heuristic_scores`** ranks the allowed actions by:
   - least pressure in [target, target+1]; when nothing in that range is allowed, the closest action below it (never a jump to a final demand)
   - then the customer's stated channel or window
   - then the learned slot
   - then cost
4. **Never auto-picked:** settlement, legal referral and final demand. They appear as alternatives.
5. **Under hardship:**
   - target 1 (offer an eligible programme, or a hardship-skilled call)
   - wait if a live promise exists
   - capped by the counterfactual
6. **Learned call timing** (`decisioning/timing.py`):
   - RPC rate of outbound calls by the true local hour (`contact_ts_utc` in `customer_time_zone`), weekday or weekend, over the last 180 days. Cached in `data/decisions/rpc_by_hour_<as_of>.parquet`.
   - The call window is narrowed to the best 2-hour slot inside the permitted window. Weekdays: 17:00-19:00 at 63%, against 28% at 09:00-11:00.
7. **Approval** = max of:
   - the action's catalogue approval (hardship review uses the programme's `approver_level` instead)
   - guardrail approvals (complaint)
   - the safeguard (at least team lead)

**Sample recommendations** (as of 2026-09-28):

| Case | Recommendation |
|---|---|
| `CS-2026-629664` (demo, GC-00002938E115) | **Wait**: $235 promise due 14 Oct. Hardship from the model flag, plus a Layer 3 note "evacuated due to wildfire in Sep" (N-2038305). Eligible: HP-LOAN-SKIP, HP-LOAN-RED3, HP-LOAN-EXT. Specialist routing, team-lead approval. All 24 rules and the 7 HS rules are traced; 12 actions are blocked with citations. |
| `CS-2026-385188` (hardship, FR) | **Hardship-skilled call** Mon 17:00-19:00, offering HP-LOAN-RED3, in French |
| `CS-2026-153817` (cease) | **Stop contact** (GR-CEASE-01), supervisor approval |
| `CS-2026-264179` | **Route to representative** (GR-REP-01) |
| `CS-2026-688799` | **Dispute investigation** (GR-DISPUTE-01) |
| `CS-2026-140180` | **Route to representative** (GR-STAY-01, insolvency) |

**200 open cases:**
- 43 routed; the safeguard applied on 111
- most common actions: wait 50, hardship-skilled call 34, route to representative 24, hardship review 18, dispute investigation 15, standard call 17, digital 30
- the action exactly matches the incumbent `nba_recommendation_last` (fallback `current_treatment`) on 9

## 7. Interfaces

```python
from decisioning.context import load_case_context, make_context   # real / synthetic case context (flat dict)
from decisioning.guardrail import evaluate, load_rules              # GuardrailResult: allowed, blocked, trace, routes
from decisioning.safeguard import apply, check_programs, load_programs  # SafeguardResult: allowed, programs, approval
from decisioning.nba import recommend, decide, to_response, score_actions, register_scorer, ScoredAction
from decisioning.actions import ACTIONS, pressure, channel_costs, action_cost
from decisioning.timing import rpc_by_hour, best_slot
```

- **`ScoredAction`**: `action, channel, window, pressure, score` (higher is better), `cost_cad, expected_value_cad, p_success, method, rationale, reasons`.
- **`decide`** sorts by score itself, so a scorer may return its list in any order.
- **Context keys** are listed with their defaults in `make_context()`. Layer 3's `text_insight` dict is optional (`apply(..., text_insight=...)`).
- **Point in time:** contexts use the gold snapshot as of 2026-09-28. Everything history-based (attempts, RPC table, text) is filtered to before the decision time.

## 8. Data gotchas found while building

- **Province codes:** gold `c360_customer.province_code` is not standardised ('Ont.', 'PQ', 'Quebec', 'B.C.', 'Alta.', ...). The guardrail normalises them (`province_aliases` in the YAML), and falls back to the case's `contact_rule_set` prefix. `case_360.province_code` is clean.
- **Time zones:**
  - `time_zone` is null for about 22.6k customers. The fallback goes by province, then to America/Toronto.
  - An invalid zone string also falls back.
  - St John's (:30 offset) and Regina (no DST) are handled by working in naive customer-local time.
- **Local timestamps:** `contact_ts_local` is in the bank-HQ zone for about 0.8% of rows (19,898 of 2.5M). The cap and the timing table use `contact_ts_utc` converted to the customer's zone.
- **Layer 3 `text_insights` columns:** `hardship_evidence_quote`, `source_id`, `ts`, `hardship_level`. The loader maps them and ignores `hardship_reason`. Evidence quotes are display-only and can mention family events (for example a separation, which POL-COLL-004 §4.2 lists as a hardship cause). They never enter scoring.
- **Gold rebuild (c1fb5fc):** Layer 3 text joined into gold: `hardship_source` text_note/text_call,
  `hardship_evidence_quote`, restriction `cease_requested_text` (32 customers; a review flag only, see GR-CEASE-REVIEW-01).
- **API test:** `tests/test_api.py::test_nba_falls_back_to_placeholder_when_case_not_in_gold` (was `test_nba_placeholder`)
  sets `C360_DATA_DIR` to its fixture; with no gold row the glue placeholder is served by design.
- **Approximations:**
  - "broken plan in 90 days" = a plan on the primary account ended in the last 90 days while it is still delinquent.
  - Months on book: card `months_on_book`, loan `origination_date`, overdraft `open_date`.

## 9. Part 2 plan (as written before part 2; now built, see the status table and the three reports)

1. **Model scorer** via `register_scorer(fn)`:
   - Calibrated LightGBM P(cure 30d) (and P(PTP kept), P(contact)) on Layer 3's training set (`data/features/offline/`; see `docs/handoff/layer3_features.md`).
   - Value = p_cure × overdue − `action_cost` − friction. Fill `ScoredAction.expected_value_cad` / `p_success`, set `model_version` in `to_response`, and fill `scores`.
   - Keep the routing, safeguard and monotone cap as they are; they sit outside the scorer.
2. **Reasons:** top-3 SHAP → plain-English `ReasonCode`s, alongside the rule reasons.
3. **Nightly plan** (`decisioning/plan.py: nightly_plan(team_id)`, `decisioning/nightly.py` for `make nba`):
   - Needs a **vectorised context loader**. The per-case loader takes ~150 ms, so 96k open cases would take hours.
   - Respect `channel_capacity` and `agent_shifts`.
   - When the cap blocks today, schedule from the free date that GR-CAP-01 reports.
4. **Review:** `decisioning/review.py: supervisor_queue()` for hardship plans (HS-APPROVAL-01 supervisor), settlements, legal referrals and stop contact; `decisioning/replay.py: replay(entry)`. Use `feature_snapshot_id` and `rule_version` from the response.
5. **Backtest** against the incumbent on randomly assigned cases (`assignment_method='random'`, `test_cell`):
   - Incumbent treatment by bucket (organiser generator notes):
     - B1 sms/email reminder
     - B2 outbound call
     - B3 agent call + legal notice
     - B4 senior agent escalation
     - B5 legal handoff
     - B6 final demand letter
     - WO debt sale / legal recovery
   - Queues: early = B1, mid = B2–B3, late = B4–B6, recoveries = WO.
   - Report cure-rate lift, with guardrail metrics alongside it.
6. **Fairness** offline only (model_risk role). Write the numbers into this doc.
