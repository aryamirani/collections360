# Layer 4 handoff: decisioning (guardrail, hardship safeguard, models, NBA, plan, review, replay, backtest)

Owner: Naman (originally Shardul, who left the team on 4 Oct). Part 1 was built with an AI assistant in Arya's session; part 2 with an AI assistant in Naman's
session. Code: `decisioning/`, `models/`, `governance/policy_rules/`, `tests/test_decisioning*.py`,
`tests/test_models.py`. Outputs (gitignored): `data/models/` (models, backtest and fairness JSON) and
`data/decisions/` (nightly plan, decision log, kill-switch, learned-timing cache). Reports (committed):
`docs/model_card.md`, `docs/backtest_report.md`, `docs/fairness_report.md`.

## Status (4 Oct, ~05:00 IST): parts 1 and 2 done, on the full data

| Part | What | Status |
|---|---|---|
| 1 | Versioned contact rules (`contact_rules.yaml`, 24 rules) + deterministic guardrail | **done**, one test per rule |
| 1 | Financial hardship safeguard (`hardship_rules.yaml`, 6 signals, 7 rules) + programme eligibility | **done** |
| 1 | Monotone property test (hardship never raises pressure) | **done**: 2,695 counterfactual pairs, 0 violations |
| 1 | Action space + channel costs (`actions.py`) | **done** |
| 1 | Rule-only baseline `recommend()` with explanation, rule trace, why-not, hardship card | **done**, live in `/nba/{case_id}` and the agent desktop |
| 1 | Learned call timing (RPC rate by true local hour) | **done** |
| 2 | Models: calibrated LightGBM P(cure in 30 days) + action-response S-learner (`make train`) | **done**, `docs/model_card.md` |
| 2 | Model value scorer (expected recovery - cost - pressure friction) + TreeSHAP reasons on the card | **done**, p95 189 ms |
| 2 | Set-based context loader shared by the card and the batch | **done**, 0 mismatches on 703 cases |
| 2 | Nightly plan for all 96,000 open cases + greedy allocation under capacity (`make nba`) | **done**, ~5 min |
| 2 | Team-lead approval gate, supervisor queue, replay, kill-switch; Team lead / Supervisor / Audit pages | **done**, §10 |
| 2 | Backtest vs the incumbent (`make backtest`), offline fairness (`make fairness`) | **done**, §11 |

## 1. How to run

```bash
make features     # Layer 3 feature store (the models and the online store need it)
make decisions    # = make train nba backtest fairness  (~2 + 5 + 1 + 1 min on a 15 GB / 18-core machine)
uv run pytest -q tests/test_decisioning_*.py tests/test_models.py   # data tests skip when gold is absent
make api   # then: curl localhost:8000/nba/CS-2026-629664 ; /plan/nightly?team_id=CGY-EARLY-3 ; /approvals/supervisor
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
nba.decide(ctx)  routes win -> score_actions(ctx, allowed) [model value with Layer 3 features, else heuristic] -> pick
        |        -> hardship pick capped at the pressure of the same case with every hardship signal off
        v
nba.to_response(decision) -> api.schemas.NBAResponse (explanation, reasons, rule_trace, blocked, alternatives, hardship)
```

- "Now" is the as-of day (2026-09-28) at 09:00 in the **customer's own time zone**. It never comes from the wall clock or from contact timestamps.
- Everything is deterministic. There is no LLM on this path.
- `recommend()` adds the case's Layer 3 online-store row as `ctx["_features"]`. With it and the trained models, the
  model scorer ranks the actions; without it (CI, a fresh clone, a closed case) the rule baseline does.
- Warm latency on 200 open cases with the models: p50 171 ms, p95 189 ms (target 300 ms). The first call in a
  process is about 1.2 s, because DuckDB and LightGBM start cold.

## 3. Contact rules (`governance/policy_rules/contact_rules.yaml`, rule_version 2026.10.4, owner Compliance)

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
| GR-DATA-EMAIL-01 | block the email channel when the email failed validation (data-validity rule) | DC-COLL-360 Q12 | `email_invalid_flag` |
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

## 6. Rule-only baseline (`decisioning/nba.py`, `model_version=None`; its stage target is reused by the model scorer)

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
# part 2
from decisioning.context import load_case_contexts                # set-based {case_id: ctx}; same definition as the card
from decisioning.scorer import model_scores, model_version, models_available, pin_versions
from decisioning.nightly import build, allocate, capacity          # make nba
from decisioning.plan import nightly_plan, team_plan, summary, approval_state   # Team lead page, GET /plan/nightly
from decisioning.review import supervisor_queue                   # Supervisor page, GET /approvals/supervisor
from decisioning.replay import replay, replay_nba, replay_sample  # Audit page, GET /replay/{decision_id}
from decisioning.killswitch import state, set_state, history      # Audit page
from models.registry import load_model                            # Model.predict / Model.contributions (TreeSHAP)
```

- **`ScoredAction`**: `action, channel, window, pressure, score` (higher is better), `cost_cad, expected_value_cad, p_success, method, rationale, reasons`.
- **`decide`** sorts by score itself, so a scorer may return its list in any order.
- **Context keys** are listed with their defaults in `make_context()`. Layer 3's `text_insight` dict is optional (`apply(..., text_insight=...)`).
- **Point in time:** contexts use the gold snapshot as of 2026-09-28. Everything history-based (attempts, RPC table, text) is filtered to before the decision time.

## 8. Data gotchas found while building

- **Province codes:** since 4 Oct gold `c360_customer.province_code` is ISO (legacy 'Ont.', 'PQ', 'Quebec', 'B.C.', 'Alta.' ... mapped in gold, contract Q11). The guardrail's normaliser (`province_aliases` in the YAML, then the case's `contact_rule_set` prefix) stays as a defensive fallback. `case_360.province_code` is clean.
- **Invalid email (4 Oct):** gold nulls an email that fails validation and sets `email_invalid_flag` (4,554 customers, contract Q12). The context reads the flag and GR-DATA-EMAIL-01 (kind `data_validity`, citation DC-COLL-360 Q12) blocks the email channel; `has_email` is false too (GR-REACH-01). Test: `tests/test_decisioning_guardrail.py`.
- **Corrected contact data (4 Oct):** the timing table (`decisioning/timing.py`) and the response model (`models/response.py`) read gold `contact_events.contact_ts_local_corrected` / `contact_hour_local_corrected` (one definition with Layer 3); timing leaves ambiguous LM-on-answered calls out of the RPC rates. Charge-off dates are not used by any Layer 4 label or backtest (`prior_chargeoffs` uses the case `outcome_date`, which is present for every charged-off case), so `case_360.chargeoff_date_imputed` changes nothing here.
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

## 9. Part 2: models and value scoring

**Why two models.** The randomised strategy cells (`test_cell` with `assignment_method='random'`) cure at the same
rate (cure within 30 days 0.519-0.530 in every cell, the no-contact hold-out included), and `strategy_code` is fixed
by the case's final stage (EARLY-* cure 100%, LATE-* 0%), so it leaks the outcome. Case-level outcomes therefore
cannot rank actions. Contacts can: every outbound contact records what was tried and whether the customer responded.

| model | file | label | rows | test result |
|---|---|---|---|---|
| `cure_30d` **v2 (production)** | `models/train_v2.py` | cured within 30 days of the decision date (case open + every ~30 days while open) | 290k train / 65k valid decision points (split on as_of: train to 2026-06-28, valid 06-29..07-28) | **snapshot-style hold-out 2026-08-28** (67,664 open cases): AUC 0.9531, Brier 0.0557, ECE 0.037 vs v1 0.9186 / 0.0720 / 0.045 |
| `cure_30d` v1 (kept on disk) | `models/train.py` | cured within 30 days of case open | 103k train / 38k valid / 59k test cases (Layer 3 time split) | AUC 0.889, Brier 0.120 (base 0.189), ECE 0.044; **closed-by-28-Sep subset AUC 0.53** (the open book drives the headline) |
| `contact_response` | `models/response.py` | promise or payment on the contact (or via its link / the app) | 422k outbound contacts 2025-01..2026-09-20, features at each contact date | AUC 0.705, Brier 0.093 (base 0.106), ECE 0.009; evening calls AUC 0.80, digital ~0.5 |

- Both are LightGBM + isotonic calibration on the valid split, on the 101 `decision_allowed: yes` Layer 3 features
  (never the 6 safeguard-only ones; `models.train.check_governance` reruns the governance feature checks).
  The response model adds `action` and `weekend` (S-learner).
- Same test cases under every action: evening call 13.3%, daytime call 11.6%, SMS link 10.6%, email 9.6%,
  push 7.5% (letters record no response and are not modelled).
- Saved as LightGBM text + JSON calibration under `data/models/<name>/<version>/`, version = content hash;
  `current.json` points at the served one. `docs/model_card.md` is generated from the saved metrics.
- **Cure model v2 (4 Oct, branch `l4-model-v2`).** v1 was trained only at case open but production scores open cases
  mid-life. v2 adds decision points while the case is open (case open, then open + h + 30k days, k = 0..5, h = 1..30
  from a hash of case_id), labels each "cured within 30 days of that as_of", computes features with the same
  registry over that multi-date spine (`features.definitions.compute_features`, the code behind `compute_for`) and
  adds `days_since_open` (`models.registry.DERIVED`: as_of - case_open_date; the scorer passes the case's open date
  with the online-store row, so serving stays point-in-time). 5 LightGBM configs, chosen by valid AUC, isotonic on
  valid. **Fair evaluation** = every case open on an earlier date, label = cured within 30 days of it: v2 beats v1 on
  2026-08-28 (AUC 0.9531 vs 0.9186), 2026-08-16 (0.9538 vs 0.9222) and 2026-07-29 (0.9357 vs 0.9075), with lower
  Brier and ECE, and in every case-age band. Cure dates stop at 2026-09-15, so the 08-28 window is 18 observed days.
  `make train` runs `models.train_v2 --make-current` after v1 and the response model; it switches `current.json` only
  if v2 passes the gate (AUC +0.01, calibration not worse). **Revert:** write
  `{"version": "cure_30d-lgbm-c7a8f5c1d8"}` to `data/models/cure_30d/current.json`.

**Scorer** (`decisioning/scorer.py`, behind `nba.score_actions`):

    value(a) = P(response | a, features) x overdue x P(promise kept)     (customer's kept ratio, else 0.6)
    net(a)   = value(a) - unit cost(a) - 0.05 x overdue x max(0, pressure(a) - stage target)

- The friction makes a stronger action earn its extra pressure. The stage target is the rule baseline's
  (`nba.stage_target`).
- Policy-led cases keep the heuristic order, with the model values reported. These are hardship cases and cases
  with a live promise (target 0 = wait).
- Hardship-skilled calls, payment plans, senior calls and settlements are valued as a call in their time band.
- Actions with no response history (letters) rank below every modelled action.
- Routing, the safeguard and the monotone cap are unchanged. `tests/test_decisioning_data.py` re-checks
  monotonicity on 80 real cases with the models ranking.

**Card:** up to 5 reasons. The first is the policy reason (route, hardship or promise). Then `R_MODEL_VALUE` (e.g.
"SMS payment reminder: 11% chance of a promise or payment (~$5 expected) at $0.01, against offer a payment plan: 18%
at $2.40"). Then the top-3 TreeSHAP drivers of the response model for the chosen action, in plain English
(`decisioning/explain.py`: one template per feature; data-freshness features are never shown). `scores`:
`p_response`, `p_response_best_call`, `p_response_best_digital`, and `p_cure_30d` (on every open case with v2; v1
only in a case's first 30 days).
`model_version` = `<cure>+<response>`. `feature_snapshot_id` = Layer 3 `fs-1.0.0:<registry hash>:<as_of>|ctx-<hash>`.
Alternatives carry their own model value.

**200 open cases with the models:** wait 76, hardship-skilled call 51, route to representative 36, payment-plan
call 31, hardship review 29, dispute 23, SMS reminder 20, email link 20, stop contact 6, SMS link 5, push 2,
daytime call 1.

## 10. Part 2: nightly plan, human review, replay, kill-switch

**Nightly plan** (`make nba`, `decisioning/nightly.py`):
- Every one of the 96,000 open cases goes through `decide()` with the set-based loader (`load_case_contexts`) and
  the Layer 3 serving snapshot. It runs in 4 processes in ~5 min.
- Allocation is greedy by expected value under `channel_capacity` for 28 Sep (calls per band 08-12 / 12-17 / 17-21,
  plus SMS / email / push / letter) and `agent_shifts` (each team's call and evening-slot capacity).
- When a case's slot is full, the allocator tries another call band inside the customer's permitted window, then
  the case's next allowed action, then defers it.
- Result: planned 30,849, other slot 21,076, fallback 25, deferred 667 (status `deferred`, never released), routed
  19,350, no contact (wait) 24,033.
- Each row also records whether the incumbent's recommendation is allowed today (used by the backtest).

**Human review:**
- **Team lead** (`decisioning/plan.py`): SMS / email / push / letters, and anything needing team-lead
  confirmation, stay `held_until_team_lead` until the team lead accepts `PLAN-<team>-20260928` in the decision log.
  Sending the plan back keeps them held. Calls are `ready_for_agent`, and the agent accepts, modifies or rejects
  each one on the card.
- **Supervisor** (`decisioning/review.py`): plan items with `requires_approval='supervisor'` (5,502 today, mostly
  hardship plans and stop contacts) plus agent changes into settlement / legal / stop contact. Items already
  decided are removed. `approval_type` is always a valid decision-log `subject_type`.

**Replay** (`decisioning/replay.py`):
- Pins the logged model versions (or runs the rule path for `model_version=None`, or the kill-switch for
  `killswitch:incumbent`), re-runs `recommend()` and compares 17 decision fields.
- 40/40 fresh recommendations matched. The Audit page has a "Replay 10 open cases" check.

**Kill-switch** (`decisioning/killswitch.py`):
- `data/decisions/killswitch.json` plus an audit log (who, when, reason required), or `C360_KILLSWITCH=1`.
- When on, the incumbent's action ranks first if policy still allows it. The guardrail, safeguard and monotone cap
  still apply. The card says `model_version='killswitch:incumbent'` and `confidence_flag='low'`.

## 11. Part 2: evaluation (numbers for the deck)

Full reports: `docs/backtest_report.md`, `docs/fairness_report.md`, `docs/model_card.md`. `recommend()` is never run
on historical cases, because the gold snapshot would leak the future.

Re-run 4 Oct afternoon after the DQ fixes reached the features and models (corrected contact hours and outcome codes,
repaired note text, payroll features, invalid-email rule). Previous values in brackets.

**A. Today's book (96,000 open cases):**
- **67,179 (70.0%)** [67,177] of the incumbent's current recommendations break a contact rule or the hardship
  safeguard today. The top rules: HS-RESTRICT-01 25,205; SMS consent 11,839; call consent 6,927; stay 6,585;
  representative 4,780.
- Mean pressure: incumbent 2.35, ours 0.70. On the 49,255 [49,248] hardship cases: incumbent 2.44, ours 0.45.
  27,018 [27,014] hardship cases get more than supportive pressure from the incumbent; 0 from us.
- Contact cost today: $136k (incumbent) against $78k (ours).

**B. Off-policy, historical contacts:**
- 128,757 outbound contacts, 1 Jul to 20 Sep 2026, on randomly assigned cases, after the training window.
- Doubly robust estimate, using the response model plus a cross-fitted propensity of the incumbent's channel,
  clipped at 0.05.
- Response rate: 11.9% → 13.0% (**+1.1 pts**) [13.1%, +1.2].
- Cost per contact: $1.48 → $0.56 [$0.55].
- Expected recovery per contact: $33.8 → $42.7 [$43.3].
- **Net: +$9.79 per contact** [+$10.40].
- The policy mix shifts toward digital: email 43%, SMS 34%, calls 23% (incumbent: calls 61%).

**C. Strategy cells:** no cure-rate difference between cells, so we claim no cure lift; see section 9.

**Incumbent's own log:**
- 997 calls outside permitted hours.
- 52,692 calls with 3+ contacts in the prior 7 days.
- 17,959 contacts with consent not recorded as granted.
- 9,306 contacts after a cease request.

**Fairness:**
- The check runs offline, through the model_risk secure view, with groups under 10 suppressed and ratios computed
  over groups of 100+.
- Mean-pressure gaps are at most 0.1 on the 0-5 scale for every attribute.
- Three flags for review [two before the re-run]:
  - Vulnerability: the vulnerable group gets less high pressure, 1.12% against 1.49%, because it carries more
    financial hardship (71% vs 48% safeguard). Our pressure gap is 0.098, against 0.12 for the incumbent.
  - Marital status: 'undisclosed' gets 1.09% high pressure, against 1.87% for 'widowed', with similar hardship
    shares. This is a small-count difference (p = 0.007) for model risk to review.
  - Age band (proxy, new flag): 55-64 gets 1.30% high pressure against 1.91% for 65+ (DI 0.681, p = 0.0097; it was
    0.676 with p = 0.022, just outside the flag). Similar hardship shares (52% vs 48%); small counts.
- Models after the re-run (model card): cure_30d valid AUC 0.7967 / Brier 0.1666 [0.7952 / 0.1670], test 0.8961 /
  0.1172 [0.8888 / 0.1199], test closed by 28 Sep 0.5317 / 0.2335 [0.527 / 0.2349]; response model valid 0.6735 /
  0.0951 [0.6722 / 0.0954], test 0.7048 / 0.0927 [0.7051 / 0.0928].

**Code review (multi-agent, verified):** 8 defects found and fixed with regression tests. Replay honours its
kill-switch mode; a supervisor decision releases only its own item; fairness results are shown to model risk only.
The kill-switch never adds a hardship plan without hardship. Incumbent keys map by identity: 7,248
`offer_hardship_plan` incumbents had been dropped from the backtest. Deferred items are never released. Fallback
rows carry the new action's label, cost and value.

## 12. Gaps / next steps

- Response labels are immediate (on the contact or via its link). A payment-within-7-days label would value calls
  better.
- The off-policy backtest estimate moves between identical runs (+$9.55 to +$9.79 net per contact over four runs
  on 4 Oct; the cure model does not enter it). The committed report keeps the +$9.79 run, which a standalone
  `off_policy()` call reproduced exactly. Pinning DuckDB to one thread in `models/backtest.py` would make it exact.
- Done in v2: the cure model now trains on mid-case decision points. Decision points older than ~120 days are rare
  in the training window, while 10,000 of today's open cases are 121-365 days old.
- The S-learner is observational: there is no randomised channel test in the data. A real deployment should run
  one (the `no_contact_holdout` cell shows the bank can).
- The allocation is greedy, and CP-SAT was cut. Approval states live in the decision log, and nothing is actually
  sent.
- The gold data release (`make data-push`) still predates the Layer 3 text join. A fresh clone must run
  `make features` and then `uv run dbt build --project-dir dbt --profiles-dir dbt --select gold`.
