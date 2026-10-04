"""NL -> SQL for metric / analytic questions.

Flow: LLM planner (structured output: intent chips + DuckDB SQL) -> sqlglot validation ->
execute on the analytics views -> on error, retry with the error message (max 2) ->
if the plan names a certified metric and every chip resolves, also compile the certified
template; the template result is preferred when it runs (INSIGHT_PREFER_TEMPLATE=1).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from insight import config, roles
from insight.catalog import get_catalog, identity_tables, table_names
from insight.formatting import COUNT_COL
from insight.metrics import SPECS, CompileError, compile_intent, metric_catalog_text
from insight.models import Filter, Intent, TimeWindow
from insight.schema_context import full_schema_text
from insight.validator import validate_sql

PREFER_TEMPLATE = os.environ.get("INSIGHT_PREFER_TEMPLATE", "1") not in ("0", "false", "no")
MAX_RETRIES = 2


class PlanFilter(BaseModel):
    column: str = Field(description="column, qualified with the template alias when it is on a joined table (c.queue)")
    op: str = Field(description="=, !=, in, not in, >, >=, <, <=, between, is null, is not null")
    values: list[str] = Field(description="literal value(s) as strings; [] for is null")


class PlanTime(BaseModel):
    column: str | None = Field(description="date/timestamp column the period applies to, null = metric default")
    start: str | None = Field(description="inclusive start date yyyy-mm-dd")
    end: str | None = Field(description="inclusive end date yyyy-mm-dd (capped at 2026-09-28)")
    label: str | None = Field(description="human label, e.g. 'September 2026'")


class PlanParam(BaseModel):
    name: str
    value: str


class SqlPlan(BaseModel):
    metric_id: str | None = Field(description="certified metric_id used, or null")
    dimensions: list[str] = Field(description="group-by keys, e.g. ['queue'] or ['least(prior_broken_ptp_count, 3) AS prior_broken']")
    filters: list[PlanFilter] = Field(description="population filters beyond the metric's default filters")
    time: PlanTime | None
    params: list[PlanParam] = Field(description="metric params, e.g. cure_within_days=30; roll_rate: from_month_end, to_month_end, from_dpd_min, from_dpd_max")
    sql: str = Field(description="one DuckDB SELECT answering the question")
    assumptions: list[str] = Field(description="interpretation choices worth showing the user (short)")
    followups: list[str] = Field(description="2-3 short follow-up questions")


RULES = f"""Business rules and data conventions (apply them; they encode known data traps):
1. Today is the snapshot date {config.SNAPSHOT_ISO}. Never use current_date/now(). "Today"/"current"/"open now" =
   state at the snapshot. A named calendar month means the whole month, capped at the snapshot: September 2026 =
   2026-09-01..2026-09-28. "Last month" = August 2026. "In 2026" / "this year" = 2026-01-01..2026-09-28.
   "The 12 months to 28 September 2026" = 2025-09-29..2026-09-28. "Last 90 days" = 2026-07-01..2026-09-28.
   "Between 15 and 22 September" includes both days. "The N days before" a range = the N days immediately before it.
   If the question states no period at all, apply NO date filter (all history up to the snapshot); never invent one.
2. Timestamp columns (contact_ts_local, ptp_created_ts, ...): filter with ts >= TIMESTAMP 'start' AND
   ts < TIMESTAMP 'end + 1 day' (write the day after the end out as a literal; DuckDB cannot add an integer to a DATE
   or TIMESTAMP, use INTERVAL 1 DAY if you must compute). Date columns: BETWEEN DATE 'start' AND DATE 'end'. Use local time columns
   (contact_ts_local, contact_hour_local) for customer-time questions.
3. contact_history: `channel` (and channel_v2) are already unified = coalesce(channel_v2, channel) because the upstream
   column was renamed on 26-Sep-2026; write coalesce(channel_v2, channel) or channel. Outbound calls =
   channel = 'call' AND direction = 'outbound'. System events have channel 'system' / direction 'internal';
   "contacts"/"attempts" never include system events. Count EVENTS in a period from contact_history flags
   (dispute_raised_flag, complaint_raised_flag, ptp_made_flag, cease_request_flag, hardship_mentioned_flag,
   payment_taken_flag) by contact_ts_local -- not from case-level current-state columns (collections_cases.dispute_type
   etc. only describe each case's latest state). within_permitted_hours_flag / stat_holiday_flag are precomputed.
4. Open cases = collections_cases.outcome IS NULL. Cases are grouped by their recorded current_bucket / queue /
   primary_product (system of record): group and filter by the recorded current_bucket, never by
   current_bucket_derived unless the question explicitly asks to recompute buckets from DPD; current_bucket disagrees
   with current_dpd in ~4% of cases, so mention that in assumptions when buckets matter. Province of a case or contact =
   collections_cases.province_code (province at case open) joined on case_id.
5. DPD: dpd is NULL for ~8% of account rows -> exclude NULL dpd from DPD-based rates (dpd IS NOT NULL).
   dpd_bucket is inconsistent with dpd in ~4% -> define bucket membership and transitions from dpd ranges
   (1-30, 31-60, 61-90, 91-120, 121-150, 151-180, 180+) or the *_derived columns, never from dpd_bucket.
   cycles_delinquent counts billing cycles, not days.
6. card_accounts / loan_accounts / deposit_accounts: one row per account; current accounts carry
   snapshot_date = DATE '{config.SNAPSHOT_ISO}' (older snapshot_date = closed/charged-off accounts). "Active" card
   accounts = account_status IN ('active','blocked'). Charge-offs: chargeoff_flag / chargeoff_date / chargeoff_amount
   on card_accounts and loan_accounts. "By product" across cards and loans = product families: every card account
   is product 'card', loans use loan_accounts.product_type (as in account_monthly_snapshot.product_type); use
   card product_code only when card products are asked for ("by card product").
7. account_monthly_snapshot: quarter-end history (Dec 2023..Jun 2026); use the parsed DATE column month_end
   (month_end_date is raw text in mixed formats). Roll rate: accounts in a DPD range at the start month-end that are
   in a worse bucket (dpd > upper bound of the start range) at the end month-end; both rows need dpd IS NOT NULL.
8. Promises: resolved promises = ptp_status IN ('kept','partially_kept','broken'); open and cancelled are excluded
   from promise rates; kept means ptp_status = 'kept' only. Promise periods use ptp_due_date; money paid against
   promises uses amount_paid_against by paid_date. Self-serve promises have agent_id NULL: when grouping by agent
   attributes LEFT JOIN agents and label NULL as 'self_serve'.
9. Experiments: randomised champion/challenger comparisons use collections_cases.assignment_method = 'random'
   (test_cell champion / challenger_A / challenger_B / no_contact_holdout). Agent-assignment pilots use
   case_assignment_history.assignment_method = 'randomised_pilot'. Rule-based assignment is confounded.
10. Cure: cure_flag + days_to_cure on collections_cases; "cured within N days of opening" = cure_flag AND
    days_to_cure <= N, cohort by case_open_date. hardship_flag is agent-coded and under-records true hardship (~60% recall).
11. Certified metrics: when the question matches one, use its formula and time basis and set metric_id; otherwise
    metric_id = null and write the SQL from the schema. Default filters: apply the ones that DEFINE the population
    or denominator (resolved promises only, active accounts only, open cases only, outbound calls only, no system
    events); do NOT apply status-exclusion filters (exclude charged_off / insolvency_hold / deceased_hold) unless
    the question asks for them -- the reporting convention keeps those cases in the population.
12. Output shape: one row per group, group key columns first, then the metric, then the denominator/count column
    (e.g. cases, promises, accounts, attempts); ORDER BY the group keys. Percentages = 100.0 * share, rounded to 2
    decimals, column names ending _pct; money rounded to 2 decimals (CAD); averages/ratios rounded to 2 decimals.
    For a single number return one row. Comparisons of two periods/cells return one row per period/cell with a
    readable label. Cap long-tailed count dimensions (e.g. least(x, 3) labelled as 3+) so groups stay meaningful.
13. Never select direct identifiers or protected attributes (names, phones, emails, addresses, DOB, gender,
    marital status, citizenship, age, FSA/postal codes, vulnerability, accent...): they are not in the schema and the
    validator rejects them (exception: when the role note says protected attributes are readable in aggregate for
    fairness analysis, group by them but never list customers). Never use SELECT * on base tables. One SELECT statement only (CTEs allowed).
14. Avoid the 1M-row customers table unless a customer-profile attribute is really needed (it has 1.02M CRM
    records for 1M people). Prefer case-level columns.
15. Named values: when the question names specific values of a dimension (test cells, strategies, queues, products,
    sites, provinces...), restrict to exactly those with a filter and return no rows for values it did not name
    (e.g. "champion vs challenger_A and challenger_B" -> test_cell IN ('champion','challenger_A','challenger_B')).
16. "Previously broken promises" on a promise = promises_to_pay.prior_broken_ptp_count (cap long tails with
    least(prior_broken_ptp_count, 3)); ptp_sequence_in_case is the promise's position in the case, not a broken count.
17. Explain non-obvious interpretation choices in `assumptions` (one line each)."""


EXAMPLES = """Worked examples (style reference; not the questions you will get):
Q: What was the promise-kept rate by queue for promises due in June 2026?
SQL: SELECT c.queue, round(100.0 * avg(CASE WHEN p.ptp_status = 'kept' THEN 1 ELSE 0 END), 2) AS promise_kept_rate_pct,
       count(*) AS promises
     FROM promises_to_pay p JOIN collections_cases c ON c.case_id = p.case_id
     WHERE p.ptp_status IN ('kept','partially_kept','broken') AND p.ptp_due_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30'
     GROUP BY 1 ORDER BY 1
plan: metric_id=promise_kept_rate, dimensions=['queue'], time=2026-06-01..2026-06-30

Q: How many complaints were raised per week in August 2026?
SQL: SELECT date_trunc('week', contact_ts_local)::DATE AS week_start, count(*) AS complaints
     FROM contact_history WHERE complaint_raised_flag AND contact_ts_local >= TIMESTAMP '2026-08-01'
       AND contact_ts_local < TIMESTAMP '2026-09-01' GROUP BY 1 ORDER BY 1

Q: Of loan accounts 31-60 days past due at the end of December 2025, what share were in a worse bucket at the end of March 2026?
SQL: WITH s AS (SELECT account_id, product_type, month_end, dpd FROM account_monthly_snapshot WHERE dpd IS NOT NULL)
     SELECT round(100.0 * avg(CASE WHEN b.dpd > 60 THEN 1 ELSE 0 END), 2) AS roll_rate_pct, count(*) AS accounts
     FROM s a JOIN s b ON a.account_id = b.account_id AND b.month_end = DATE '2026-03-31'
     WHERE a.month_end = DATE '2025-12-31' AND a.dpd BETWEEN 31 AND 60
       AND a.product_type IN ('personal_loan','auto_loan','mortgage','unsecured_loc','student_loc')
plan: metric_id=roll_rate, params from_month_end=2025-12-31, to_month_end=2026-03-31, from_dpd_min=31, from_dpd_max=60

Q: For randomised cases opened in Q2 2026, compare the 30-day cure rate of each test cell.
SQL: SELECT test_cell, round(100.0 * avg(CASE WHEN cure_flag AND days_to_cure <= 30 THEN 1 ELSE 0 END), 2) AS cure_rate_pct,
       count(*) AS cases
     FROM collections_cases
     WHERE assignment_method = 'random' AND case_open_date BETWEEN DATE '2026-04-01' AND DATE '2026-06-30'
       AND NOT coalesce(insolvency_hold_flag, false) AND NOT coalesce(deceased_hold_flag, false)
     GROUP BY 1 ORDER BY 1
plan: metric_id=cure_rate, dimensions=['test_cell'], filters=[assignment_method = random], params cure_within_days=30

Q: What is the average current DPD of open hardship cases by primary product?
SQL: SELECT primary_product, round(avg(current_dpd), 2) AS avg_dpd, count(*) AS open_cases FROM collections_cases
     WHERE outcome IS NULL AND hardship_flag GROUP BY 1 ORDER BY 1
plan: metric_id=average_dpd, dimensions=['primary_product'], filters=[hardship_flag = true]"""


# Added to the system prompt only for questions about assignment / agent / treatment effects (keeps the other
# questions' cached prompts, and their latency, unchanged).
EFFECT_QUESTION = re.compile(
    r"\b(pilot|assign\w*|treatments?|certified|certification|agents? (who|with|that)|do agents)\b", re.IGNORECASE)
EFFECT_RULES = """## Assignment, agent and treatment effect questions
The question compares outcomes by an assignment, an agent attribute, a treatment, a pilot or a strategy (e.g. "do agents
certified for X achieve a higher Y"). Then:
- The unit is the assignment: case_assignment_history h JOIN collections_cases c ON c.case_id = h.case_id. A pilot / randomised
  pilot = h.assignment_method = 'randomised_pilot'. Use the attributes recorded ON THE ASSIGNMENT ROW
  (h.certified_for_vulnerable_flag, h.hardship_flag_at_assignment, h.dpd_at_assignment, h.team_id, h.agent_id), not the
  case's later state (c.hardship_flag) and not the agents table, because they change over time: "hardship cases" =
  h.hardship_flag_at_assignment, "certified agents" = h.certified_for_vulnerable_flag, "at the DPD it was assigned" =
  h.dpd_at_assignment.
- Outcome windows start at the assignment, not at case opening. "Cure within N days" = c.cure_flag AND
  c.cure_date <= h.assigned_ts::DATE + INTERVAL N DAY. days_to_cure counts from case opening: never use it, or
  c.case_open_date, for an assignment effect (almost no case cures within 30 days of opening, so every group shows ~0%).
- Keep only assignments old enough for the window to have elapsed: h.assigned_ts::DATE <= DATE 'snapshot' - INTERVAL N DAY.
- Compare groups by putting the compared attribute in GROUP BY (one row per value): never filter on it in WHERE (that
  leaves one group), and never filter on the outcome being measured or on open cases (outcome IS NULL): cured cases are closed.
- Return one row per compared group: the rate and the number of assignments."""

# Added only for questions about message links / clicks (same reason as the effect rules: other prompts stay cached).
LINK_QUESTION = re.compile(r"\b(links?|click\w*)\b", re.IGNORECASE)
LINK_RULES = """## Message links and clicks (contact_history)
- A payment link was sent when contact_history.payment_link_id IS NOT NULL (the dictionary's "Payment link"). The SMS
  template (sms_template_id) is NOT a link marker: reminder templates are also sent without a link.
- "Payment links sent by <channel>" = outbound contacts on that channel (coalesce(channel_v2, channel)) with
  payment_link_id IS NOT NULL. "Clicked" = link_clicked_flag (link_click_ts is when). "Paid via the link" = link_payment_flag.
- A click rate is clicked links / links sent, over the same rows. Prefer clicks over email opens (opens are inflated
  by privacy proxies)."""

SYSTEM_HEAD = """You write DuckDB SQL for Maple Bank's collections analytics assistant. Analysts ask questions in plain English;
you return a plan (intent chips) and ONE read-only DuckDB SELECT over the tables below. The tables are views with the
release table names. Results are shown to analysts and scored against reference answers, so follow the business
rules exactly, keep the output shape compact, and do not add columns the question did not ask for (beyond the
group keys, the metric and its count)."""


def _code_lookups_text() -> str:
    try:
        rows = get_catalog().query(
            "SELECT code_type, code, description_en FROM code_lookups "
            "WHERE code_type IN ('outcome_code','strategy_code','product_code','contact_rule_set','routing_rule') "
            "ORDER BY code_type, code")[1]
    except Exception:
        return ""
    out: dict[str, list[str]] = {}
    for t, c, d in rows:
        out.setdefault(t, []).append(f"{c}={d}")
    return "Code lookups: " + " | ".join(f"{t}: " + "; ".join(v) for t, v in out.items())


_SYSTEM_CACHE: dict[str, list[str]] = {}


def system_prompt(access: roles.Access | None = None, question: str | None = None) -> list[str]:
    """Stable cached prefix. Roles with the same readable columns share one prefix (provider-side caching):
    the schema text omits the columns the role may not query."""
    access = access or roles.current()
    effect = bool(question and EFFECT_QUESTION.search(question))
    link = bool(question and LINK_QUESTION.search(question))
    key = roles.schema_profile(access) + ("+effect" if effect else "") + ("+link" if link else "")
    if key not in _SYSTEM_CACHE:
        _SYSTEM_CACHE[key] = [
            SYSTEM_HEAD + "\n\n" + RULES + "\n\n" + metric_catalog_text() + "\n\n" + _code_lookups_text()
            + "\n\n" + EXAMPLES + "\n\n## Schema\n" + full_schema_text(access.role)
            + ("\n\n" + EFFECT_RULES.replace("'snapshot'", "'" + config.SNAPSHOT_ISO + "'") if effect else "")
            + ("\n\n" + LINK_RULES if link else "")
        ]
    return _SYSTEM_CACHE[key]


@dataclass
class SqlResult:
    sql: str
    columns: list[str]
    rows: list[list]
    intent: Intent | None
    certified: bool
    assumptions: list[str] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    attempts: int = 0
    alt_sql: str | None = None
    note: str | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)


def plan_to_intent(plan: SqlPlan) -> Intent:
    filters = []
    for f in plan.filters:
        op = f.op.strip().lower()
        val = f.values if op in ("in", "not in", "between") else (f.values[0] if f.values else None)
        filters.append(Filter(column=f.column, op=op, value=val))
    tw = None
    if plan.time and (plan.time.start or plan.time.end):
        end = plan.time.end
        if end and end > config.SNAPSHOT_ISO:
            end = config.SNAPSHOT_ISO
        tw = TimeWindow(column=plan.time.column, start=plan.time.start, end=end, label=plan.time.label)
    params = {p.name: p.value for p in plan.params}
    return Intent(metric=plan.metric_id, filters=filters, dimensions=list(plan.dimensions), time=tw, params=params)


def run_sql(sql: str) -> tuple[list[str], list[list], list[str], str]:
    """Validate (for the current role) + execute. Returns (columns, rows, tables, executed_sql).
    Raises roles.RoleViolation when the role's policy forbids the statement, ValueError on other validation errors."""
    access = roles.current()
    v = validate_sql(sql, set(table_names()) | set(identity_tables(access)), role=access)
    if not v.ok:
        if v.violations:
            cat, msg = v.violations[0]
            raise roles.RoleViolation(cat, msg)
        raise ValueError("validation failed: " + "; ".join(v.errors))
    cols, rows, _ = get_catalog().query(v.sql, max_rows=config.MAX_RESULT_ROWS + 1)
    return cols, [list(r) for r in rows], v.tables, v.sql


def _plan(question: str, role: str, feedback: str | None, prev: SqlPlan | None) -> SqlPlan:
    from insight.llm import structured_call

    access = roles.current()
    user = f"{roles.prompt_note(access)}\nQuestion: {question}"
    if prev is not None and feedback:
        user += (f"\n\nYour previous SQL:\n{prev.sql}\n\nProblem: {feedback}\n"
                 "Return a corrected plan and SQL.")
    return structured_call(
        system=system_prompt(access, question), user=user, output_model=SqlPlan, model=config.MODEL_MAIN,
        effort=config.EFFORT_SQL, max_tokens=12000, tag="nl2sql")


def degenerate(columns: list[str], rows: list[list]) -> bool:
    """A comparison whose metric columns carry no information: 2+ groups and every metric column is constant
    (e.g. every group 0%). Group-size columns are ignored."""
    if len(rows) < 2:
        return False
    metric_idx = [i for i, c in enumerate(columns)
                  if not COUNT_COL.match(c) and all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool)
                                                    for r in rows if r[i] is not None)
                  and any(r[i] is not None for r in rows)]
    if not metric_idx:
        return False
    return all(len({r[i] for r in rows if r[i] is not None}) <= 1 for i in metric_idx)


DEGENERATE_HINT = ("the result is degenerate: every group has the same metric value (e.g. all 0%), which is suspicious. "
                   "Re-check the population and the outcome window. For effects of an assignment, agent attribute, "
                   "treatment or strategy, measure outcome windows from the assignment date (case_assignment_history."
                   "assigned_ts, cure_date <= assigned_ts::DATE + INTERVAL N DAY), use the attributes recorded on the "
                   "assignment row, and keep only assignments old enough for the window to elapse. Return a corrected plan.")


def _error_hint(err: str) -> str:
    """A generic DuckDB hint for the planner's retry (the model tends to repeat the same mistake)."""
    e = err or ""
    if re.search(r"No function matches.*\+\((TIMESTAMP|DATE),", e) or "(TIMESTAMP, BIGINT)" in e or "(DATE, BIGINT)" in e:
        return (" Hint: DuckDB cannot add an integer to a DATE/TIMESTAMP; write the bound as a literal "
                "(e.g. TIMESTAMP '2026-09-23') or use INTERVAL 1 DAY.")
    return ""


def answer_sql(question: str, role: str = "analyst") -> SqlResult:
    """LLM plan -> validated SQL -> result, with retries and the certified-template path."""
    t0 = time.time()
    feedback = None
    plan: SqlPlan | None = None
    last_err = None
    cols: list[str] = []
    rows: list[list] = []
    tables: list[str] = []
    executed = ""
    attempts = 0
    last_exc: Exception | None = None
    timings: dict[str, int] = {}
    for attempt in range(MAX_RETRIES + 1):
        attempts = attempt + 1
        tp = time.time()
        plan = _plan(question, role, feedback, plan)
        timings[f"llm_{attempt}"] = int((time.time() - tp) * 1000)
        try:
            te = time.time()
            cols, rows, tables, executed = run_sql(plan.sql)
            timings[f"sql_{attempt}"] = int((time.time() - te) * 1000)
            if not rows and attempt == 0:  # one retry for an empty result: more only adds latency
                feedback = ("the query returned 0 rows. Check filter values against the listed column values "
                            "(case, spelling), date ranges, and the channel/direction conventions.")
                if re.search(r"charge_?off", plan.sql, re.IGNORECASE) and re.search(r"snapshot_date\s*=", plan.sql, re.IGNORECASE):
                    feedback += (" Closed and charged-off card/loan accounts keep an older snapshot_date than "
                                 + config.SNAPSHOT_ISO + ", so do not restrict charge-off questions to snapshot_date = "
                                 + config.SNAPSHOT_ISO + " (filter on chargeoff_flag / chargeoff_date instead).")
                last_err = "empty result"
                continue
            last_err = None
            break
        except Exception as e:  # validation or execution error -> retry with the message
            last_exc = e
            last_err = str(e).splitlines()[0][:500]
            feedback = f"the SQL failed: {last_err}" + _error_hint(last_err)
    if plan is None or last_err not in (None, "empty result"):
        if isinstance(last_exc, roles.RoleViolation):
            raise last_exc  # the role's policy forbids what was asked: surface as a refusal
        raise RuntimeError(f"could not produce a valid query: {last_err}")

    degenerate_note = None
    if rows and degenerate(cols, rows):  # sanity check: one re-plan with a hint, keep the better plan
        try:
            tp = time.time()
            plan2 = _plan(question, role, DEGENERATE_HINT, plan)
            timings["llm_degenerate"] = int((time.time() - tp) * 1000)
            c2, r2, t2, e2 = run_sql(plan2.sql)
            if r2 and not degenerate(c2, r2):
                plan, cols, rows, tables, executed = plan2, c2, r2, t2, e2
                degenerate_note = "the first plan gave identical values in every group; re-planned with a hint"
        except Exception:  # keep the first plan
            pass
        if degenerate_note is None:
            degenerate_note = "every group has the same value: check the definition before relying on this comparison"

    intent = plan_to_intent(plan)
    certified = False
    alt_sql = None
    note = None
    if intent.metric in SPECS and PREFER_TEMPLATE:
        try:
            tsql = compile_intent(intent)
            tcols, trows, ttables, texec = run_sql(tsql)
            if trows:
                alt_sql, note = executed, "LLM SQL kept as alternative; certified template used"
                cols, rows, tables, executed = tcols, trows, ttables, texec
                certified = True
        except (CompileError, ValueError, Exception) as e:  # template could not express the question
            note = f"certified template not used: {str(e)[:160]}"
    if certified:
        alt = exclusion_alternative(intent)
        if alt:
            note = (note + "; " if note else "") + alt
    if degenerate_note and not certified:
        note = (note + "; " if note else "") + degenerate_note
    intent.certified = certified
    timings["total"] = int((time.time() - t0) * 1000)
    return SqlResult(sql=executed, columns=cols, rows=rows, intent=intent, certified=certified,
                     assumptions=list(plan.assumptions), followups=list(plan.followups), tables=tables,
                     attempts=attempts, alt_sql=alt_sql, note=note, timings_ms=timings)


def exclusion_alternative(intent: Intent) -> str | None:
    """The certified metric with its status-exclusion default filters applied, as a caveat line."""
    from insight.formatting import rows_to_csv
    from insight.metrics import has_exclusions

    if not has_exclusions(intent):
        return None
    try:
        cols, rows, _, _ = run_sql(compile_intent(intent, with_exclusions=True))
    except Exception:
        return None
    return ("With the metric's status-exclusion default filters applied (" + ", ".join(SPECS[intent.metric].exclusions)
            + "):\n" + rows_to_csv(cols, rows[:8]))


def recompile(intent: Intent) -> SqlResult:
    """UI chip edit: recompile a certified-metric intent without calling the LLM."""
    sql = compile_intent(intent)
    cols, rows, tables, executed = run_sql(sql)
    intent.certified = True
    return SqlResult(sql=executed, columns=cols, rows=rows, intent=intent, certified=True, tables=tables)
