"""Rule-based intent parser for certified metrics: the no-LLM fallback for metric questions.

Used when ANTHROPIC_API_KEY is missing or the LLM call fails. It recognises the certified metric
(name / synonyms), "by <dimension>" phrases, calendar periods and a few parameters, then compiles
the certified template (insight.metrics). Anything it cannot recognise returns None, so the
pipeline says it could not answer rather than guessing.
"""

from __future__ import annotations

import calendar
import re

from insight import config
from insight.metrics import CompileError, compile_intent
from insight.models import Filter, Intent, TimeWindow

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
SNAP = config.SNAPSHOT_ISO

METRIC_PATTERNS = [
    ("broken_promise_rate", r"broken[- ]promise|break rate|ptp break"),
    ("promise_kept_rate", r"promise[- ]kept|kept rate|ptp kept|promises? (were )?kept"),
    ("cost_per_rpc", r"cost per (rpc|right[- ]party)"),
    ("cost_per_contact", r"cost per contact|contact cost|cost per attempt"),
    ("rpc_rate", r"right[- ]party contact rate|\brpc rate|reach rate"),
    ("ptp_rate", r"\bptp rate|promise rate|promises? per (rpc|right)"),
    ("contact_attempts_per_case", r"attempts per case|contact attempts .*on average|on average.*contact attempts|touches per case"),
    ("collected_amount", r"paid against promises|amount collected|how much (was|did we) (paid|collect)|recoveries"),
    ("hardship_rate", r"hardship rate|share of .*hardship"),
    ("cure_rate", r"\bcure|\bcured"),
    ("average_dpd", r"average (days past due|dpd)|mean dpd|average arrears"),
    ("delinquency_rate", r"delinquency rate|days past due today|1 or more days past due|arrears rate"),
    ("roll_rate", r"\broll(ed)?\b|roll rate|flow rate"),
    ("payroll_delay_share", r"payroll .*late|late payroll|payroll delay"),
    ("open_case_count", r"how many .*cases (are )?open|open cases.*how many|number of open cases"),
]

DIMENSIONS = [
    (r"number of previously broken promises|previously broken|prior broken", "least(prior_broken_ptp_count, 3) AS prior_broken"),
    (r"agent site|by site", "agent_site"),
    (r"local hour|hour of day|by hour", "contact_hour_local"),
    (r"current bucket|by bucket|delinquency bucket", "current_bucket"),
    (r"primary product", "primary_product"),
    (r"card product", "product_code"),
    (r"by queue|per queue", "queue"),
    (r"by province|customer province|per province", "province"),
    (r"by channel|per channel", "channel"),
    (r"test cell|champion|challenger", "test_cell"),
    (r"by strategy", "strategy_code"),
    (r"by product", "product_type"),
]

# Only offered to a role that may read protected attributes in aggregate (model_risk); every other role's SQL is
# rejected by the validator even if these dimensions are compiled.
PROTECTED_DIMENSIONS = [
    (r"gender|\bsex\b", "gender"), (r"marital", "marital_status"), (r"citizenship", "citizenship"),
    (r"newcomer", "newcomer"), (r"age band|age group", "age_band"), (r"household size", "household_size"),
    (r"accessibility", "accessibility"), (r"vulnerab\w*", "vulnerability"), (r"urban[_ /-]rural", "urban_rural"),
]

TIME_COL = {"cure_rate": "case_open_date", "hardship_rate": "case_open_date"}


def _month_range(y: int, m: int) -> tuple[str, str]:
    last = calendar.monthrange(y, m)[1]
    end = f"{y:04d}-{m:02d}-{last:02d}"
    return f"{y:04d}-{m:02d}-01", min(end, SNAP)


def parse_time(q: str) -> TimeWindow | None:
    ql = q.lower()
    m = re.search(r"between (\d{1,2}) and (\d{1,2}) (\w+) (\d{4})", ql)
    if m and m.group(3) in MONTHS:
        mon, y = MONTHS[m.group(3)], int(m.group(4))
        return TimeWindow(start=f"{y}-{mon:02d}-{int(m.group(1)):02d}", end=f"{y}-{mon:02d}-{int(m.group(2)):02d}")
    m = re.search(r"\b(\w+)\s*[-–]\s*(\w+) (\d{4})", ql)
    if m and m.group(1) in MONTHS and m.group(2) in MONTHS:
        y = int(m.group(3))
        s, _ = _month_range(y, MONTHS[m.group(1)])
        _, e = _month_range(y, MONTHS[m.group(2)])
        return TimeWindow(start=s, end=e, label=m.group(0))
    m = re.search(r"\b(january|february|march|april|may|june|july|august|september|october|november|december) (\d{4})", ql)
    if m:
        s, e = _month_range(int(m.group(2)), MONTHS[m.group(1)])
        return TimeWindow(start=s, end=e, label=m.group(0))
    m = re.search(r"\b(in|during|since|opened in) (\d{4})\b", ql)
    if m:
        y = int(m.group(2))
        return TimeWindow(start=f"{y}-01-01", end=min(f"{y}-12-31", SNAP), label=str(y))
    if "last month" in ql:
        return TimeWindow(start="2026-08-01", end="2026-08-31", label="August 2026")
    return None


# Cues the rule parser cannot express: answer None rather than a misleading certified number.
UNSUPPORTED = re.compile(r"\bpilot\b|certified|\bagents? (who|that|with)\b|do agents|higher|lower|highest|lowest|"
                         r"\bbest\b|\bworst\b|versus|\bvs\b|correlat|driver|why|trend|per week|weekly|daily|each day|"
                         r"excluding|except|top \d+|\bwhich\b|\bq[1-4]\b|quarter|tenure|\bband\b", re.IGNORECASE)


def parse_intent(question: str) -> Intent | None:
    from insight import roles

    protected_ok = roles.current().protected_aggregate
    dimensions = DIMENSIONS + (PROTECTED_DIMENSIONS if protected_ok else [])
    q = question.lower()
    if UNSUPPORTED.search(q.replace("age band", "age_band") if protected_ok else q) \
            and not re.search(r"champion|challenger", q):
        return None
    metric = next((mid for mid, pat in METRIC_PATTERNS if re.search(pat, q)), None)
    if metric is None:
        return None
    dims = []
    for pat, dim in dimensions:
        if re.search(pat, q) and dim not in dims:
            dims.append(dim)
    # every "by <x>" phrase must map to a known dimension, otherwise do not guess
    for m in re.finditer(r"\bby ((?:the )?[a-z_-]+(?: [a-z_-]+)?)", q):
        phrase = "by " + m.group(1)
        if not any(re.search(pat, phrase) for pat, _ in dimensions) and not re.search(
                r"by (the )?end of|by \d|by (the )?(due|snapshot)", phrase):
            return None
    if metric == "delinquency_rate" and "product_type" in dims:
        dims = ["product_code" if "card" in q else "product_type"]
    filters: list[Filter] = []
    params: dict = {}
    if metric == "delinquency_rate" and re.search(r"\bloans?\b", q) and "card" not in q:
        params["product_family"] = "loan"
    t = parse_time(question)
    if metric in TIME_COL and t:
        t.column = TIME_COL[metric]
    if re.search(r"randomi[sz]ed", q) and metric in ("promise_kept_rate", "broken_promise_rate"):
        filters.append(Filter(column="c.assignment_method", op="=", value="random"))
        cells = re.findall(r"champion|challenger_[ab]", q, re.IGNORECASE)
        if cells:
            filters.append(Filter(column="c.test_cell", op="in",
                                  value=sorted({c if c == "champion" else "challenger_" + c[-1].upper() for c in cells})))
    if metric == "cure_rate":
        m = re.search(r"within (\d+) days", q)
        if m:
            params["cure_within_days"] = int(m.group(1))
    if metric == "roll_rate":
        ms = re.findall(r"end of (january|february|march|april|may|june|july|august|september|october|november|december) (\d{4})", q)
        if len(ms) < 2:
            return None
        params["from_month_end"] = _month_range(int(ms[0][1]), MONTHS[ms[0][0]])[1]
        params["to_month_end"] = _month_range(int(ms[1][1]), MONTHS[ms[1][0]])[1]
        m = re.search(r"(\d+)\s*-\s*(\d+) days past due", q)
        if m:
            params["from_dpd_min"], params["from_dpd_max"] = int(m.group(1)), int(m.group(2))
        dims = ["product_type"] if "product" in q else []
        t = None
    if metric == "open_case_count":
        return Intent(metric="open_case_count", dimensions=[d for d in dims if d in ("current_bucket", "queue",
                                                                                     "primary_product")])
    return Intent(metric=metric, dimensions=dims, filters=filters, time=t, params=params)


def compile_any(intent: Intent) -> str:
    if intent.metric == "open_case_count":
        dims = intent.dimensions or []
        sel = ", ".join(dims + ["count(*) AS open_cases"])
        sql = f"SELECT {sel} FROM collections_cases WHERE outcome IS NULL"
        if dims:
            sql += " GROUP BY " + ", ".join(str(i + 1) for i in range(len(dims))) + " ORDER BY 1"
        return sql
    return compile_intent(intent)


def offline_answer_sql(question: str):
    from insight.nl2sql import SqlResult, run_sql

    intent = parse_intent(question)
    if intent is None:
        return None
    try:
        sql = compile_any(intent)
        cols, rows, tables, executed = run_sql(sql)  # raises roles.RoleViolation (a PermissionError): not swallowed
    except (CompileError, ValueError):
        return None
    from insight.nl2sql import exclusion_alternative

    intent.certified = intent.metric != "open_case_count"
    alt = exclusion_alternative(intent) if intent.certified else None
    return SqlResult(sql=executed, columns=cols, rows=rows, intent=intent, certified=intent.certified,
                     assumptions=["Answered by the rule-based intent parser (LLM not available)."], tables=tables,
                     note="offline intent parser" + (f"; {alt}" if alt else ""))
