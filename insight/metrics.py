"""Certified metric templates (metric_definitions.csv) compiled deterministically to SQL.

An `Intent` (metric, dimensions, filters, time window, params) compiles to one SQL statement
that always applies the certified formula and default filters. The UI edits intent chips and
calls `compile_intent()` again without the LLM. The LLM planner fills the same Intent; when the
metric is certified and every chip resolves, the pipeline runs the compiled SQL.

Conventions (match labels/benchmark_dev_answers.csv): group keys first, then the metric
(percentages as 0-100 with 2 decimals, CAD/days/ratios with 2 decimals), then the denominator
count; ORDER BY the group keys.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from insight import config
from insight.models import Filter, Intent, TimeWindow

SNAP = config.SNAPSHOT_ISO


@dataclass
class Join:
    alias: str
    table: str
    clause: str


@dataclass
class MetricSpec:
    metric_id: str
    base: str
    alias: str
    value_sql: str
    value_alias: str
    count_alias: str
    count_sql: str = "count(*)"
    where: list[str] = field(default_factory=list)
    time_col: str | None = None
    time_is_ts: bool = False
    joins: dict[str, Join] = field(default_factory=dict)
    dims: dict[str, tuple[str, str | None]] = field(default_factory=dict)  # name -> (expr, join alias)
    notes: str = ""
    compilable: bool = True
    # status-exclusion default filters (holds, charged-off): not applied by default, offered as an alternative
    exclusions: list[str] = field(default_factory=list)


CASE_JOIN = {"c": Join("c", "collections_cases", "JOIN collections_cases c ON c.case_id = {a}.case_id")}
AGENT_JOIN = {"a": Join("a", "agents", "LEFT JOIN agents a ON a.agent_id = {a}.agent_id")}
CASE_DIMS = {
    "queue": ("c.queue", "c"), "current_bucket": ("c.current_bucket", "c"), "primary_product": ("c.primary_product", "c"),
    "province": ("c.province_code", "c"), "province_code": ("c.province_code", "c"), "strategy_code": ("c.strategy_code", "c"),
    "test_cell": ("c.test_cell", "c"), "assignment_method": ("c.assignment_method", "c"),
    "language_of_service": ("c.language_of_service", "c"),
}
AGENT_DIMS = {"agent_site": ("coalesce(a.site, 'self_serve')", "a"), "site": ("coalesce(a.site, 'self_serve')", "a"),
              "agent_role": ("a.role", "a"), "agent_team": ("a.team_id", "a")}


# Protected-attribute dimensions for offline fairness analysis (role model_risk only: the validator rejects these
# columns for every other role). Reached through the case's customer: collections_cases.coll_customer_ref is a CRM id.
CUSTOMER_JOIN = Join("cu", "customers", "LEFT JOIN customers cu ON cu.crm_customer_id = c.coll_customer_ref")
PROTECTED_DIMS = {
    "gender": "cu.gender_code", "marital_status": "cu.marital_status", "citizenship": "cu.citizenship_status",
    "newcomer": "cu.newcomer_program_flag", "age_band": "cu.age_band", "household_size": "cu.household_size",
    "accessibility": "cu.accessibility_needs_flag", "vulnerability": "cu.vulnerability_flag",
    "urban_rural": "cu.urban_rural",
}


def _rate(cond: str) -> str:
    return f"round(100.0 * avg(CASE WHEN {cond} THEN 1 ELSE 0 END), 2)"


def _specs() -> dict[str, MetricSpec]:
    resolved = "p.ptp_status IN ('kept','partially_kept','broken')"
    s: dict[str, MetricSpec] = {}
    s["promise_kept_rate"] = MetricSpec(
        "promise_kept_rate", "promises_to_pay", "p", _rate("p.ptp_status = 'kept'"), "promise_kept_rate_pct", "promises",
        where=[resolved], time_col="ptp_due_date", joins={**CASE_JOIN, **AGENT_JOIN}, dims={**CASE_DIMS, **AGENT_DIMS},
        notes="resolved promises only; partially_kept counts as not kept; period = promise due date")
    s["broken_promise_rate"] = MetricSpec(
        "broken_promise_rate", "promises_to_pay", "p", _rate("p.ptp_status = 'broken'"), "broken_rate_pct", "promises",
        where=[resolved], time_col="ptp_due_date", joins={**CASE_JOIN, **AGENT_JOIN}, dims={**CASE_DIMS, **AGENT_DIMS},
        notes="resolved promises only; period = promise due date")
    s["rpc_rate"] = MetricSpec(
        "rpc_rate", "contact_history", "h", _rate("h.rpc_flag"), "rpc_rate_pct", "attempts",
        where=["coalesce(h.channel_v2, h.channel) = 'call'", "h.direction = 'outbound'"], time_col="contact_ts_local",
        time_is_ts=True, joins={**CASE_JOIN, **AGENT_JOIN}, dims={**CASE_DIMS, **AGENT_DIMS,
                                                                  "hour": ("h.contact_hour_local", None)},
        notes="outbound call attempts; channel = coalesce(channel_v2, channel)")
    s["ptp_rate"] = MetricSpec(
        "ptp_rate", "contact_history", "h", _rate("h.ptp_made_flag"), "ptp_rate_pct", "rpcs",
        where=["h.rpc_flag"], time_col="contact_ts_local", time_is_ts=True, joins={**CASE_JOIN, **AGENT_JOIN},
        dims={**CASE_DIMS, **AGENT_DIMS}, notes="promises per right-party contact")
    s["cost_per_contact"] = MetricSpec(
        "cost_per_contact", "contact_history", "h", "round(sum(h.contact_cost_cad) / count(h.contact_id), 2)",
        "cost_per_contact_cad", "contacts", where=["coalesce(h.channel_v2, h.channel) <> 'system'"],
        time_col="contact_ts_local", time_is_ts=True, joins={**CASE_JOIN, **AGENT_JOIN},
        dims={**CASE_DIMS, **AGENT_DIMS, "channel": ("coalesce(h.channel_v2, h.channel)", None)},
        notes="system events excluded")
    s["cost_per_rpc"] = MetricSpec(
        "cost_per_rpc", "contact_history", "h",
        "round(sum(h.contact_cost_cad) / nullif(count(*) FILTER (WHERE h.rpc_flag), 0), 2)", "cost_per_rpc_cad",
        "rpcs", count_sql="count(*) FILTER (WHERE h.rpc_flag)", where=["coalesce(h.channel_v2, h.channel) <> 'system'"],
        time_col="contact_ts_local", time_is_ts=True, joins={**CASE_JOIN, **AGENT_JOIN},
        dims={**CASE_DIMS, **AGENT_DIMS, "channel": ("coalesce(h.channel_v2, h.channel)", None)})
    s["contact_attempts_per_case"] = MetricSpec(
        "contact_attempts_per_case", "contact_history", "h", "round(count(*) / count(DISTINCT h.case_id), 2)",
        "attempts_per_case", "cases", count_sql="count(DISTINCT h.case_id)", where=["h.direction = 'outbound'"],
        time_col="contact_ts_local", time_is_ts=True, joins={**CASE_JOIN, **AGENT_JOIN},
        dims={**CASE_DIMS, **AGENT_DIMS, "channel": ("coalesce(h.channel_v2, h.channel)", None)},
        notes="outbound attempts / distinct cases contacted")
    s["collected_amount"] = MetricSpec(
        "collected_amount", "promises_to_pay", "p", "round(sum(p.amount_paid_against), 2)", "collected_cad",
        "payments", count_sql="count(*) FILTER (WHERE p.amount_paid_against > 0)",
        where=["p.paid_date IS NOT NULL"], time_col="paid_date", joins={**CASE_JOIN, **AGENT_JOIN},
        dims={**CASE_DIMS, **AGENT_DIMS}, notes="payments received against promises, by payment date")
    s["hardship_rate"] = MetricSpec(
        "hardship_rate", "collections_cases", "c", _rate("c.hardship_flag"), "hardship_rate_pct", "cases",
        time_col="case_open_date", joins={"a": Join("a", "agents", "LEFT JOIN agents a ON a.agent_id = c.assigned_agent_id")},
        dims={k: (v[0], None) for k, v in CASE_DIMS.items()}, notes="agent-coded hardship (under-records true hardship)")
    s["cure_rate"] = MetricSpec(
        "cure_rate", "collections_cases", "c", _rate("c.cure_flag{within}"), "cure_rate_pct", "cases",
        exclusions=["NOT coalesce(c.insolvency_hold_flag, false)", "NOT coalesce(c.deceased_hold_flag, false)"],
        time_col="case_open_date", dims={k: (v[0], None) for k, v in CASE_DIMS.items()},
        joins={"a": Join("a", "agents", "LEFT JOIN agents a ON a.agent_id = c.assigned_agent_id")},
        notes="cohort of cases opened in the period; holds kept in the population (status exclusions only on request); "
              "param cure_within_days restricts to days_to_cure <= N")
    s["average_dpd"] = MetricSpec(
        "average_dpd", "collections_cases", "c", "round(avg(c.current_dpd), 2)", "avg_dpd", "open_cases",
        where=["c.outcome IS NULL"], dims={k: (v[0], None) for k, v in CASE_DIMS.items()}, notes="open cases only")
    s["delinquency_rate"] = MetricSpec(
        "delinquency_rate", "card_accounts", "x", _rate("x.dpd >= 1"), "delinquency_rate_pct", "accounts",
        where=[f"x.snapshot_date = DATE '{SNAP}'", "x.account_status IN ('active','blocked')", "x.dpd IS NOT NULL"],
        dims={"product_code": ("x.product_code", None), "card_tier": ("x.card_tier", None),
              "card_network": ("x.card_network", None), "dpd_bucket": ("x.dpd_bucket_derived", None)},
        notes="cards: active (incl. blocked) accounts at the snapshot with known dpd; param product_family=loan "
              "uses loan_accounts (not charged off)")
    s["payroll_delay_share"] = MetricSpec(
        "payroll_delay_share", "deposit_accounts", "x", _rate("x.payroll_delay_days > 7"), "payroll_delay_share_pct",
        "accounts", where=[f"x.snapshot_date = DATE '{SNAP}'", "x.payroll_deposit_flag"],
        dims={"product_type": ("x.product_type", None), "province": ("x.transit_number", None)})
    s["roll_rate"] = MetricSpec(
        "roll_rate", "account_monthly_snapshot", "a", "", "roll_rate_pct", "accounts", compilable=False,
        notes="special template: see compile_roll_rate")
    s["write_off_rate"] = MetricSpec(
        "write_off_rate", "card_accounts", "x", "", "write_off_rate_pct", "accounts", compilable=False,
        notes="charge-offs: use LLM SQL over card_accounts + loan_accounts (chargeoff_date in period)")
    return s


SPECS = _specs()


class CompileError(ValueError):
    pass


def _lit(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    sv = str(v).strip()
    if sv.lower() in ("true", "false"):
        return sv.lower()
    if re.fullmatch(r"-?\d+(\.\d+)?", sv):
        return sv
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", sv):
        return f"DATE '{sv}'"
    return "'" + sv.replace("'", "''") + "'"


def _columns_of(table: str) -> set[str]:
    from insight.catalog import get_catalog

    return set(get_catalog().columns.get(table, []))


def _qualify(expr_sql: str, spec: MetricSpec, used: set[str]) -> str:
    """Qualify bare columns in an expression with the base alias or a join alias."""
    try:
        node = sqlglot.parse_one(expr_sql, read="duckdb")
    except Exception as e:
        raise CompileError(f"cannot parse expression {expr_sql!r}: {e}") from e
    base_cols = _columns_of(spec.base)
    for col in node.find_all(exp.Column):
        tbl = col.table
        name = col.name
        if tbl:
            if tbl == spec.alias:
                if name not in base_cols:
                    raise CompileError(f"unknown column {tbl}.{name}")
                continue
            j = spec.joins.get(tbl)
            if not j or name not in _columns_of(j.table):
                raise CompileError(f"unknown column {tbl}.{name}")
            used.add(tbl)
            continue
        if name in base_cols:
            col.set("table", exp.to_identifier(spec.alias))
            continue
        hits = [a for a, j in spec.joins.items() if name in _columns_of(j.table)]
        if len(hits) == 1:
            col.set("table", exp.to_identifier(hits[0]))
            used.add(hits[0])
            continue
        raise CompileError(f"unknown or ambiguous column {name}")
    return node.sql(dialect="duckdb")


def _dim_expr(dim: str, spec: MetricSpec, used: set[str]) -> tuple[str, str]:
    d = dim.strip()
    alias = None
    m = re.match(r"(.+?)\s+AS\s+([A-Za-z_][A-Za-z0-9_]*)$", d, re.IGNORECASE)
    if m:
        d, alias = m.group(1).strip(), m.group(2)
    key = d.lower().replace(" ", "_")
    m2 = re.fullmatch(r"(?:[a-z_]\w*)\.([a-z_]\w*)", key)  # a.site / c.queue: the template alias is implied
    if key not in spec.dims and m2 and m2.group(1) in spec.dims:
        key = m2.group(1)
    if key in spec.dims:
        e, j = spec.dims[key]
        if j:
            used.add(j)
        return e, alias or key
    e = _qualify(d, spec, used)
    if not alias:
        alias = re.sub(r"\W+", "_", d.split(".")[-1]).strip("_").lower() or "dim"
    return e, alias


def _filter_sql(f: Filter, spec: MetricSpec, used: set[str]) -> str:
    col = _qualify(f.column, spec, used)
    op = f.op.strip().lower()
    v = f.value
    if op in ("is null", "is not null"):
        return f"{col} {op.upper()}"
    if op in ("in", "not in"):
        vals = v if isinstance(v, list) else [x.strip() for x in str(v).split(",")]
        return f"{col} {op.upper()} ({', '.join(_lit(x) for x in vals)})"
    if op == "between":
        vals = v if isinstance(v, list) else [x.strip() for x in str(v).split(",")]
        if len(vals) != 2:
            raise CompileError("between needs two values")
        return f"{col} BETWEEN {_lit(vals[0])} AND {_lit(vals[1])}"
    if op in ("=", "!=", "<>", ">", ">=", "<", "<="):
        if isinstance(v, list):
            v = v[0] if v else None
        return f"{col} {op} {_lit(v)}"
    raise CompileError(f"unsupported operator {f.op}")


def _time_sql(t: TimeWindow, spec: MetricSpec, used: set[str]) -> list[str]:
    col_name = t.column or spec.time_col
    if not col_name:
        raise CompileError(f"metric {spec.metric_id} has no time column; give one explicitly")
    col = _qualify(col_name, spec, used)
    out = []
    is_ts = spec.time_is_ts if col_name in (spec.time_col, None) else col_name.endswith(("_ts", "_ts_local", "_utc"))
    if t.start:
        out.append(f"{col} >= {'TIMESTAMP' if is_ts else 'DATE'} '{t.start}'")
    if t.end:
        if is_ts:
            end = (dt.date.fromisoformat(t.end) + dt.timedelta(days=1)).isoformat()
            out.append(f"{col} < TIMESTAMP '{end}'")
        else:
            out.append(f"{col} <= DATE '{t.end}'")
    return out


def compile_roll_rate(intent: Intent) -> str:
    p = dict(intent.params or {})
    start = p.get("from_month_end")
    end = p.get("to_month_end")
    if not (start and end):
        raise CompileError("roll_rate needs params from_month_end and to_month_end")
    lo, hi = int(p.get("from_dpd_min", 1)), int(p.get("from_dpd_max", 30))
    dims = intent.dimensions or ["product_type"]
    dim_sql = []
    for d in dims:
        if d not in ("product_type", "account_status"):
            raise CompileError(f"roll_rate dimension {d} not supported")
        dim_sql.append(f"a.{d}")
    sel = ", ".join(dim_sql)
    return (
        "WITH s AS (SELECT account_id, product_type, account_status, month_end, dpd FROM account_monthly_snapshot "
        "WHERE dpd IS NOT NULL)\n"
        f"SELECT {sel}, round(100.0 * avg(CASE WHEN b.dpd > {hi} THEN 1 ELSE 0 END), 2) AS roll_rate_pct, "
        "count(*) AS accounts\n"
        f"FROM s a JOIN s b ON a.account_id = b.account_id AND b.month_end = DATE '{end}'\n"
        f"WHERE a.month_end = DATE '{start}' AND a.dpd BETWEEN {lo} AND {hi}\n"
        f"GROUP BY ALL ORDER BY {', '.join(str(i + 1) for i in range(len(dim_sql)))}"
    )


def has_exclusions(intent: Intent) -> bool:
    return bool(intent.metric in SPECS and SPECS[intent.metric].exclusions)


def compile_intent(intent: Intent, with_exclusions: bool | None = None) -> str:
    """Compile a certified-metric intent to SQL, or raise CompileError.

    Population/denominator default filters are always applied; status exclusions (holds, charged-off)
    only when with_exclusions (or intent.params['apply_exclusions']) is true."""
    if not intent.metric or intent.metric not in SPECS:
        raise CompileError(f"not a certified metric: {intent.metric}")
    spec = SPECS[intent.metric]
    if spec.metric_id == "roll_rate":
        return compile_roll_rate(intent)
    if not spec.compilable:
        raise CompileError(f"{spec.metric_id} has no deterministic template")
    params = dict(intent.params or {})
    if spec.metric_id == "delinquency_rate" and str(params.get("product_family", "card")).lower().startswith("loan"):
        spec = MetricSpec(
            "delinquency_rate", "loan_accounts", "x", _rate("x.dpd >= 1"), "delinquency_rate_pct", "accounts",
            where=[f"x.snapshot_date = DATE '{SNAP}'", "NOT coalesce(x.chargeoff_flag, false)", "x.dpd IS NOT NULL"],
            dims={"product_type": ("x.product_type", None), "product_code": ("x.product_code", None)})
    used: set[str] = set()
    value_sql = spec.value_sql
    if "{within}" in value_sql:
        n = params.get("cure_within_days")
        value_sql = value_sql.replace("{within}", f" AND c.days_to_cure <= {int(n)}" if n not in (None, "") else "")
    if any(d.strip().lower().replace(" ", "_") in PROTECTED_DIMS for d in intent.dimensions):
        if not (spec.base == "collections_cases" or "c" in spec.joins):
            raise CompileError(f"{spec.metric_id} cannot be broken down by a customer attribute")
        spec = dataclasses.replace(spec, joins={**spec.joins, "cu": CUSTOMER_JOIN},
                                   dims={**spec.dims, **{k: (v, "cu") for k, v in PROTECTED_DIMS.items()}})
    dims = [_dim_expr(d, spec, used) for d in intent.dimensions]
    if "cu" in used and spec.base != "collections_cases":
        used.add("c")
    where = list(spec.where)
    if with_exclusions is None:
        with_exclusions = str(params.get("apply_exclusions", "")).lower() in ("1", "true", "yes")
    if with_exclusions:
        where += spec.exclusions
    if intent.time and (intent.time.start or intent.time.end):
        where += _time_sql(intent.time, spec, used)
    for f in intent.filters:
        where.append(_filter_sql(f, spec, used))
    select = [f"{e} AS {a}" for e, a in dims] + [f"{value_sql} AS {spec.value_alias}", f"{spec.count_sql} AS {spec.count_alias}"]
    joins = [spec.joins[j].clause.format(a=spec.alias) for j in sorted(used) if j in spec.joins]
    sql = f"SELECT {', '.join(select)}\nFROM {spec.base} {spec.alias}"
    if joins:
        sql += "\n" + "\n".join(joins)
    if where:
        sql += "\nWHERE " + "\n  AND ".join(where)
    if dims:
        sql += "\nGROUP BY " + ", ".join(str(i + 1) for i in range(len(dims)))
        sql += "\nORDER BY " + ", ".join(str(i + 1) for i in range(len(dims)))
    return sql


def metric_catalog_text() -> str:
    """Certified metrics for the LLM prompt: definition + the canonical SQL pattern."""
    from insight.catalog import get_catalog

    rows = get_catalog().query(
        "SELECT metric_id, metric_name, business_definition, formula, time_basis, default_filters, unit, synonyms "
        "FROM metric_definitions ORDER BY metric_id")[1]
    lines = ["Certified metrics (use these formulas and default filters exactly):"]
    for r in rows:
        mid = r[0]
        spec = SPECS.get(mid)
        canon = ""
        if spec and spec.compilable and spec.value_sql:
            w = " AND ".join(spec.where) if spec.where else "(none)"
            if spec.exclusions:
                canon += f"\n    status exclusions (only if asked): {' AND '.join(spec.exclusions)}"
            canon = (f"\n    canonical: SELECT <dims>, {spec.value_sql.replace('{within}', '')} AS {spec.value_alias}, "
                     f"{spec.count_sql} AS {spec.count_alias} FROM {spec.base} {spec.alias} WHERE {w}"
                     f"{' AND <period on ' + spec.alias + '.' + spec.time_col + '>' if spec.time_col else ''}")
        if spec and spec.notes:
            canon += f"\n    notes: {spec.notes}"
        lines.append(f"- {mid} ({r[1]}): {r[2]} | formula {r[3]} | time basis: {r[4]} | default filters: {r[5]} | "
                     f"unit {r[6]} | synonyms {r[7]}{canon}")
    lines.append(
        "- roll_rate canonical: WITH s AS (SELECT account_id, product_type, month_end, dpd FROM account_monthly_snapshot "
        "WHERE dpd IS NOT NULL) SELECT a.product_type, round(100.0*avg(CASE WHEN b.dpd > <upper dpd of start bucket> "
        "THEN 1 ELSE 0 END),2) AS roll_rate_pct, count(*) AS accounts FROM s a JOIN s b ON a.account_id=b.account_id "
        "AND b.month_end=<end> WHERE a.month_end=<start> AND a.dpd BETWEEN <lo> AND <hi> GROUP BY 1 ORDER BY 1")
    return "\n".join(lines)
