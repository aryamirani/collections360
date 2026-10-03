"""sqlglot validator for every SQL statement Layer 2 runs.

Rules (design doc, Layer 2 step 4):
  * exactly one statement, and it must be a read-only query (SELECT / UNION / WITH ... SELECT)
  * no DDL/DML, PRAGMA, SET, ATTACH, COPY, EXPORT or other commands anywhere in the tree
  * tables only from the analytics catalog allow-list (CTE names are fine); no schema
    hopping (src., main., information_schema) and no table functions (read_csv, glob, ...)
  * no Direct PII, protected attribute or proxy columns (insight.governance), no SELECT *
    (it would pull those columns in), no whole-row references
  * a LIMIT is appended when the outer query has none (text append, so the query the
    model wrote is otherwise unchanged)
  * with `role=` (an insight.roles.Access): the role's table allow-list, its column blocklist
    (insight.roles.blocked_for: model_risk may read protected attributes, analysts may not read
    quasi-identifiers other than province_code, ...) and, for aggregate-only roles, "aggregates only"
    (no per-row projections, no grouping by customer / case / account identifiers)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from insight import config
from insight.governance import blocked_columns

_FORBIDDEN_NODES = [
    name
    for name in (
        "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command", "Merge", "Copy", "Pragma", "Set",
        "Transaction", "Commit", "Rollback", "Use", "Attach", "Detach", "LoadData", "Describe", "Export",
        "Install", "Grant", "Revoke", "TruncateTable", "Analyze", "Kill", "ReadCSV", "ReadParquet",
    )
    if hasattr(exp, name)
]
_FORBIDDEN_CLASSES = tuple(getattr(exp, n) for n in _FORBIDDEN_NODES)

_FUNC_DENY_PREFIX = ("read_", "parquet_", "csv_", "json_scan", "sniff", "glob", "duckdb_", "pragma_", "iceberg",
                     "delta_scan", "sqlite_", "postgres_", "mysql_", "query", "http", "s3")
_FUNC_DENY = {"getenv", "current_setting", "columns", "system", "shell", "load_extension", "install_extension",
              "write_csv", "write_parquet", "range_file"}


@dataclass
class Validation:
    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    is_aggregate: bool = False
    violations: list[tuple[str, str]] = field(default_factory=list)  # (refusal category, message): policy errors


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    try:
        return (node.sql_name() or "").lower()
    except Exception:
        return type(node).__name__.lower()


def _star_over_derived_only(star: exp.Star, cte_names: set[str]) -> bool:
    sel = star.find_ancestor(exp.Select)
    if sel is None:
        return False
    sources = []
    frm = sel.args.get("from") or sel.args.get("from_")
    if frm is not None:
        sources.append(frm.this)
    for j in sel.args.get("joins") or []:
        sources.append(j.this)
    if not sources:
        return False
    for src in sources:
        if isinstance(src, exp.Subquery):
            continue
        if isinstance(src, exp.Table) and isinstance(src.this, exp.Identifier) and not src.db \
                and (src.name or "").lower() in cte_names:
            continue
        return False
    return True


def _has_plain_agg(node: exp.Expression) -> bool:
    return any(a.find_ancestor(exp.Window) is None for a in node.find_all(exp.AggFunc))


def _select_sources(sel: exp.Select) -> list[exp.Expression]:
    out = []
    frm = sel.args.get("from") or sel.args.get("from_")
    if frm is not None:
        out.append(frm.this)
    out += [j.this for j in sel.args.get("joins") or []]
    return out


def _aggregate_only(node: exp.Expression, ctes: dict[str, exp.Expression], depth: int = 0) -> bool:
    """True when the query returns aggregates only: every SELECT groups, or has only aggregate projections, or
    reads only from aggregate CTEs / subqueries."""
    if depth > 8:
        return False
    if isinstance(node, exp.Subquery):
        return _aggregate_only(node.this, ctes, depth + 1)
    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        return _aggregate_only(node.left, ctes, depth + 1) and _aggregate_only(node.right, ctes, depth + 1)
    if not isinstance(node, exp.Select):
        return False
    if node.args.get("distinct") is not None and not node.args.get("group"):
        return False
    group = node.args.get("group")
    if group is not None and (group.expressions or group.args.get("all")):
        return True
    projs = node.expressions
    if projs and all(_has_plain_agg(p) or not any(True for _ in p.find_all(exp.Column)) for p in projs) \
            and any(_has_plain_agg(p) for p in projs):
        return True
    sources = _select_sources(node)
    if not sources:
        return False
    for src in sources:
        if isinstance(src, exp.Subquery):
            if not _aggregate_only(src, ctes, depth + 1):
                return False
        elif isinstance(src, exp.Table) and not src.db and (src.name or "").lower() in ctes:
            if not _aggregate_only(ctes[(src.name or "").lower()], ctes, depth + 1):
                return False
        else:
            return False
    return True


def _group_keys(sel: exp.Select) -> list[exp.Expression]:
    group = sel.args.get("group")
    if group is None:
        return []
    keys = []
    for g in group.expressions:
        if isinstance(g, exp.Literal) and g.is_int and 1 <= int(g.this) <= len(sel.expressions):
            keys.append(sel.expressions[int(g.this) - 1])
        else:
            keys.append(g)
    if group.args.get("all"):
        keys += [p for p in sel.expressions if not _has_plain_agg(p)]
    return keys


def validate_sql(sql: str, allowed_tables: set[str] | list[str], limit: int | None = None,
                 role=None) -> Validation:
    """Validate one statement. `role` is an insight.roles.Access (None = the generic Q&A blocklist only)."""
    limit = limit or config.DEFAULT_LIMIT
    allowed = {t.lower() for t in allowed_tables}
    violations: list[tuple[str, str]] = []
    if role is not None:
        from insight import roles as R
    text = (sql or "").strip().rstrip(";").strip()
    errors: list[str] = []
    if not text:
        return Validation(False, sql, ["empty SQL"])
    try:
        stmts = [s for s in sqlglot.parse(text, read="duckdb") if s is not None]
    except Exception as e:  # sqlglot.errors.ParseError and friends
        return Validation(False, sql, [f"SQL does not parse: {str(e).splitlines()[0][:300]}"])
    if len(stmts) != 1:
        return Validation(False, sql, [f"exactly one statement allowed, got {len(stmts)}"])
    root = stmts[0]
    if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return Validation(False, sql, [f"only SELECT queries are allowed (got {type(root).__name__})"])

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_CLASSES):
            errors.append(f"forbidden construct: {type(node).__name__}")
        if isinstance(node, exp.Func):
            name = _func_name(node)
            if name in _FUNC_DENY or name.startswith(_FUNC_DENY_PREFIX):
                errors.append(f"function not allowed: {name}")

    cte_names = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    tables: list[str] = []
    aliases: set[str] = set()
    for t in root.find_all(exp.Table):
        name = (t.name or "").lower()
        if not isinstance(t.this, exp.Identifier):
            errors.append("table functions are not allowed in FROM")
            continue
        if t.args.get("catalog") is not None:
            errors.append(f"catalog-qualified table not allowed: {t.sql()}")
        db = (t.db or "").lower()
        if db and db != "analytics":
            errors.append(f"schema '{db}' is not allowed; use the analytics views")
        if t.alias:
            aliases.add(t.alias.lower())
        if name in cte_names and not db:
            continue
        if name not in allowed:
            errors.append(f"table not allowed or unknown: {name}")
        elif role is not None and not role.table_allowed(name):
            msg = f"role '{role.role}' may not read table '{name}'"
            errors.append(f"{msg} (roles.yaml tables allow-list)")
            violations.append(("role_policy", f"{msg}. {R.rule_text(role, 'table')}"))
        else:
            tables.append(name)
            aliases.add(name)

    blocked = blocked_columns() if role is None else {c: v[1] for c, v in R.blocked_for(role.role).items()}
    blocked_cat = {} if role is None else {c: v[0] for c, v in R.blocked_for(role.role).items()}
    cols: list[str] = []
    for c in root.find_all(exp.Column):
        if isinstance(c.this, exp.Star):
            errors.append("SELECT t.* is not allowed: list the columns you need")
            continue
        name = (c.name or "").lower()
        cols.append(name)
        if name in blocked:
            if role is None:
                errors.append(f"column '{name}' is {blocked[name]} and cannot be queried")
            else:
                msg = f"column '{name}' is {blocked[name]}; role '{role.role}' may not query it"
                errors.append(msg)
                violations.append((blocked_cat[name], f"{msg}. {R.rule_text(role, blocked_cat[name])}"))
        elif not c.table and name in aliases and name not in cte_names:
            errors.append(f"whole-row reference '{name}' is not allowed")
    for s in root.find_all(exp.Star):
        parent = s.parent
        if isinstance(parent, (exp.Count, exp.AggFunc)) or (isinstance(parent, exp.Column)):
            continue
        if _star_over_derived_only(s, cte_names):
            continue  # SELECT * FROM <cte or subquery>: the inner query was validated column by column
        errors.append("SELECT * is not allowed on base tables: list the columns you need")
        break

    # quoted string literals that name blocked columns (e.g. struct_extract(x, 'first_name'))
    for lit in root.find_all(exp.Literal):
        if lit.is_string and str(lit.this).lower() in blocked and isinstance(lit.parent, exp.Func):
            errors.append(f"reference to '{lit.this}' is not allowed")

    is_agg = any(True for _ in root.find_all(exp.AggFunc)) or bool(root.args.get("group"))
    if role is not None and role.sql_aggregate_only and not errors:
        ctes_map = {c.alias_or_name.lower(): c.this for c in root.find_all(exp.CTE)}
        if not _aggregate_only(root, ctes_map):
            msg = f"role '{role.role}' is aggregate-only: the query returns per-row data"
            errors.append(msg)
            violations.append(("role_policy", f"{msg}. {R.rule_text(role, 'aggregate_only')}"))
        else:
            for sel in root.find_all(exp.Select):
                bad = sorted({c.name for k in _group_keys(sel) for c in k.find_all(exp.Column) if R.is_row_key(c.name)})
                if bad:
                    msg = f"role '{role.role}' is aggregate-only: grouping by identifier column(s) {bad} lists records"
                    errors.append(msg)
                    violations.append(("role_policy", f"{msg}. {R.rule_text(role, 'aggregate_only')}"))
                    break
    if errors:
        return Validation(False, sql, sorted(set(errors)), sorted(set(tables)), sorted(set(cols)), is_agg,
                          violations)

    out = text
    if isinstance(root, exp.Select) and root.args.get("limit") is None:
        out = f"{text}\nLIMIT {limit}"
    elif not isinstance(root, exp.Select) and root.args.get("limit") is None:
        out = f"{text}\nLIMIT {limit}"
    return Validation(True, out, [], sorted(set(tables)), sorted(set(cols)), is_agg)


_SQL_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    m = _SQL_FENCE.search(text or "")
    return (m.group(1) if m else text or "").strip()
