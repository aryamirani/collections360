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


def validate_sql(sql: str, allowed_tables: set[str] | list[str], limit: int | None = None) -> Validation:
    limit = limit or config.DEFAULT_LIMIT
    allowed = {t.lower() for t in allowed_tables}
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
        else:
            tables.append(name)
            aliases.add(name)

    blocked = blocked_columns()
    cols: list[str] = []
    for c in root.find_all(exp.Column):
        if isinstance(c.this, exp.Star):
            errors.append("SELECT t.* is not allowed: list the columns you need")
            continue
        name = (c.name or "").lower()
        cols.append(name)
        if name in blocked:
            errors.append(f"column '{name}' is {blocked[name]} and cannot be queried")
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
    if errors:
        return Validation(False, sql, sorted(set(errors)), sorted(set(tables)), sorted(set(cols)), is_agg)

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
