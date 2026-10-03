"""Per-role DuckDB secure views over Parquet, generated from column tags + roles.yaml.

    from governance.views import role_connection, view_sql

    # one connection per role, every known table exposed as a masked/filtered view with the table's name
    con = role_connection("agent", scope={"agent_id": "AG-1187"})
    con.sql("select * from c360_customer limit 5")

    # or just the SQL for one table / Parquet path
    print(view_sql("customers", "data/silver/customers.parquet", "analyst"))

Policy (governance/roles.yaml): Direct PII is masked (agents, leads, supervisors) or dropped (analysts,
model_risk); Protected attributes and proxies are dropped for every role except model_risk (aggregate fairness
tests only); agents see only their own queue, team leads their own team.

Run `uv run python -m governance.views --role agent --table customers --source data/silver/customers.parquet`
to print the generated SQL.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import duckdb
import yaml

from governance.tags import lookup

REPO = Path(__file__).resolve().parents[1]
ROLES_PATH = REPO / "governance" / "roles.yaml"
DATA_DIR = REPO / "data"
RAW_DIR = REPO / "maple_data" / "maple_collections_release" / "data"

DUCKDB_MEMORY_LIMIT = "2GB"
DUCKDB_THREADS = 4

ROLES = ("agent", "team_lead", "supervisor", "analyst", "strategy_analyst", "model_risk", "data_steward")


@lru_cache(maxsize=2)
def load_roles(path: str | None = None) -> dict:
    return yaml.safe_load(Path(path or ROLES_PATH).read_text())


def role_policy(role: str) -> dict:
    roles = load_roles()["roles"]
    if role not in roles:
        raise KeyError(f"unknown role {role!r}; expected one of {sorted(roles)}")
    pol = dict(roles[role])
    pol.setdefault("min_group_size", load_roles().get("defaults", {}).get("min_group_size", 10))
    pol["name"] = role
    return pol


# --------------------------------------------------------------------------------------------- columns


def column_action(role: str, table: str, column: str) -> str:
    """'show' | 'mask' | 'drop' for one column under a role."""
    pol = role_policy(role)
    e = lookup(table, column)
    if column in pol.get("allow_columns", []) and e.get("tag") != "Protected attribute":
        return "show"
    action = pol["columns"].get(e.get("tag", "none"), "show")
    if e.get("proxy") and pol.get("proxy", "drop") == "drop":
        action = "drop"
    if action == "mask" and e.get("tag") != "Direct PII":
        action = "drop"  # only Direct PII has a masking rule
    return action


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def qliteral(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def mask_kind(column: str) -> str:
    for rule in load_roles().get("masking", []):
        if re.search(rule["pattern"], column, re.IGNORECASE):
            return rule["kind"]
    return "redact"


def mask_expr(column: str, kind: str | None = None) -> str:
    """SQL expression masking `column` (returns VARCHAR, NULL stays NULL)."""
    x = f"CAST({qident(column)} AS VARCHAR)"
    kind = kind or mask_kind(column)
    if kind == "phone_last4":
        body = f"'***-***-' || right(regexp_replace({x}, '[^0-9]', '', 'g'), 4)"
    elif kind == "email_domain":
        body = f"left({x}, 1) || '***@' || split_part({x}, '@', 2)"
    elif kind == "initials":
        body = f"regexp_replace({x}, '([A-Za-zÀ-ÿ])[A-Za-zÀ-ÿ''-]*', '\\1.', 'g')"
    elif kind == "redact_digits":
        body = f"regexp_replace({x}, '[0-9]', '*', 'g')"
    elif kind == "redact_text":
        email = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        phone = r"\+?1?[ (.-]*[0-9]{3}[ ).-]*[0-9]{3}[ .-]*[0-9]{4}"
        body = (
            f"regexp_replace(regexp_replace(regexp_replace({x}, '{email}', '[EMAIL]', 'g'), "
            f"'{phone}', '[PHONE]', 'g'), '[0-9]{{6,}}', '[NUMBER]', 'g')"
        )
    else:
        body = "'[masked]'"
    return f"CASE WHEN {qident(column)} IS NULL THEN NULL ELSE {body} END"


# --------------------------------------------------------------------------------------------- sources


def source_expr(source: str) -> str:
    """Parquet file / directory / glob or CSV path -> DuckDB table expression; anything else is a relation name."""
    s = str(source)
    p = Path(s)
    looks_like_path = "/" in s or s.endswith((".parquet", ".csv")) or "*" in s
    if not looks_like_path:
        return s
    if p.is_dir():
        return f"read_parquet({qliteral(str(p / '**' / '*.parquet'))}, hive_partitioning = true, union_by_name = true)"
    if s.endswith(".csv"):
        return f"read_csv({qliteral(s)}, header = true, nullstr = '', all_varchar = true)"
    return f"read_parquet({qliteral(s)}, union_by_name = true)"


def describe(con: duckdb.DuckDBPyConnection, source: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source_expr(source)}").fetchall()]


# --------------------------------------------------------------------------------------------- rows


def _row_filter(role: str, table: str, columns: list[str], scope: dict | None, cases_source: str | None) -> str | None:
    pol = role_policy(role)
    scope_name = pol.get("row_scope", "all")
    spec = load_roles().get("row_scopes", {}).get(scope_name) or {}
    if not spec or not spec.get("filters"):
        return None
    scope = scope or {}
    missing = [p for p in spec.get("params", []) if not scope.get(p)]
    params = {k: qliteral(v) for k, v in scope.items()}
    params["cases"] = source_expr(cases_source) if cases_source else "collections_cases"
    for f in spec["filters"]:
        if f["column"] in columns:
            return "FALSE" if missing else f["sql"].format(**params)  # no identity -> no rows (fail closed)
    if spec.get("otherwise", "deny_if_pii") == "deny_if_pii":
        has_pii = any(lookup(table, c).get("tag") in ("Direct PII", "Quasi-identifier") for c in columns)
        return "FALSE" if has_pii else None
    return "FALSE"


# --------------------------------------------------------------------------------------------- views


def table_allowed(role: str, table: str) -> bool:
    allowed = role_policy(role).get("tables", "*")
    return allowed == "*" or table in allowed


def view_sql(
    table: str,
    source: str,
    role: str,
    *,
    columns: Iterable[str] | None = None,
    scope: dict | None = None,
    cases_source: str | None = None,
    view_name: str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> str:
    """CREATE OR REPLACE VIEW statement exposing `source` as `view_name` (default: table) for `role`.

    table         logical table name used for tag lookup (customers, collections_cases, c360_customer, ...)
    source        Parquet file/dir/glob, CSV path, or an existing relation name
    columns       physical columns of the source (described from the source when omitted)
    scope         {'agent_id': ...} for agents, {'team_id': ...} for team leads
    cases_source  source of collections_cases / case_360, used by own_queue / own_team row filters
    """
    if not table_allowed(role, table):
        raise PermissionError(f"role {role!r} may not read table {table!r}")
    if columns is None:
        own = con is None
        con = con or _new_connection()
        try:
            columns = describe(con, source)
        finally:
            if own:
                con.close()
    columns = list(columns)
    select = []
    for c in columns:
        action = column_action(role, table, c)
        if action == "show":
            select.append(qident(c))
        elif action == "mask":
            select.append(f"{mask_expr(c)} AS {qident(c)}")
    if not select:
        select = ["NULL AS no_visible_columns"]
    where = _row_filter(role, table, columns, scope, cases_source)
    name = view_name or table
    sql = f"CREATE OR REPLACE VIEW {qident(name)} AS\nSELECT\n  " + ",\n  ".join(select)
    sql += f"\nFROM {source_expr(source)}"
    if where:
        sql += f"\nWHERE {where}"
    return sql


def visible_columns(role: str, table: str, columns: Iterable[str]) -> dict[str, str]:
    """{column: show|mask} for the columns a role can see (drops omitted)."""
    out = {}
    for c in columns:
        a = column_action(role, table, c)
        if a != "drop":
            out[c] = a
    return out


def _new_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET threads = {DUCKDB_THREADS}")
    con.execute("SET enable_progress_bar = false")
    return con


def discover_sources(data_dir: Path | str = DATA_DIR, include_raw: bool = False) -> dict[str, str]:
    """{table: parquet path} from data/gold and data/silver (gold wins). Optionally fall back to raw CSV/Parquet."""
    data_dir = Path(data_dir)
    found: dict[str, str] = {}
    if include_raw and RAW_DIR.exists():
        for p in sorted(RAW_DIR.iterdir()):
            if p.suffix == ".csv":
                found[p.stem] = str(p)
            elif p.is_dir():
                found[p.name] = str(p)
    for layer in ("silver", "identity", "gold"):
        d = data_dir / layer
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix == ".parquet" or (p.is_dir() and any(p.rglob("*.parquet"))):
                found[p.stem if p.suffix else p.name] = str(p)
    return found


def create_role_views(
    con: duckdb.DuckDBPyConnection,
    role: str,
    sources: dict[str, str],
    scope: dict | None = None,
) -> dict[str, str]:
    """Create one view per allowed table on `con`. Returns {table: sql}. Tables the role cannot read are skipped."""
    cases_source = sources.get("case_360") or sources.get("collections_cases")
    created = {}
    for table, src in sources.items():
        if not table_allowed(role, table):
            continue
        sql = view_sql(table, src, role, scope=scope, cases_source=cases_source, con=con)
        con.execute(sql)
        created[table] = sql
    return created


def role_connection(
    role: str,
    sources: dict[str, str] | None = None,
    scope: dict | None = None,
    include_raw: bool = False,
) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection (memory_limit 2GB, 4 threads) with the role's secure views."""
    con = _new_connection()
    create_role_views(con, role, sources if sources is not None else discover_sources(include_raw=include_raw), scope)
    return con


def main() -> None:
    ap = argparse.ArgumentParser(description="Print per-role secure-view SQL")
    ap.add_argument("--role", required=True, choices=ROLES)
    ap.add_argument("--table", required=True)
    ap.add_argument("--source", required=True, help="Parquet file/dir or CSV path")
    ap.add_argument("--agent-id")
    ap.add_argument("--team-id")
    ap.add_argument("--cases-source")
    a = ap.parse_args()
    scope = {k: v for k, v in {"agent_id": a.agent_id, "team_id": a.team_id}.items() if v}
    print(view_sql(a.table, a.source, a.role, scope=scope, cases_source=a.cases_source))


if __name__ == "__main__":
    main()
