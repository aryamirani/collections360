"""DuckDB catalog for Layer 2: one view per source table, with the known traps fixed.

`connect()` returns an in-memory DuckDB connection whose default schema is `analytics`.
That schema holds one view per release table, under the release table name, so
reference-style SQL (`SELECT ... FROM promises_to_pay`) runs unchanged.

Each view reads, in order of preference (see `config.SOURCE_MODE`):
  1. Layer 1 silver Parquet  `data/silver/<table>.parquet` (file or directory)
  2. our typed Parquet cache `data/cache/insight/<table>.parquet` (built from the raw CSV)
  3. the raw release files   CSV read as text, `""`/empty = null, `NA` kept as a value,
                             then TRY_CAST to the types in schema.json; Parquet read with
                             hive partitioning.

Trap fixes baked into the views (original values stay available):
  * contact_history.channel   = coalesce(channel_v2, channel)   (raw value in channel_raw)
  * contact_history.channel_v2 = same unified value
  * account_monthly_snapshot.month_end = DATE parsed from %Y-%m-%d, %d/%m/%Y, %Y%m%d (the reference
    treatment; mm/dd/yyyy rows stay NULL), month_end_any also parses %m/%d/%Y;
    month_end_date stays text so reference SQL that parses it still works
  * <bucket>_derived columns recompute delinquency buckets from DPD
    (collections_cases.current_bucket_derived, card/loan/snapshot dpd_bucket_derived,
    deposit_accounts.overdraft_dpd_bucket_derived)
  * collections_cases.is_open = (outcome IS NULL)

Run `uv run python -m insight.catalog --build-cache` once to build the Parquet cache
(much faster than re-parsing the 1.6 GB contact_history CSV on every query).
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import duckdb

from insight import config

EXCLUDED_TABLES = {"benchmark_questions"}  # never queryable from Q&A

# CSVs with newlines inside quoted fields: DuckDB's parallel CSV reader cannot read them.
SERIAL_CSV = {"agent_notes"}

TYPE_MAP = {
    "string": "VARCHAR",
    "enum": "VARCHAR",
    "int": "BIGINT",
    "integer": "BIGINT",
    "float": "DOUBLE",
    "double": "DOUBLE",
    "number": "DOUBLE",
    "date": "DATE",
    "timestamp": "TIMESTAMP",
    "bool": "BOOLEAN",
    "boolean": "BOOLEAN",
}

BUCKET_MACRO = """
CREATE OR REPLACE MACRO dpd_to_bucket(d) AS
  CASE WHEN d IS NULL THEN NULL
       WHEN d <= 0 THEN 'current'
       WHEN d <= 30 THEN '1-30'
       WHEN d <= 60 THEN '31-60'
       WHEN d <= 90 THEN '61-90'
       WHEN d <= 120 THEN '91-120'
       WHEN d <= 150 THEN '121-150'
       WHEN d <= 180 THEN '151-180'
       ELSE '180+' END
"""

# month_end: the three formats the reference treatment parses (ISO, dd/mm/yyyy, yyyymmdd). Rows keyed
# mm/dd/yyyy (~3% of rows) stay NULL there, exactly as in the organisers' reference SQL; month_end_any
# also parses them (all values are month-ends, so day > 12 makes the format unambiguous).
MONTH_END_PARSE = (
    "coalesce(try_strptime(CAST({c} AS VARCHAR), '%Y-%m-%d'), try_strptime(CAST({c} AS VARCHAR), '%d/%m/%Y'), "
    "try_strptime(CAST({c} AS VARCHAR), '%Y%m%d'))::DATE"
)
MONTH_END_ANY_PARSE = (
    "coalesce(try_strptime(CAST({c} AS VARCHAR), '%Y-%m-%d'), try_strptime(CAST({c} AS VARCHAR), '%d/%m/%Y'), "
    "try_strptime(CAST({c} AS VARCHAR), '%Y%m%d'), try_strptime(CAST({c} AS VARCHAR), '%m/%d/%Y'))::DATE"
)

# (table, dpd column, bucket column) -> adds <bucket column>_derived
DERIVED_BUCKETS = [
    ("collections_cases", "current_dpd", "current_bucket"),
    ("card_accounts", "dpd", "dpd_bucket"),
    ("loan_accounts", "dpd", "dpd_bucket"),
    ("account_monthly_snapshot", "dpd", "dpd_bucket"),
    ("deposit_accounts", "overdraft_dpd", "overdraft_dpd_bucket"),
]


# Layer 1 identity outputs, exposed as analytics views only to roles whose roles.yaml `tables` list names them
# (data_steward). Value columns that hold or copy identifiers (names, DOB, phone, address, free-text evidence)
# are left out of the views, so they cannot be queried even by mistake.
IDENTITY_TABLES = ("identity_crosswalk", "account_crosswalk", "golden_summary", "match_pairs", "steward_queue",
                   "steward_decisions")
_IDENTITY_HIDE = re.compile(
    r"^(name|dob|phone|postal|email|street|address|employer)_[lr]$|(^|_)(name_raw|dob_raw|phone_raw|e164)($|_)|"
    r"given_name|family_name|^evidence$|^llm_note$|^what_differs$|^note$|^reviewer$", re.IGNORECASE)


def sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(config.SCHEMA_JSON.read_text())


def table_names() -> list[str]:
    return [t for t in load_schema() if t not in EXCLUDED_TABLES]


def column_types(table: str) -> dict[str, str]:
    out = {}
    for c in load_schema()[table]["columns"]:
        if "." in c["name"]:  # nested JSON fields (call_transcripts turns) are not CSV columns
            continue
        t = c.get("physical_type") or TYPE_MAP.get(str(c.get("type", "string")).lower(), "VARCHAR")
        out[c["name"]] = t
    return out


def is_parquet(table: str) -> bool:
    return load_schema()[table]["format"].lower().startswith("parquet")


def raw_path(table: str) -> Path:
    return config.RAW / load_schema()[table]["path"]


def silver_path(table: str) -> Path | None:
    for p in (config.SILVER / f"{table}.parquet", config.SILVER / table):
        if p.is_file():
            return p
        if p.is_dir() and any(p.rglob("*.parquet")):
            return p
    return None


def cache_path(table: str) -> Path:
    return config.CACHE / f"{table}.parquet"


def _parquet_expr(p: Path) -> str:
    if p.is_dir():
        return f"read_parquet({sql_str((p / '**' / '*.parquet').as_posix())}, hive_partitioning=true, union_by_name=true)"
    return f"read_parquet({sql_str(p.as_posix())})"


def raw_csv_reader(table: str, parallel: bool | None = None) -> str:
    if parallel is None:
        parallel = table not in SERIAL_CSV
    cols = column_types(table)
    columns = "{" + ", ".join(f"{sql_str(c)}: 'VARCHAR'" for c in cols) + "}"
    return (
        f"read_csv({sql_str(raw_path(table).as_posix())}, header=true, delim=',', quote='\"', escape='\"', "
        f"columns={columns}, nullstr='', strict_mode=false, parallel={'true' if parallel else 'false'})"
    )


def typed_raw_select(table: str, parallel: bool | None = None) -> str:
    """SELECT over the raw source with schema.json types applied (CSV) or partition column dropped (Parquet)."""
    if is_parquet(table):
        glob = (raw_path(table) / "*" / "*.parquet").as_posix()
        return f"SELECT * EXCLUDE (year) FROM read_parquet({sql_str(glob)}, hive_partitioning=true)"
    parts = []
    for c, t in column_types(table).items():
        col = qident(c)
        if t == "VARCHAR":
            parts.append(f"NULLIF({col}, '') AS {col}")
        else:
            parts.append(f"TRY_CAST(NULLIF(trim({col}), '') AS {t}) AS {col}")
    return f"SELECT {', '.join(parts)} FROM {raw_csv_reader(table, parallel)}"


def cache_is_fresh(table: str) -> bool:
    cp = cache_path(table)
    if not cp.exists():
        return False
    rp = raw_path(table)
    return (not rp.exists()) or cp.stat().st_mtime >= rp.stat().st_mtime


def resolve_source(table: str, mode: str | None = None) -> tuple[str, str]:
    """Return (kind, SELECT sql) for the base data of `table`.

    mode: auto (silver > cache > raw), silver (same order), raw (cache > raw), csv (raw files only).
    """
    mode = (mode or config.SOURCE_MODE).lower()
    if mode in ("auto", "silver"):
        sp = silver_path(table)
        if sp is not None:
            return "silver", f"SELECT * FROM {_parquet_expr(sp)}"
        if mode == "silver":
            pass  # fall through to raw for tables silver does not have
    if mode != "csv" and not is_parquet(table) and cache_is_fresh(table):
        return "cache", f"SELECT * FROM {_parquet_expr(cache_path(table))}"
    return "raw", typed_raw_select(table)


def _enriched_select(table: str, cols: list[str]) -> str:
    """Analytics view on top of src.<table>: trap fixes + derived columns, originals kept."""
    present = set(cols)
    replace: list[str] = []
    extra: list[str] = []
    src = f"src.{qident(table)}"

    if table == "contact_history":
        if "channel" in present and "channel_v2" in present:
            replace += ["coalesce(channel_v2, channel) AS channel", "coalesce(channel_v2, channel) AS channel_v2"]
            if "channel_raw" not in present:
                extra.append("channel AS channel_raw")
        elif "channel_v2" in present:
            extra.append("channel_v2 AS channel")
        elif "channel" in present:
            extra.append("channel AS channel_v2")

    if table == "account_monthly_snapshot" and "month_end_date" in present:
        if "month_end" not in present:
            extra.append(MONTH_END_PARSE.format(c="month_end_date") + " AS month_end")
        if "month_end_any" not in present:
            extra.append(MONTH_END_ANY_PARSE.format(c="month_end_date") + " AS month_end_any")

    if table == "collections_cases" and "outcome" in present and "is_open" not in present:
        extra.append("(outcome IS NULL) AS is_open")

    for t, dpd_col, bucket_col in DERIVED_BUCKETS:
        if t == table and dpd_col in present and f"{bucket_col}_derived" not in present:
            extra.append(f"dpd_to_bucket({dpd_col}) AS {bucket_col}_derived")

    star = "*"
    if replace:
        star += " REPLACE (" + ", ".join(replace) + ")"
    sel = ", ".join([star] + extra)
    return f"SELECT {sel} FROM {src}"


class Catalog:
    """Holds one DuckDB database with src.* and analytics.* views. Thread-safe via cursors."""

    def __init__(self, mode: str | None = None, memory_limit: str | None = None):
        self.mode = (mode or config.SOURCE_MODE).lower()
        config.TMP.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(":memory:")
        self.con.execute(f"SET memory_limit='{memory_limit or config.DUCKDB_MEMORY}'")
        self.con.execute(f"SET threads={config.DUCKDB_THREADS}")
        self.con.execute("SET preserve_insertion_order=false")
        self.con.execute(f"SET temp_directory={sql_str(config.TMP.as_posix())}")
        self.con.execute("CREATE SCHEMA IF NOT EXISTS src")
        self.con.execute("CREATE SCHEMA IF NOT EXISTS analytics")
        self.con.execute(BUCKET_MACRO)
        self.sources: dict[str, str] = {}
        self.columns: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        for t in table_names():
            self._create(t)
        self.identity: dict[str, list[str]] = {}
        self._register_identity()
        self.con.execute("SET schema='analytics'")
        self.con.execute("SET search_path='analytics,main'")

    def _create(self, table: str) -> None:
        kind, select = resolve_source(table, self.mode)
        if kind == "silver":
            try:
                self.con.execute(f"CREATE OR REPLACE VIEW src.{qident(table)} AS {select}")
            except duckdb.Error:
                kind, select = resolve_source(table, "raw")
                self.con.execute(f"CREATE OR REPLACE VIEW src.{qident(table)} AS {select}")
        else:
            self.con.execute(f"CREATE OR REPLACE VIEW src.{qident(table)} AS {select}")
        cols = [r[0] for r in self.con.execute(f"DESCRIBE src.{qident(table)}").fetchall()]
        # silver may store month_end_date as DATE: keep it text for reference SQL, add month_end
        if table == "account_monthly_snapshot":
            typ = dict(self.con.execute(f"SELECT column_name, column_type FROM (DESCRIBE src.{qident(table)})").fetchall())
            if typ.get("month_end_date", "VARCHAR") != "VARCHAR":
                inner = (
                    f"SELECT * REPLACE (CAST(strftime(month_end_date, '%Y-%m-%d') AS VARCHAR) AS month_end_date), "
                    f"CAST(month_end_date AS DATE) AS month_end FROM ({select})"
                )
                self.con.execute(f"CREATE OR REPLACE VIEW src.{qident(table)} AS {inner}")
                cols = [r[0] for r in self.con.execute(f"DESCRIBE src.{qident(table)}").fetchall()]
        self.con.execute(f"CREATE OR REPLACE VIEW analytics.{qident(table)} AS {_enriched_select(table, cols)}")
        self.columns[table] = [r[0] for r in self.con.execute(f"DESCRIBE analytics.{qident(table)}").fetchall()]
        self.sources[table] = kind

    def _register_identity(self) -> None:
        for t in IDENTITY_TABLES:
            p = config.DATA / "identity" / f"{t}.parquet"
            if not p.exists():
                continue
            try:
                cols = [r[0] for r in self.con.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_str(p.as_posix())})"
                                                       ).fetchall()]
                keep = [c for c in cols if not _IDENTITY_HIDE.search(c)]
                self.con.execute(f"CREATE OR REPLACE VIEW analytics.{qident(t)} AS SELECT "
                                 + ", ".join(qident(c) for c in keep)
                                 + f" FROM read_parquet({sql_str(p.as_posix())})")
                self.identity[t] = keep
            except duckdb.Error:  # the identity build may be rewriting the file: skip the table
                continue

    def cursor(self) -> duckdb.DuckDBPyConnection:
        cur = self.con.cursor()
        cur.execute("SET schema='analytics'")
        cur.execute("SET search_path='analytics,main'")
        return cur

    def query(self, sql: str, timeout_s: float | None = None, max_rows: int | None = None):
        """Run a read-only query with a wall-clock timeout. Returns (columns, rows, elapsed_s)."""
        timeout_s = timeout_s or config.QUERY_TIMEOUT_S
        cur = self.cursor()
        timer = threading.Timer(timeout_s, cur.interrupt)
        t0 = time.time()
        timer.start()
        try:
            res = cur.execute(sql)
            cols = [d[0] for d in res.description] if res.description else []
            rows = res.fetchmany(max_rows) if max_rows else res.fetchall()
        except duckdb.InterruptException as e:
            raise TimeoutError(f"query exceeded {timeout_s:.0f}s and was cancelled") from e
        finally:
            timer.cancel()
            cur.close()
        return cols, rows, time.time() - t0

    def freshness(self) -> dict:
        kinds = sorted(set(self.sources.values()))
        return {"snapshot_date": config.SNAPSHOT_ISO, "source": "+".join(kinds), "tables": dict(self.sources)}


_CATALOG: Catalog | None = None
_CATALOG_LOCK = threading.Lock()


def get_catalog(mode: str | None = None) -> Catalog:
    global _CATALOG
    with _CATALOG_LOCK:
        if _CATALOG is None or (mode and mode.lower() != _CATALOG.mode):
            _CATALOG = Catalog(mode)
        return _CATALOG


_DQ_CATALOG: Catalog | None = None


def identity_tables(access) -> list[str]:
    """Identity views the role may query: only roles whose `tables` allow-list names them (data_steward)."""
    if access is None or access.tables == "*":
        return []
    return [t for t in get_catalog().identity if access.table_allowed(t)]


def get_dq_catalog() -> Catalog | None:
    """Second catalog over Layer 1 silver (DQ-corrected: quarantined duplicates removed, every
    month-end format parsed). None when silver is missing or is already the primary source."""
    global _DQ_CATALOG
    if config.SOURCE_MODE in ("silver", "auto") or silver_path("contact_history") is None:
        return None
    with _CATALOG_LOCK:
        if _DQ_CATALOG is None:
            _DQ_CATALOG = Catalog("silver", memory_limit="1GB")
        return _DQ_CATALOG


def connect(mode: str | None = None) -> duckdb.DuckDBPyConnection:
    """A cursor on the shared catalog (default schema `analytics`)."""
    return get_catalog(mode).cursor()


def build_cache(tables: list[str] | None = None, force: bool = False) -> None:
    """Write typed Parquet copies of the raw CSV tables to data/cache/insight/."""
    config.CACHE.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{config.DUCKDB_MEMORY}'")
    con.execute(f"SET threads={config.DUCKDB_THREADS}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={sql_str(config.TMP.as_posix())}")
    todo = tables or [t for t in table_names() if not is_parquet(t)]
    for t in todo:
        if is_parquet(t):
            continue
        if cache_is_fresh(t) and not force:
            print(f"[cache] {t}: fresh, skipped", flush=True)
            continue
        out = cache_path(t)
        tmp = out.with_suffix(".parquet.tmp")
        t0 = time.time()
        try:
            con.execute(f"COPY ({typed_raw_select(t)}) TO {sql_str(tmp.as_posix())} (FORMAT parquet, COMPRESSION zstd)")
        except duckdb.NotImplementedException:
            con.execute(
                f"COPY ({typed_raw_select(t, parallel=False)}) TO {sql_str(tmp.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
            )
        tmp.replace(out)
        n = con.execute(f"SELECT count(*) FROM read_parquet({sql_str(out.as_posix())})").fetchone()[0]
        print(f"[cache] {t}: {n:,} rows in {time.time() - t0:.1f}s -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Layer 2 DuckDB catalog utilities")
    ap.add_argument("--build-cache", action="store_true", help="build typed Parquet cache of raw CSV tables")
    ap.add_argument("--tables", nargs="*", help="limit to these tables")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--describe", action="store_true", help="print view sources and column counts")
    args = ap.parse_args()
    if args.build_cache:
        build_cache(args.tables, force=args.force)
    if args.describe or not args.build_cache:
        cat = get_catalog()
        for t in table_names():
            print(f"{t:28s} {cat.sources[t]:7s} {len(cat.columns[t])} cols")


if __name__ == "__main__":
    main()
