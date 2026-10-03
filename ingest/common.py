"""Shared paths and DuckDB connection settings for Layer 1 (bronze, profiling, DQ).

Every DuckDB connection in this layer goes through `connect()` so that the
memory/thread limits agreed for the shared 8 GB dev machine are always applied.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "maple_data" / "maple_collections_release"
RAW_DATA = RAW / "data"
SCHEMA_JSON = RAW / "schema" / "schema.json"

DATA = REPO / "data"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
QUARANTINE = DATA / "quarantine"
GOLD = DATA / "gold"
DQ_DIR = DATA / "dq"
TMP = DATA / "tmp"

# Business "today". Never use the wall clock for as-of logic.
SNAPSHOT_DATE = date(2026, 9, 28)

# Bronze metadata columns. Prefixed with "_" because several source tables already
# carry their own batch_id / extract_ts / record_hash columns.
META_COLS = ["_ingest_batch_id", "_record_hash", "_extract_ts", "_source_file", "_source_row"]

MEMORY_LIMIT = os.environ.get("L1_DUCKDB_MEMORY", "2.5GB")
THREADS = int(os.environ.get("L1_DUCKDB_THREADS", "3"))


def connect(database: str = ":memory:", read_only: bool = False) -> duckdb.DuckDBPyConnection:
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database, read_only=read_only)
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={sql_str(TMP.as_posix())}")
    return con


def load_schema() -> dict:
    return json.loads(SCHEMA_JSON.read_text())


def table_names() -> list[str]:
    return list(load_schema().keys())


def is_parquet(table: str) -> bool:
    return load_schema()[table]["format"].startswith("parquet")


def sql_str(s: str) -> str:
    """Quote a Python string as a SQL string literal (handles the apostrophe in the repo path)."""
    return "'" + s.replace("'", "''") + "'"


def raw_source(table: str, parallel: bool = True) -> str:
    """SQL table expression for the raw source, with all CSV columns read as VARCHAR."""
    meta = load_schema()[table]
    path = RAW / meta["path"]
    if meta["format"] == "csv":
        return (
            f"read_csv({sql_str(path.as_posix())}, header=true, all_varchar=true, "
            f"nullstr='', quote='\"', escape='\"', strict_mode=false, parallel={str(parallel).lower()})"
        )
    glob = (path / "*" / "*.parquet").as_posix()
    return f"read_parquet({sql_str(glob)}, hive_partitioning=true, filename=true)"


def bronze_glob(table: str) -> str:
    return (BRONZE / table / "**" / "*.parquet").as_posix()


def bronze_source(table: str) -> str:
    return f"read_parquet({sql_str(bronze_glob(table))}, hive_partitioning=true, union_by_name=true)"


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
