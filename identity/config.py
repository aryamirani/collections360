"""Paths, thresholds and the DuckDB connection used by the identity-resolution pipeline."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

import duckdb
import yaml

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "maple_data" / "maple_collections_release"
RAW_DATA = RAW / "data"
DATA = REPO / "data"
OUT = DATA / "identity"
TMP = DATA / "tmp" / "identity"

SNAPSHOT_DATE = date(2026, 9, 28)

# System names used in the crosswalk (the five source systems of the brief).
SYSTEMS = ["crm", "cards", "lending", "core", "collections"]


@lru_cache(maxsize=1)
def settings() -> dict:
    return yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())


def out_dir(sample: int | None = None) -> Path:
    """Full runs write to data/identity/, sample runs to data/identity/_sample_<N>/."""
    d = OUT if not sample else OUT / f"_sample_{sample}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw(name: str) -> str:
    """DuckDB reader expression for a raw release table, every column as text."""
    p = RAW_DATA / name
    if p.is_dir():
        return f"read_parquet({q(p / '*' / '*.parquet')}, hive_partitioning=true)"
    return f"read_csv({q(p)}, all_varchar=true, header=true)"


def connect(threads: int | None = None) -> duckdb.DuckDBPyConnection:
    TMP.mkdir(parents=True, exist_ok=True)
    s = settings()["duckdb"]
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{os.environ.get('ID_DUCKDB_MEMORY', s['memory_limit'])}'")
    con.execute(f"SET threads={threads or int(os.environ.get('ID_DUCKDB_THREADS', s['threads']))}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={q(TMP)}")
    return con


def q(path: Path) -> str:
    """Quote a path for a DuckDB string literal (the repo path contains an apostrophe)."""
    return "'" + path.as_posix().replace("'", "''") + "'"
