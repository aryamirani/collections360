"""Layer 3 paths, dates and the DuckDB connection used by every feature computation.

"Today" is the snapshot date 2026-09-28, never the wall clock. All history is read from the silver / gold / identity
Parquet written by Layer 1 (no shared .duckdb file).
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
IDENTITY = DATA / "identity"
RAW = REPO / "maple_data" / "maple_collections_release"
RAW_FILES = RAW / "files"
LABELS = RAW / "labels"

FEATURES_DIR = DATA / "features"
OFFLINE_DIR = FEATURES_DIR / "offline"
TRAINING_SET = OFFLINE_DIR / "training_set.parquet"
MANIFEST = OFFLINE_DIR / "feature_manifest.json"
SERVING_SET = OFFLINE_DIR / "serving_snapshot.parquet"
TEXT_INSIGHTS = FEATURES_DIR / "text_insights.parquet"
TEXT_EVAL = FEATURES_DIR / "text_eval.json"
ONLINE_DB = FEATURES_DIR / "online.sqlite"
TMP = DATA / "tmp" / "features"

FEATURE_LIST_YAML = REPO / "features" / "feature_list.yaml"

SNAPSHOT_DATE = date(2026, 9, 28)
LABEL_HORIZON_DAYS = 30
# Last case_open_date whose 30-day cure window is fully observed. Contact / payment data runs to 2026-09-27 (the
# snapshot day itself is partial), so a case opened on 2026-08-28 has its day-30 outcome on 2026-09-27.
LABEL_CUTOFF = SNAPSHOT_DATE - timedelta(days=LABEL_HORIZON_DAYS + 1)

# Time split on case_open_date (see docs/handoff/layer3_features.md, "Labels and splits").
# Before 2025 the history tables are thin (account snapshots start 2023-12, bureau history 2023-10, transactions and
# card statements are mostly 2025+), so those cases are kept but marked pre_window.
TRAIN_START = date(2025, 1, 1)
VALID_START = date(2026, 5, 1)
TEST_START = date(2026, 7, 1)

FEATURE_SET_VERSION = "fs-1.0.0"
OWNER = "Layer 3"

MEMORY_LIMIT = os.environ.get("L3_DUCKDB_MEMORY", "2.5GB")
THREADS = int(os.environ.get("L3_DUCKDB_THREADS", "3"))


def set_output_root(root: Path) -> None:
    """Point every Layer 3 output at another folder (dev `--sample` builds go to data/features/sample/)."""
    global FEATURES_DIR, OFFLINE_DIR, TRAINING_SET, MANIFEST, SERVING_SET, TEXT_INSIGHTS, TEXT_EVAL, ONLINE_DB
    FEATURES_DIR = Path(root)
    OFFLINE_DIR = FEATURES_DIR / "offline"
    TRAINING_SET = OFFLINE_DIR / "training_set.parquet"
    MANIFEST = OFFLINE_DIR / "feature_manifest.json"
    SERVING_SET = OFFLINE_DIR / "serving_snapshot.parquet"
    TEXT_INSIGHTS = FEATURES_DIR / "text_insights.parquet"
    TEXT_EVAL = FEATURES_DIR / "text_eval.json"
    ONLINE_DB = FEATURES_DIR / "online.sqlite"


def sql_str(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def connect() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the 8 GB-laptop limits (<= 2.5 GB, <= 3 threads, spill to data/tmp/features)."""
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={sql_str(TMP.as_posix())}")
    return con


def data_available() -> bool:
    """True when the Layer 1 Parquet needed to compute features is on disk (CI has no data)."""
    need = [SILVER / "collections_cases.parquet", GOLD / "case_360.parquet", GOLD / "contact_events.parquet",
            IDENTITY / "account_crosswalk.parquet", IDENTITY / "identity_crosswalk.parquet"]
    return all(p.exists() for p in need)
