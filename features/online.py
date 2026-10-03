"""Online store: the latest feature vector of every OPEN case at the snapshot date, in SQLite.

    from features.online import get_online_features
    get_online_features("CS-2026-629664")   # -> {"case_id": ..., "as_of_date": "2026-09-28", "feature_snapshot_id": ...,
                                             #     "entry_dpd": 1.0, ...}   ({} for an unknown / closed case)

The values are computed by `features.definitions.compute_features` -- the same function that builds the training set
-- over a serving spine (open cases, as_of_date = 2026-09-28). tests/test_features_parity.py proves it.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import urllib.parse
from datetime import date

import pandas as pd

from features import config
from features import offline, spine
from features.config import sql_str
from features import definitions as d

TABLE = "online_features"
_local = threading.local()


def materialise(as_of: date = config.SNAPSHOT_DATE, sample: int | None = None, verbose: bool = True) -> dict:
    """Serving spine -> registry -> data/features/offline/serving_snapshot.parquet + data/features/online.sqlite."""
    t0 = time.time()
    con = offline._open()
    n = spine.serving_spine(con, as_of=as_of, sample=sample)
    if verbose:
        print(f"[online] serving spine: {n:,} open cases at {as_of}")
    timings = d.compute_features(con, verbose=verbose)
    df = con.execute("SELECT * FROM features ORDER BY case_id").df()
    snap_id = offline.feature_snapshot_id(as_of)
    df.insert(3, "feature_snapshot_id", snap_id)
    config.OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    con.register("_df", df)
    con.execute(f"COPY (SELECT * FROM _df) TO {sql_str(config.SERVING_SET.as_posix())} (FORMAT PARQUET)")
    con.close()
    _write_sqlite(df, snap_id, as_of)
    secs = round(time.time() - t0, 1)
    if verbose:
        print(f"[online] wrote {len(df):,} rows to {config.ONLINE_DB} in {secs}s")
    return {"rows": len(df), "seconds": secs, "view_seconds": timings, "feature_snapshot_id": snap_id}


def _sqlite_type(dtype: str) -> str:
    return "TEXT" if dtype == "VARCHAR" else "REAL"


def _write_sqlite(df: pd.DataFrame, snap_id: str, as_of: date) -> None:
    tmp = config.ONLINE_DB.with_suffix(".tmp.sqlite")
    tmp.unlink(missing_ok=True)
    feats = d.all_features()
    db = sqlite3.connect(tmp)
    cols = ["case_id TEXT PRIMARY KEY", "as_of_date TEXT", "golden_customer_id TEXT", "feature_snapshot_id TEXT"]
    cols += [f'"{f.name}" {_sqlite_type(f.dtype)}' for _, f in feats]
    db.execute(f"CREATE TABLE {TABLE} ({', '.join(cols)})")
    names = ["case_id", "as_of_date", "golden_customer_id", "feature_snapshot_id"] + [f.name for _, f in feats]
    out = df[names].copy()
    out["as_of_date"] = out["as_of_date"].astype(str).str[:10]
    out = out.astype(object).where(pd.notna(out), None)
    db.executemany(f"INSERT INTO {TABLE} VALUES ({', '.join('?' * len(names))})", out.itertuples(index=False))
    db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    db.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("feature_snapshot_id", snap_id), ("as_of_date", as_of.isoformat()),
        ("feature_set_version", config.FEATURE_SET_VERSION), ("registry_hash", offline.registry_hash()),
        ("rows", str(len(out)))])
    db.commit()
    db.close()
    tmp.replace(config.ONLINE_DB)
    _local.__dict__.clear()


def _conn() -> sqlite3.Connection:
    db = getattr(_local, "db", None)
    if db is None:
        if not config.ONLINE_DB.exists():
            raise FileNotFoundError(f"{config.ONLINE_DB} missing: run `make features`")
        uri = "file:" + urllib.parse.quote(config.ONLINE_DB.as_posix()) + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        db.row_factory = sqlite3.Row
        _local.db = db
    return db


def get_online_features(case_id: str) -> dict:
    """Latest feature vector for an open case (primary-key lookup, well under 50 ms). {} if not in the store."""
    row = _conn().execute(f"SELECT * FROM {TABLE} WHERE case_id = ?", (case_id,)).fetchone()
    return dict(row) if row else {}


def online_meta() -> dict:
    return {r["key"]: r["value"] for r in _conn().execute("SELECT key, value FROM meta").fetchall()}


def online_case_ids(limit: int | None = None) -> list[str]:
    sql = f"SELECT case_id FROM {TABLE} ORDER BY case_id" + (f" LIMIT {int(limit)}" if limit else "")
    return [r[0] for r in _conn().execute(sql).fetchall()]
