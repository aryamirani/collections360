"""Offline store: the point-in-time training set (one row per case at case open) and ad-hoc recomputation.

    from features.offline import load_training_set, compute_for
    df = load_training_set()                          # all rows, features + labels + metadata + split
    df = load_training_set(splits=["train", "valid"])
    X = compute_for(["CS-2026-629664"], as_of=date(2026, 9, 28))   # same registry, any as_of (parity, replay)
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, date, datetime

import duckdb
import pandas as pd

from features import config, spine
from features import definitions as d
from features.config import sql_str


def registry_hash() -> str:
    """Short hash of every feature definition (SQL + feature specs). Changes whenever a definition changes."""
    h = hashlib.sha256()
    for v in d.REGISTRY:
        h.update(v.name.encode())
        h.update(v.sql.encode())
        for f in v.features:
            h.update(repr(f).encode())
    return h.hexdigest()[:12]


def feature_snapshot_id(as_of: date) -> str:
    return f"{config.FEATURE_SET_VERSION}:{registry_hash()}:{as_of.isoformat()}"


def _open() -> duckdb.DuckDBPyConnection:
    con = config.connect()
    missing = [m for m in d.register_sources(con) if m != "src_text"]
    if missing == ["src_paymatch"] and config.data_available():  # derived lookup: build it on first use
        from features import payroll

        payroll.build(verbose=False)
        missing = [m for m in d.register_sources(con) if m != "src_text"]
    if missing:
        raise FileNotFoundError(f"Layer 1 data missing for {missing}; run `make bootstrap` first")
    return con


def training_columns() -> list[str]:
    return (["case_id", "as_of_date", "golden_customer_id"] + spine.LABEL_COLUMNS + spine.METADATA_COLUMNS
            + d.feature_names())


def build_training_set(sample: int | None = None, verbose: bool = True) -> dict:
    """Spine (case open) -> every feature view -> labels/metadata -> data/features/offline/training_set.parquet."""
    t0 = time.time()
    con = _open()
    n = spine.training_spine(con, sample=sample)
    if verbose:
        print(f"[offline] training spine: {n:,} cases (as_of = case_open_date)")
    timings = d.compute_features(con, verbose=verbose)
    con.execute(f"CREATE OR REPLACE TABLE labels AS {spine.labels_sql()}")
    config.OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    lab = [c for c in spine.LABEL_COLUMNS + spine.METADATA_COLUMNS]
    sel = ", ".join(["f.case_id", "f.as_of_date", "f.golden_customer_id"] + [f"l.{c}" for c in lab]
                    + [f"f.{c}" for c in d.feature_names()])
    tmp = config.TRAINING_SET.with_suffix(".tmp.parquet")
    con.execute(f"COPY (SELECT {sel} FROM features f JOIN labels l USING (case_id, as_of_date) "
                f"ORDER BY l.case_open_date, f.case_id) TO {sql_str(tmp.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp.replace(config.TRAINING_SET)
    stats = con.execute(f"""
        SELECT split, count(*) AS rows, avg(cure_30d::INT) AS cure_30d_rate, min(case_open_date) AS first_open,
               max(case_open_date) AS last_open,
               avg((assignment_method = 'random')::INT) AS random_assignment_share
        FROM read_parquet({sql_str(config.TRAINING_SET.as_posix())}) GROUP BY split ORDER BY first_open""").fetchall()
    split_stats = {r[0]: {"rows": r[1], "cure_30d_rate": None if r[2] is None else round(r[2], 4),
                          "first_case_open": str(r[3]), "last_case_open": str(r[4]),
                          "random_assignment_share": round(r[5], 4)} for r in stats}
    secs = round(time.time() - t0, 1)
    con.close()
    if verbose:
        for k, v in split_stats.items():
            print(f"[offline]   {k:<10} {v['rows']:>8,} rows  cure_30d={v['cure_30d_rate']}  "
                  f"{v['first_case_open']}..{v['last_case_open']}")
        print(f"[offline] wrote {config.TRAINING_SET} in {secs}s")
    return {"rows": n, "seconds": secs, "view_seconds": timings, "splits": split_stats, "sample": sample}


def compute_for(case_ids: list[str], as_of: date | None = config.SNAPSHOT_DATE) -> pd.DataFrame:
    """Recompute features for given cases at `as_of` (None = each case's open date) with the same registry."""
    con = _open()
    spine.adhoc_spine(con, list(case_ids), as_of)
    d.compute_features(con)
    df = con.execute("SELECT * FROM features ORDER BY case_id").df()
    con.close()
    return df


def load_training_set(splits: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the offline training set (pandas). `splits` e.g. ["train", "valid", "test"]."""
    if not config.TRAINING_SET.exists():
        raise FileNotFoundError(f"{config.TRAINING_SET} missing: run `make features`")
    con = config.connect()
    cols = "*" if not columns else ", ".join(columns)
    where = ""
    if splits:
        where = " WHERE split IN (" + ", ".join(config.sql_str(s) for s in splits) + ")"
    df = con.execute(f"SELECT {cols} FROM read_parquet({sql_str(config.TRAINING_SET.as_posix())}){where}").df()
    con.close()
    return df


def write_manifest(build: dict) -> dict:
    feats = [{"name": f.name, "family": v.family, "view": v.name, "decision_allowed": f.decision_allowed,
              "dtype": f.dtype} for v, f in d.all_features()]
    by_family: dict[str, int] = {}
    for f in feats:
        by_family[f["family"]] = by_family.get(f["family"], 0) + 1
    manifest = {
        "feature_set_version": config.FEATURE_SET_VERSION,
        "registry_hash": registry_hash(),
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),  # technical metadata only
        "snapshot_date": config.SNAPSHOT_DATE.isoformat(),
        "entity": "case_id at as_of_date; customer history via golden_customer_id",
        "as_of_rule": "every feature reads only rows with event time strictly before as_of_date; past outcomes "
                      "(promise status, case cure, link payment) only if known before as_of_date",
        "decision_point": {"training": "as_of_date = case_open_date (one row per case)",
                           "serving": f"as_of_date = {config.SNAPSHOT_DATE} for open cases"},
        "label": {"name": "cure_30d", "definition": "cure_flag AND days_to_cure <= 30 (from case open)",
                  "mature_if": f"case_open_date <= {config.LABEL_CUTOFF} (else NULL, split=immature)"},
        "splits": {"pre_window": f"case_open_date < {config.TRAIN_START} (thin history; excluded by default)",
                   "train": f"{config.TRAIN_START} <= case_open_date < {config.VALID_START}",
                   "valid": f"{config.VALID_START} <= case_open_date < {config.TEST_START}",
                   "test": f"{config.TEST_START} <= case_open_date <= {config.LABEL_CUTOFF}",
                   "immature": f"case_open_date > {config.LABEL_CUTOFF} (label not observable yet)"},
        "label_columns": spine.LABEL_COLUMNS,
        "metadata_columns": spine.METADATA_COLUMNS,
        "feature_count": len(feats),
        "features_by_family": by_family,
        "decision_features": d.decision_features(),
        "safeguard_only_features": [f["name"] for f in feats if f["decision_allowed"] == "safeguard_only"],
        "categorical_features": d.categorical_features(),
        "features": feats,
        "build": build,
    }
    config.MANIFEST.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
