"""Entity spines: the (case_id, as_of_date) rows that features are computed for, plus labels and backtest metadata.

* training spine: every case, decision point = case open (as_of_date = case_open_date)
* serving spine:  every OPEN case at the snapshot date (as_of_date = 2026-09-28)
* ad-hoc spine:   any case ids at any as_of date (used by the parity test and by Layer 4 replays)

All three have the same columns, so the same feature SQL runs on each of them (features/definitions.py).
"""

from __future__ import annotations

from datetime import date

import duckdb

from features import config
from features.config import sql_str

SPINE_COLUMNS = ["case_id", "as_of_date", "golden_customer_id", "crm_customer_id", "primary_account_id",
                 "case_open_date"]

_BASE = """
SELECT c.case_id,
       {as_of} AS as_of_date,
       g.golden_customer_id,
       c.coll_customer_ref AS crm_customer_id,
       c.primary_account_id,
       c.case_open_date
FROM src_cases c
JOIN src_case360 g USING (case_id)
"""


def _create(con: duckdb.DuckDBPyConnection, name: str, sql: str) -> int:
    con.execute(f"CREATE OR REPLACE TABLE {name} AS {sql}")
    return con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]


def _sample_clause(sample: int | None) -> str:
    # deterministic sample: stable hash order, no randomness and no wall clock
    return f" ORDER BY hash(c.case_id) LIMIT {int(sample)}" if sample else ""


def training_spine(con: duckdb.DuckDBPyConnection, name: str = "spine", sample: int | None = None) -> int:
    """One row per case with as_of_date = case_open_date (the decision is taken when the case opens)."""
    sql = _BASE.format(as_of="c.case_open_date") + _sample_clause(sample)
    return _create(con, name, sql)


def serving_spine(con: duckdb.DuckDBPyConnection, name: str = "spine", as_of: date = config.SNAPSHOT_DATE,
                  sample: int | None = None) -> int:
    """One row per case open at the snapshot, with as_of_date = the snapshot date."""
    sql = _BASE.format(as_of=f"DATE {sql_str(as_of.isoformat())}") + \
        f" WHERE c.is_open AND c.case_open_date <= DATE {sql_str(as_of.isoformat())}" + _sample_clause(sample)
    return _create(con, name, sql)


def adhoc_spine(con: duckdb.DuckDBPyConnection, case_ids: list[str], as_of: date | None = None,
                name: str = "spine") -> int:
    """Given case ids at one as_of date (None = each case's open date)."""
    con.execute("CREATE OR REPLACE TEMP TABLE _ids(case_id VARCHAR)")
    con.executemany("INSERT INTO _ids VALUES (?)", [(c,) for c in case_ids])
    as_of_sql = "c.case_open_date" if as_of is None else f"DATE {sql_str(as_of.isoformat())}"
    sql = _BASE.format(as_of=as_of_sql) + " WHERE c.case_id IN (SELECT case_id FROM _ids)"
    return _create(con, name, sql)


# ------------------------------------------------------------------------------------------- labels and metadata
# Labels are outcomes AFTER the decision point; they are never features. Metadata columns are kept for backtests
# (incumbent action, random-assignment flag) and slicing, and are not features either.
LABEL_COLUMNS = ["cure_30d", "cure_any", "days_to_cure", "dpd_at_day_30", "overdue_at_day_30", "recidivism_flag",
                 "outcome", "label_mature"]
METADATA_COLUMNS = ["case_open_date", "split", "assignment_method", "test_cell", "strategy_code", "primary_product",
                    "entry_bucket", "nba_recommendation_last", "is_open_at_snapshot", "days_since_open"]

LABELS_SQL = f"""
SELECT s.case_id, s.as_of_date,
       -- primary label: cured within 30 days of case open (PLAN primary metric); NULL while the window is censored
       CASE WHEN s.case_open_date <= DATE '{config.LABEL_CUTOFF.isoformat()}'
            THEN coalesce(c.cure_flag AND c.days_to_cure <= {config.LABEL_HORIZON_DAYS}, false) END AS cure_30d,
       CASE WHEN s.case_open_date <= DATE '{config.LABEL_CUTOFF.isoformat()}' THEN coalesce(c.cure_flag, false) END
           AS cure_any,
       c.days_to_cure,
       c.dpd_at_day_30,
       c.overdue_at_day_30,
       c.recidivism_flag,
       c.outcome,
       s.case_open_date <= DATE '{config.LABEL_CUTOFF.isoformat()}' AS label_mature,
       s.case_open_date,
       CASE WHEN s.case_open_date > DATE '{config.LABEL_CUTOFF.isoformat()}' THEN 'immature'
            WHEN s.case_open_date < DATE '{config.TRAIN_START.isoformat()}' THEN 'pre_window'
            WHEN s.case_open_date < DATE '{config.VALID_START.isoformat()}' THEN 'train'
            WHEN s.case_open_date < DATE '{config.TEST_START.isoformat()}' THEN 'valid'
            ELSE 'test' END AS split,
       c.assignment_method,
       c.test_cell,
       c.strategy_code,
       c.primary_product,
       CASE WHEN c.entry_dpd IS NULL THEN NULL
            WHEN c.entry_dpd <= 0 THEN 'current'
            WHEN c.entry_dpd <= 30 THEN '1-30' WHEN c.entry_dpd <= 60 THEN '31-60'
            WHEN c.entry_dpd <= 90 THEN '61-90' WHEN c.entry_dpd <= 120 THEN '91-120'
            WHEN c.entry_dpd <= 150 THEN '121-150' WHEN c.entry_dpd <= 180 THEN '151-180'
            ELSE '180+' END AS entry_bucket,
       c.nba_recommendation_last,
       c.is_open AS is_open_at_snapshot,
       date_diff('day', s.case_open_date, s.as_of_date) AS days_since_open
FROM {{spine}} s
JOIN src_cases c USING (case_id)
"""


def labels_sql(spine: str = "spine") -> str:
    return LABELS_SQL.format(spine=spine)
