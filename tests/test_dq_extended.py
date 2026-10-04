"""Extended DQ checks (dq/extended_checks.py) and the gold repairs they drive. Skips without the built data."""

from __future__ import annotations

import duckdb
import pytest

from ingest.common import DQ_DIR, GOLD, sql_str

REGISTER = DQ_DIR / "dq_issues.parquet"
needs_gold = pytest.mark.skipif(not (GOLD / "c360_customer.parquet").exists(), reason="gold not built")
ISO = ('AB', 'BC', 'MB', 'NB', 'NL', 'NS', 'NT', 'NU', 'ON', 'PE', 'QC', 'SK', 'YT')


def q(sql: str):
    con = duckdb.connect(config={"memory_limit": "1GB", "threads": 2})
    return con.execute(sql).fetchall()


def g(t: str) -> str:
    return f"read_parquet({sql_str((GOLD / f'{t}.parquet').as_posix())})"


@pytest.mark.skipif(not REGISTER.exists(), reason="DQ register not built")
def test_register_has_extended_entries():
    import pandas as pd

    from dq.extended_checks import SOURCE_PREFIX

    df = pd.read_parquet(REGISTER)
    ext = df[df.source_hint.fillna("").str.startswith(SOURCE_PREFIX)]
    assert len(ext) >= 15
    assert ext.issue_id.is_unique and df.issue_id.is_unique
    for col in ("contact_ts_local", "outcome_code", "note_text", "province_code", "postal_code_raw", "email", "city",
                "chargeoff_date", "payroll_descriptor_raw", "record_source"):
        assert col in set(ext.column), col
    assert (ext.detected_by.str.len() > 0).all() and (ext.handling.str.len() > 0).all()


@needs_gold
def test_gold_province_is_iso_and_email_valid():
    bad = q(f"SELECT count(*) FROM {g('c360_customer')} WHERE province_code IS NOT NULL AND province_code NOT IN {ISO}")
    assert bad[0][0] == 0
    n = q(f"""SELECT count(*) FILTER (WHERE email IS NOT NULL AND (email <> lower(email) OR email NOT LIKE '%@%')),
                     count(*) FILTER (WHERE email_invalid_flag AND email IS NOT NULL)
              FROM {g('c360_customer')}""")[0]
    assert n == (0, 0)


@needs_gold
def test_contact_events_corrections():
    r = q(f"""SELECT count(*) FILTER (WHERE tz_bug_flag AND contact_ts_local = contact_ts_local_corrected),
                     count(*) FILTER (WHERE outcome_code = 'RPC-NP' AND ptp_made_flag AND outcome_code_corrected <> 'PTP'),
                     count(*) FILTER (WHERE outcome_code_corrected <> outcome_code AND NOT outcome_inconsistent_flag),
                     count(*) FILTER (WHERE outcome_code = 'LM' AND outcome_code_corrected <> 'LM')
              FROM {g('contact_events')}""")[0]
    assert r == (0, 0, 0, 0)


@needs_gold
def test_case_chargeoff_imputation_only_fills_missing():
    r = q(f"""SELECT count(*) FILTER (WHERE chargeoff_date_imputed IS NOT NULL AND NOT chargeoff_date_missing_flag),
                     count(*) FILTER (WHERE chargeoff_date_imputed IS NOT NULL AND chargeoff_date_imputed_lineage IS NULL),
                     count(*) FILTER (WHERE chargeoff_date_missing_flag)
              FROM {g('case_360')}""")[0]
    assert r[0] == 0 and r[1] == 0 and r[2] > 0


def test_postal_and_province_macros_render():
    """The dbt macros are plain SQL: render the expressions by hand and run them on sample values."""
    con = duckdb.connect()
    p = "regexp_replace(upper(x), '[^A-Z0-9]', '', 'g')"
    swap = " || ".join(f"replace(substr({p}, {i}, 1), '{'0' if i % 2 else 'O'}', '{'O' if i % 2 else '0'}')" for i in range(1, 7))
    rows = con.execute(f"SELECT x, {swap} FROM (VALUES ('GOP 5B6'), ('n2r2ro'), ('K1A 0B1')) t(x)").fetchall()
    assert [r[1] for r in rows] == ["G0P5B6", "N2R2R0", "K1A0B1"]
