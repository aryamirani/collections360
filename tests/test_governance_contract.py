"""contracts/validate.py runs the contract's quality rules on a synthetic gold table (no dataset needed)."""

from __future__ import annotations

import duckdb

from contracts.validate import load_contract, validate

ROW = """
SELECT * FROM (VALUES
  ('G-1', DATE '2026-09-28', [{'system': 'crm', 'source_table': 'customers', 'source_key': 'RYM-1', 'match_confidence': 1.0,
    'match_rule': 'exact', 'linked_ts': TIMESTAMP '2026-09-28 03:00:00'}], ['RYM-1'], 'RYM-1', 1, 1.000, 'singleton',
   'Ryan Mitchell', DATE '1988-03-14', '+15195550142', 'mobile', 'r@example.ca', false, false, 'N9A 4J2', 'ON',
   'Windsor', 'America/Toronto', '07:00', '21:00', false, 'EN', 'phone', '08:00', '20:00', true, true, true, true, true, true,
   true, true, false, false, []::VARCHAR[], 3, 1, ['card'], 1, 1200.00, 300.00, __DPD__, '__BUCKET__', 'CS-1', 1,
   100.00, DATE '2026-10-02', 0, TIMESTAMP '2026-09-25 18:00:00', 'call', 0, 0, 648, 'RS-3.0', DATE '2026-09-15',
   -12, true, 'agent_coded', 'N-1', 'on medical leave', false, DATE '2026-12-12', MAP {'full_name': 'customers'}, 'pass',
   []::VARCHAR[], TIMESTAMP '2026-09-28 05:00:00')
) t(__COLS__)
"""


def make_table(path, dpd=38, bucket="31-60"):
    cols = ", ".join(c["name"] for c in load_contract()["schema"]["columns"])
    sql = ROW.replace("__DPD__", str(dpd)).replace("__BUCKET__", bucket).replace("__COLS__", cols)
    duckdb.execute(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")


def test_validate_passes_on_conforming_table(tmp_path):
    p = tmp_path / "c360_customer.parquet"
    make_table(p)
    rep = validate(p)
    assert rep["rows"] == 1
    assert rep["schema"] == {"missing_columns": [], "undeclared_columns": [], "blocked_columns": []}
    status = {r["id"]: r["status"] for r in rep["rules"]}
    for q in ("Q1", "Q2", "Q3", "Q4", "Q6", "Q7", "Q8", "Q10"):
        assert status[q] == "pass", (q, rep["rules"])


def test_validate_flags_bucket_mismatch(tmp_path):
    p = tmp_path / "c360_customer.parquet"
    make_table(p, dpd=38, bucket="1-30")
    status = {r["id"]: r["status"] for r in validate(p)["rules"]}
    assert status["Q3"] == "fail"


def test_validate_reports_missing_table(tmp_path):
    assert "error" in validate(tmp_path / "nope.parquet")
