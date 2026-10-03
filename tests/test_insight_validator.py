"""sqlglot validator: read-only, allow-listed tables, no PII/protected columns."""

from pathlib import Path

import pytest

SCHEMA_JSON = Path(__file__).resolve().parents[1] / "maple_data" / "maple_collections_release" / "schema" / "schema.json"
pytestmark = pytest.mark.skipif(not SCHEMA_JSON.exists(), reason="dataset not downloaded (maple_data/ absent)")

from insight.validator import validate_sql  # noqa: E402

ALLOWED = {"collections_cases", "contact_history", "promises_to_pay", "agents", "customers", "card_accounts"}

BAD = [
    "select * from read_csv('x')",
    "select first_name from customers",
    "select gender_code, count(*) from customers group by 1",
    "select fsa, count(*) from customers group by 1",
    "select age_band, count(*) from customers group by 1",
    "select * from collections_cases",
    "select t.* from agents t",
    "select c from customers c",
    "pragma version",
    "select count(*) from src.contact_history",
    "delete from agents",
    "update collections_cases set outcome = 'cured'",
    "drop table agents",
    "select 1; select 2",
    "select getenv('HOME')",
    "select count(*) from information_schema.tables",
    "select count(*) from benchmark_questions",
    "copy (select 1) to '/tmp/x.csv'",
    "attach 'x.db' as y",
    "select vulnerable_customer_flag, count(*) from collections_cases group by 1",
    "with x as (select email from customers) select count(*) from x",
]

GOOD = [
    "select queue, round(avg(current_dpd), 1) as avg_dpd, count(*) from collections_cases where outcome is null group by 1",
    "with x as (select case_id, queue from collections_cases) select * from x",
    "select a.vulnerable_customer_certified, count(*) from agents a group by 1",
    "select coalesce(channel_v2, channel) as ch, count(*) filter (where rpc_flag) from contact_history group by 1",
]


@pytest.mark.parametrize("sql", BAD)
def test_rejects(sql):
    assert not validate_sql(sql, ALLOWED).ok


@pytest.mark.parametrize("sql", GOOD)
def test_accepts(sql):
    v = validate_sql(sql, ALLOWED)
    assert v.ok, v.errors
    assert v.sql.rstrip().endswith("LIMIT 1000")


def test_keeps_existing_limit():
    v = validate_sql("select case_id from collections_cases limit 5", ALLOWED)
    assert v.ok and v.sql.count("LIMIT") + v.sql.count("limit") == 1
