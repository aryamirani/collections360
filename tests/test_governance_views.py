"""Per-role secure views over a tiny synthetic Parquet (no dataset needed)."""

from __future__ import annotations

import duckdb
import pytest

from governance.views import ROLES, column_action, load_roles, role_connection, view_sql


@pytest.fixture()
def sources(tmp_path):
    con = duckdb.connect()
    cust = tmp_path / "customers.parquet"
    cases = tmp_path / "collections_cases.parquet"
    progs = tmp_path / "hardship_programs.parquet"
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            ('CRM-1', 'Ryan', 'Mitchell', DATE '1988-03-14', '+15195550142', 'ryan@example.ca', 'ON', 'N9A 4J2',
             'N9A', 38, '35-44', 'M', 'married', true, 'financial_hardship', 'EN', true),
            ('CRM-2', 'Anne', 'Roy', DATE '1970-01-02', '+15145550100', 'anne@example.com', 'QC', 'H2X 1Y4',
             'H2X', 56, '55-64', 'F', 'single', false, NULL, 'FR', false)
        ) t(crm_customer_id, first_name, last_name, date_of_birth, primary_phone_e164, email, province_code,
            postal_code, fsa, age, age_band, gender_code, marital_status, vulnerability_flag, vulnerability_type,
            preferred_language, consent_sms)) TO '{cust}' (FORMAT parquet)""")
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            ('CS-1', 'CRM-1', 'AG-1', 'TEAM-A', 38, true, 'reduced_income'),
            ('CS-2', 'CRM-2', 'AG-2', 'TEAM-B', 5, false, NULL)
        ) t(case_id, coll_customer_ref, assigned_agent_id, assigned_team, current_dpd, hardship_flag,
            hardship_reason)) TO '{cases}' (FORMAT parquet)""")
    con.execute(f"COPY (SELECT 'HP-1' AS program_id, 3 AS duration_months) TO '{progs}' (FORMAT parquet)")
    return {"customers": str(cust), "collections_cases": str(cases), "hardship_programs": str(progs)}


def cols(con, table):
    return con.sql(f"SELECT * FROM {table} LIMIT 0").columns


def test_roles_file_lists_all_roles():
    assert set(load_roles()["roles"]) == set(ROLES)


@pytest.mark.parametrize("role", [r for r in ROLES if r != "model_risk"])
def test_protected_and_proxies_dropped_for_every_role_but_model_risk(role, sources):
    tables = ["customers"] if role == "data_steward" else ["customers", "collections_cases"]
    scope = {"agent_id": "AG-1", "team_id": "TEAM-A"}
    con = role_connection(role, {t: sources[t] for t in tables}, scope=scope)
    c = cols(con, "customers")
    for banned in ("gender_code", "marital_status", "vulnerability_flag", "vulnerability_type", "age", "age_band", "fsa"):
        assert banned not in c, f"{role} sees {banned}"
    if role != "data_steward":
        assert "hardship_reason" not in cols(con, "collections_cases")  # proxy (separation, disability)


def test_agent_sees_masked_pii_for_own_queue_only(sources):
    con = role_connection("agent", sources, scope={"agent_id": "AG-1"})
    rows = con.sql("SELECT crm_customer_id, first_name, last_name, date_of_birth, primary_phone_e164, email "
                   "FROM customers").fetchall()
    assert rows == [("CRM-1", "R.", "M.", "****-**-**", "***-***-0142", "r***@example.ca")]
    assert con.sql("SELECT case_id FROM collections_cases").fetchall() == [("CS-1",)]
    assert con.sql("SELECT count(*) FROM hardship_programs").fetchone()[0] == 1  # reference data stays visible
    assert "hardship_flag" in cols(con, "collections_cases")  # Restricted: shown to the case owner


def test_agent_without_identity_sees_no_customer_rows(sources):
    con = role_connection("agent", sources, scope={})
    assert con.sql("SELECT count(*) FROM customers").fetchone()[0] == 0
    assert con.sql("SELECT count(*) FROM hardship_programs").fetchone()[0] == 1


def test_team_lead_sees_own_team(sources):
    con = role_connection("team_lead", sources, scope={"team_id": "TEAM-B"})
    assert con.sql("SELECT case_id FROM collections_cases").fetchall() == [("CS-2",)]


def test_analyst_gets_no_pii_but_province(sources):
    con = role_connection("analyst", sources)
    c = cols(con, "customers")
    for banned in ("first_name", "last_name", "date_of_birth", "primary_phone_e164", "email", "postal_code"):
        assert banned not in c
    assert "province_code" in c and "consent_sms" in c
    assert con.sql("SELECT count(*) FROM customers").fetchone()[0] == 2


def test_model_risk_sees_protected_but_no_direct_pii(sources):
    con = role_connection("model_risk", sources)
    c = cols(con, "customers")
    assert "gender_code" in c and "age_band" in c
    assert "first_name" not in c and "email" not in c


def test_data_steward_sees_identifiers_not_hardship(sources):
    con = role_connection("data_steward", sources)
    assert con.sql("SELECT first_name FROM customers ORDER BY 1").fetchall() == [("Anne",), ("Ryan",)]
    with pytest.raises(PermissionError):
        view_sql("collections_cases", sources["collections_cases"], "data_steward")


def test_column_action_matrix():
    assert column_action("agent", "customers", "email") == "mask"
    assert column_action("analyst", "customers", "email") == "drop"
    assert column_action("analyst", "customers", "province_code") == "show"
    assert column_action("agent", "customers", "gender_code") == "drop"
    assert column_action("model_risk", "customers", "gender_code") == "show"
    assert column_action("agent", "geo_reference", "fsa_income_index") == "drop"
