"""API tests on a tiny synthetic data dir (no dataset needed)."""

from __future__ import annotations

import duckdb
import pytest
from fastapi.testclient import TestClient

from api import main, services
from api.schemas import NBAResponse


def _copy(con, sql, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    data = tmp_path / "data"
    con = duckdb.connect()
    _copy(con, """SELECT * FROM (VALUES
        ('GC-1', 2::BIGINT, 2::BIGINT, ['crm','cards'], ['CRM-1'], 0.97, false, 'CRM-1', 'crm:CRM-1', 0::BIGINT),
        ('GC-2', 1::BIGINT, 1::BIGINT, ['crm'], ['CRM-2'], 1.0, false, 'CRM-2', 'crm:CRM-2', 1::BIGINT))
        t(golden_customer_id, n_records, n_systems, systems, crm_customer_ids, min_match_confidence,
          national_id_conflict, primary_crm_customer_id, anchor_record_id, n_open_steward_items)""",
          data / "identity" / "golden_summary.parquet")
    _copy(con, """SELECT * FROM (VALUES
        ('GC-1', 'crm', 'CRM-1', 'crm:CRM-1', 1.0, 'anchor', true, TIMESTAMP '2026-10-03 10:00:00'),
        ('GC-1', 'collections', 'CRM-1', 'collections:CRM-1', 1.0, 'coll_ref_crm', false, TIMESTAMP '2026-10-03 10:00:00'),
        ('GC-1', 'cards', 'CX1', 'cards:CX1', 0.97, 'splink', false, TIMESTAMP '2026-10-03 10:00:00'),
        ('GC-2', 'crm', 'CRM-2', 'crm:CRM-2', 1.0, 'anchor', true, TIMESTAMP '2026-10-03 10:00:00'))
        t(golden_customer_id, system, source_key, record_id, match_prob, rule, is_anchor, linked_at)""",
          data / "identity" / "identity_crosswalk.parquet")
    _copy(con, """SELECT * FROM (VALUES
        ('CRM-1', 'Ryan', 'J', 'Mitchell', DATE '1988-03-14', '+15195550142', 'ryan@example.ca', 'N9A 4J2', 'ON',
         'EN', 'M', 'married', 38, true, true, false),
        ('CRM-2', 'Anne', NULL, 'Roy', DATE '1970-01-02', '+15145550100', 'anne@example.com', 'H2X 1Y4', 'QC',
         'FR', 'F', 'single', 56, true, false, true))
        t(crm_customer_id, first_name, middle_name, last_name, date_of_birth, primary_phone_e164, email,
          postal_code, province_code, preferred_language, gender_code, marital_status, age, consent_call,
          consent_sms, cease_communication_flag)""", data / "silver" / "customers.parquet")
    _copy(con, """SELECT * FROM (VALUES
        ('CS-1', 'CRM-1', 'open', 'AG-1', 'TEAM-A', 38, '31-60', 1572.0, 27080.0, true, 'agent_coded', 'call_evening',
         'mid_stage', 'separation'),
        ('CS-2', 'CRM-2', 'open', 'AG-2', 'TEAM-B', 5, '1-30', 100.0, 900.0, false, NULL, 'sms_payment_link',
         'early_stage', NULL))
        t(case_id, coll_customer_ref, case_status, assigned_agent_id, assigned_team, current_dpd, current_bucket,
          total_overdue, total_exposure, hardship_flag, hardship_source, nba_recommendation_last, queue,
          hardship_reason)""", data / "silver" / "collections_cases.parquet")
    _copy(con, """SELECT * FROM (VALUES
        ('SQ-1', 'crm:CRM-2', 'core:0001', 'crm', 'core', 'GC-2', 'GC-9', 0.82, 'splink', 'review_band',
         'DOB differs by a day/month swap', 'ANNE ROY', 'ANNE ROY', DATE '1970-01-02', DATE '1970-02-01', 'open'))
        t(steward_item_id, record_id_l, record_id_r, system_l, system_r, golden_l, golden_r, match_probability,
          rule, reason, what_differs, name_l, name_r, dob_l, dob_r, status)""",
          data / "identity" / "steward_queue.parquet")
    monkeypatch.setattr(services, "DATA", data)
    monkeypatch.setattr(services, "RAW", tmp_path / "no_raw")
    monkeypatch.setenv("C360_DECISIONS_DIR", str(tmp_path / "decisions"))
    monkeypatch.setenv("C360_DATA_DIR", str(data))  # Layer 4 (decisioning) reads the same fixture data
    services.agents_with_open_cases.cache_clear()
    services.teams.cache_clear()
    yield TestClient(main.app)
    services.agents_with_open_cases.cache_clear()
    services.teams.cache_clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["as_of_date"] == "2026-09-28"
    assert body["data"]["golden_summary"] is True and body["data"]["gold_c360"] is False


def test_c360_503_when_nothing_built(tmp_path, monkeypatch):
    monkeypatch.setattr(services, "DATA", tmp_path / "empty")
    r = TestClient(main.app).get("/c360/GC-1")
    assert r.status_code == 503


def test_c360_identity_fallback_masks_pii_and_drops_protected(client):
    r = client.get("/c360/GC-1", params={"role": "supervisor"})
    assert r.status_code == 200
    d = r.json()
    assert d["served_from"] == "identity_fallback"
    assert d["full_name"] == "R. J. M." and d["primary_phone_e164"] == "***-***-0142"
    assert d["source_system_count"] == 2 and len(d["source_keys"]) == 3
    assert d["open_case_id"] == "CS-1" and d["worst_dpd"] == 38 and d["hardship_flag"] is True
    assert d["field_lineage"]["worst_dpd"]["source_column"] == "current_dpd"
    assert "gender_code" not in d and "hardship_reason" not in d
    assert {"gender_code", "age"} <= set(d["dropped_fields"])


def test_c360_resolves_crm_and_case_ids(client):
    assert client.get("/c360/CRM-1").json()["golden_customer_id"] == "GC-1"
    assert client.get("/cases/CS-1/c360").json()["golden_customer_id"] == "GC-1"


def test_c360_agent_scope(client):
    assert client.get("/c360/GC-1", params={"role": "agent", "agent_id": "AG-1"}).status_code == 200
    assert client.get("/c360/GC-1", params={"role": "agent", "agent_id": "AG-2"}).status_code == 404
    assert client.get("/c360/GC-1", params={"role": "agent"}).status_code == 404


def test_c360_analyst_and_steward(client):
    a = client.get("/c360/GC-1", params={"role": "analyst"}).json()
    assert a["full_name"] is None and a["province_code"] == "ON"
    s = client.get("/c360/GC-1", params={"role": "data_steward"}).json()
    assert s["full_name"] == "Ryan J Mitchell" and s.get("hardship_flag") is None


def test_c360_from_gold(client):
    gold = services.DATA / "gold" / "c360_customer.parquet"
    _copy(duckdb.connect(), """SELECT 'GC-1' AS golden_customer_id, DATE '2026-09-28' AS as_of_date,
            'Ryan Mitchell' AS full_name, '+15195550142' AS primary_phone_e164, 'CS-1' AS open_case_id,
            0.97 AS min_match_confidence, 38 AS worst_dpd""", gold)
    d = client.get("/c360/GC-1", params={"role": "agent", "agent_id": "AG-1"}).json()
    assert d["served_from"] == "gold" and d["full_name"] == "R. M." and d["worst_dpd"] == 38
    assert client.get("/c360/GC-1", params={"role": "agent", "agent_id": "AG-2"}).status_code == 404


def test_worklist_scoped(client):
    rows = client.get("/worklist", params={"role": "agent", "agent_id": "AG-1"}).json()
    assert [r["case_id"] for r in rows] == ["CS-1"]
    assert "hardship_reason" not in rows[0]


def test_nba_falls_back_to_placeholder_when_case_not_in_gold(client):
    """Layer 4 (decisioning.nba) is wired in; the fixture has no gold case_360, so the clearly marked glue
    placeholder is served (real recommendations are tested in tests/test_decisioning_*.py)."""
    from api import nba_provider

    assert nba_provider.decisioning_available()
    body = client.get("/nba/CS-1").json()
    nba = NBAResponse.model_validate(body)
    assert nba.is_placeholder and nba.explanation and nba.case_id == "CS-1"
    assert nba.hardship.flag and nba.action == "refer_hardship_specialist"
    assert nba.golden_customer_id == "GC-1"


def test_decision_log_roundtrip_and_validation(client):
    bad = client.post("/decisions", json={"user_id": "AG-1", "case_id": "CS-1", "decision": "reject"})
    assert bad.status_code == 422  # reason required
    bad = client.post("/decisions", json={"user_id": "AG-1", "case_id": "CS-1", "decision": "modify",
                                          "reason": "customer asked for SMS"})
    assert bad.status_code == 422  # final_action required
    nba = client.get("/nba/CS-1").json()
    ok = client.post("/decisions", json={"user_id": "AG-1", "case_id": "CS-1", "decision": "modify",
                                         "reason": "customer asked for SMS", "reason_code": "customer_request",
                                         "recommended_action": nba["action"], "final_action": "sms_payment_link",
                                         "nba_snapshot": nba, "is_placeholder_recommendation": True})
    assert ok.status_code == 201
    entry = ok.json()
    assert entry["is_override"] is True and entry["decision_id"].startswith("DEC-")
    rows = client.get("/decisions", params={"case_id": "CS-1"}).json()
    assert len(rows) == 1 and rows[0]["final_action"] == "sms_payment_link"
    rp = client.get(f"/replay/{entry['decision_id']}").json()
    if rp["replay"]["available"]:  # Layer 4 replay: a placeholder card has no decision to replay
        assert rp["replay"]["match"] is False and "placeholder" in rp["replay"]["note"]
    else:
        assert rp["replay"]["logged"]["case_id"] == "CS-1"


def test_steward_queue_and_decision(client):
    q = client.get("/steward/queue").json()
    assert q["stats"]["total"] == 1 and q["items"][0]["steward_item_id"] == "SQ-1"
    assert q["items"][0]["name_l"] == "ANNE ROY"  # steward sees identifiers unmasked
    r = client.post("/steward/decisions", json={"steward_item_id": "SQ-1", "decision": "same_person",
                                                "reviewer": "steward-1", "note": "DOB swap"})
    assert r.status_code == 201
    assert (services.DATA / "identity" / "steward_decisions.parquet").exists()
    assert client.get("/steward/queue").json()["items"] == []
    assert client.get("/steward/queue", params={"status": "all"}).json()["stats"]["decided"] == 1
    assert client.post("/steward/decisions", json={"steward_item_id": "nope", "decision": "unsure",
                                                   "reviewer": "x"}).status_code == 404


def test_ask_uses_layer2(client, monkeypatch):
    from insight.models import AnswerCard

    def fake(question, role="analyst", use_llm=True, agent_id=None, team_id=None):
        return AnswerCard(question=question, role=role, route="out_of_scope", refused=True,
                          refusal_reason="protected attribute", refusal_category="protected")

    monkeypatch.setattr(main, "_insight_answer", lambda: fake)
    body = client.post("/ask", json={"question": "List gender of customers", "role": "analyst"}).json()
    assert body["refused"] is True and body["sql_or_sources"].startswith("scope_guard")
    monkeypatch.setattr(main, "_insight_answer", lambda: None)
    assert client.post("/ask", json={"question": "hello there"}).status_code == 503


def test_governance_endpoints(client):
    assert "agent" in client.get("/governance/roles").json()
    assert client.get("/governance/tags/summary").json()["summary"]["columns"] > 1000
    assert client.get("/contract").json()["contract_id"] == "DC-COLL-360"
