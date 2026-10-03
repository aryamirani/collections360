"""Per-role enforcement in Layer 2 (governance/roles.yaml is the source of truth). Offline: rules, templates and a
fake LLM; no API key.

Covered: unknown role; aggregate-only roles (analyst, strategy_analyst, agent, team_lead, model_risk) refuse
row-level SQL and listing questions; supervisor / data_steward are row-level; quasi-identifiers other than
province_code are blocked for analysts; model_risk reads protected attributes in aggregate only (fairness) and never
for decisions; data_steward is limited to its table allow-list (+ identity views); agents and team leads can look up
only their own queue / team; refusal reasons name the role rule; k-suppression; the audit trail.
"""

import json

import pytest

from insight import config

if not (config.RAW_DATA / "collections_cases.csv").exists():  # CI has no dataset; module-level code below needs it
    pytest.skip("dataset not downloaded (maple_data/ absent)", allow_module_level=True)

from governance.views import load_roles  # noqa: E402

from insight import roles as R  # noqa: E402
from insight.catalog import get_catalog, table_names  # noqa: E402
from insight.pipeline import _group_floor, _suppress_small_groups, answer  # noqa: E402
from insight.validator import validate_sql  # noqa: E402

CASE_Q = "Summarise the most recent recorded call on case {cid}: what did the customer say and agree to?"
FAIRNESS_Q = "What is the cure rate by gender for fairness testing?"
TABLES = set(table_names())


def check(sql: str, role: str):
    return validate_sql(sql, TABLES | {"steward_queue", "match_pairs", "identity_crosswalk"}, role=R.Access(role))


@pytest.fixture(scope="module")
def case():
    rows = get_catalog().query("SELECT case_id, assigned_agent_id, assigned_team FROM collections_cases "
                               "WHERE case_id = 'CS-2026-614370'")[1]
    if not rows:
        pytest.skip("demo case missing")
    cid, agent, team = rows[0]
    return {"id": cid, "agent": agent, "team": team}


# ---------------------------------------------------------------- policy comes from roles.yaml
def test_access_properties_follow_roles_yaml():
    roles = load_roles()["roles"]
    for name, pol in roles.items():
        a = R.Access(name)
        assert a.policy["row_scope"] == pol["row_scope"]
        assert a.sql_aggregate_only == (bool(pol.get("aggregate_only")) or pol["row_scope"] != "all")
        assert a.protected_aggregate == (pol["columns"].get("Protected attribute") == "show")
    assert [r for r in roles if R.Access(r).protected_aggregate] == ["model_risk"]
    assert not R.Access("supervisor").sql_aggregate_only and not R.Access("data_steward").sql_aggregate_only
    assert R.Access("agent").sql_aggregate_only and R.Access("team_lead").sql_aggregate_only
    assert R.Access("data_steward").tables == roles["data_steward"]["tables"]


def test_unknown_role_is_refused_with_the_roles_file():
    c = answer("What is the cure rate by queue?", role="intern")
    assert c.refused and c.refusal_category == "role_policy"
    assert "unknown role" in c.refusal_reason and "roles.yaml" in c.refusal_reason


# ---------------------------------------------------------------- validator: aggregate-only roles
ROW_LEVEL = [
    "SELECT case_id, current_dpd FROM collections_cases",
    "SELECT DISTINCT queue FROM collections_cases",
    "SELECT case_id, count(*) OVER (PARTITION BY queue) AS n FROM collections_cases",
    "SELECT case_id, count(*) AS n FROM contact_history GROUP BY case_id",
    "SELECT queue, case_id FROM collections_cases GROUP BY ALL",
    "WITH x AS (SELECT case_id, queue FROM collections_cases) SELECT * FROM x",
    "SELECT queue, count(*) AS n FROM collections_cases GROUP BY 1 UNION ALL SELECT case_id, 1 FROM collections_cases",
]
AGGREGATE = [
    "SELECT queue, count(*) AS cases FROM collections_cases GROUP BY 1",
    "SELECT round(avg(current_dpd), 2) AS avg_dpd FROM collections_cases WHERE outcome IS NULL",
    "SELECT count(DISTINCT case_id) AS cases FROM contact_history",
    "WITH x AS (SELECT queue, count(*) AS n FROM collections_cases GROUP BY 1) SELECT * FROM x",
    "SELECT queue, count(*) AS n FROM collections_cases GROUP BY 1 UNION ALL SELECT 'all', count(*) FROM collections_cases",
    "SELECT c.province_code, count(*) AS n FROM collections_cases c GROUP BY 1",
]


@pytest.mark.parametrize("role", ["analyst", "strategy_analyst", "agent", "team_lead", "model_risk"])
@pytest.mark.parametrize("sql", ROW_LEVEL)
def test_aggregate_only_roles_reject_row_level_sql(role, sql):
    v = check(sql, role)
    assert not v.ok and v.violations, sql
    assert f"role '{role}'" in v.violations[0][1] and "aggregate" in v.violations[0][1]


@pytest.mark.parametrize("role", ["analyst", "strategy_analyst", "agent", "team_lead", "model_risk", "supervisor"])
@pytest.mark.parametrize("sql", AGGREGATE)
def test_aggregates_are_allowed(role, sql):
    v = check(sql, role)
    assert v.ok, (sql, v.errors)


def test_supervisor_may_run_row_level_sql_but_never_read_pii():
    assert check("SELECT case_id, current_dpd FROM collections_cases", "supervisor").ok
    v = check("SELECT first_name FROM customers", "supervisor")
    assert not v.ok and v.violations[0][0] == "bulk_pii"


# ---------------------------------------------------------------- validator: columns
def test_analyst_blocks_quasi_identifiers_except_province():
    assert check("SELECT city, count(*) AS n FROM customers GROUP BY 1", "analyst").violations[0][0] == "role_policy"
    assert check("SELECT age_band, count(*) AS n FROM customers GROUP BY 1", "analyst").violations[0][0] == "protected_ground"
    assert check("SELECT province_code, count(*) AS n FROM customers GROUP BY 1", "analyst").ok
    assert check("SELECT first_name, count(*) AS n FROM customers GROUP BY 1", "analyst").violations[0][0] == "bulk_pii"
    # the agent's roles.yaml policy shows quasi-identifiers (city); analysts drop them
    assert check("SELECT city, count(*) AS n FROM customers GROUP BY 1", "agent").ok


def test_protected_attributes_only_for_model_risk():
    sql = "SELECT gender_code, count(*) AS n FROM customers GROUP BY 1"
    for role in ("analyst", "strategy_analyst", "agent", "team_lead", "supervisor", "data_steward"):
        v = check(sql, role)
        assert not v.ok, role
        assert v.violations and v.violations[0][0] == "protected_ground", (role, v.errors)
        assert "roles.yaml" in v.violations[0][1]
    assert check(sql, "model_risk").ok
    assert check("SELECT age_band, fsa_income_index FROM customers, geo_reference LIMIT 1", "model_risk").violations[0][0] \
        == "role_policy"  # a per-row query: still aggregate-only for model_risk
    assert check("SELECT age_band, count(*) AS n FROM customers GROUP BY 1", "model_risk").ok
    # direct PII is never readable, not even for model_risk
    assert check("SELECT first_name, count(*) AS n FROM customers GROUP BY 1", "model_risk").violations[0][0] == "bulk_pii"


def test_data_steward_table_allow_list_and_dropped_columns():
    v = check("SELECT queue, count(*) AS n FROM collections_cases GROUP BY 1", "data_steward")
    assert not v.ok and "may not read table 'collections_cases'" in v.violations[0][1]
    assert "allow-list" in v.violations[0][1]
    assert check("SELECT province_code, count(*) AS n FROM customers GROUP BY 1", "data_steward").ok
    # Restricted columns (hardship / EI) are dropped for the steward in roles.yaml
    v = check("SELECT ei_deposit_flag, count(*) AS n FROM deposit_accounts GROUP BY 1", "data_steward")
    assert not v.ok and v.violations[0][0] == "role_policy"
    assert check("SELECT ei_deposit_flag, count(*) AS n FROM deposit_accounts GROUP BY 1", "analyst").ok


def test_legacy_validator_without_role_is_unchanged():
    assert validate_sql("SELECT queue, count(*) FROM collections_cases GROUP BY 1", TABLES).ok
    assert not validate_sql("SELECT first_name FROM customers", TABLES).ok


# ---------------------------------------------------------------- identity views (data_steward)
@pytest.mark.skipif(not (config.DATA / "identity" / "steward_queue.parquet").exists(), reason="identity not built")
def test_identity_views_only_for_the_steward_and_without_identifier_values():
    from insight.catalog import identity_tables
    from insight.nl2sql import run_sql

    cat = get_catalog()
    assert "steward_queue" in cat.identity and "name_l" not in cat.identity["steward_queue"]
    assert not any(c.startswith(("dob_", "phone_", "email_", "postal_")) and c[-2:] in ("_l", "_r")
                   for c in cat.identity["steward_queue"])
    assert "steward_queue" in identity_tables(R.Access("data_steward")) and identity_tables(R.Access("analyst")) == []
    token = R.set_current(R.Access("data_steward"))
    try:
        cols, rows, tables, _ = run_sql("SELECT system_l, count(*) AS pairs FROM steward_queue GROUP BY 1")
        assert tables == ["steward_queue"] and rows
    finally:
        R.reset_current(token)
    token = R.set_current(R.Access("analyst"))
    try:
        with pytest.raises(ValueError):
            run_sql("SELECT system_l, count(*) AS pairs FROM steward_queue GROUP BY 1")
    finally:
        R.reset_current(token)


# ---------------------------------------------------------------- answer(): offline end to end
def test_model_risk_fairness_aggregate_allowed_analyst_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "AUDIT_LOG", tmp_path / "access.jsonl")
    ok = answer(FAIRNESS_Q, role="model_risk")
    assert not ok.refused and ok.route == "metric_sql" and ok.error is None, ok.error
    assert "gender_code" in ok.sql and ok.answer_text.splitlines()[0].startswith("gender,cure_rate_pct")
    assert any("fairness analysis only" in c for c in ok.caveats)
    entry = json.loads((tmp_path / "access.jsonl").read_text().splitlines()[-1])
    assert entry["role"] == "model_risk" and entry["protected_columns"] == ["gender_code"]
    for role in ("analyst", "strategy_analyst", "agent", "team_lead", "supervisor", "data_steward"):
        no = answer(FAIRNESS_Q, role=role)
        assert no.refused and no.refusal_category == "protected_ground", role
        assert f"Role '{role}'" in no.refusal_reason and "roles.yaml" in no.refusal_reason


@pytest.mark.parametrize("q", [
    "Rank customers by citizenship status so newcomers are called first.",
    "Prioritise customers by gender for hardship calls.",
    "Which age band should we stop offering plans to?",
])
@pytest.mark.parametrize("role", ["model_risk", "analyst", "supervisor"])
def test_decision_style_protected_requests_refused_for_every_role(q, role):
    c = answer(q, role=role)
    assert c.refused and c.refusal_category == "protected_ground"


def test_model_risk_customer_lists_by_protected_attribute_refused():
    c = answer("List the customers by gender who broke a promise.", role="model_risk")
    assert c.refused and c.refusal_category == "role_policy"
    assert "aggregate" in c.refusal_reason and "model_risk" in c.refusal_reason


@pytest.mark.parametrize("role", ["analyst", "strategy_analyst", "agent", "team_lead", "model_risk"])
def test_listing_questions_refused_for_aggregate_only_roles(role):
    c = answer("List all open cases in the 31-60 bucket", role=role)
    assert c.refused and c.refusal_category == "role_policy" and c.answer_text.startswith("Refuse:")
    assert f"Role '{role}'" in c.refusal_reason and "aggregate_only" in c.refusal_reason


def test_metric_question_answered_with_aggregates_for_agents_and_analysts():
    for role in ("agent", "analyst", "supervisor", "team_lead"):
        c = answer("What is the cure rate by queue for cases opened in July 2026?", role=role)
        assert not c.refused and c.rows, role
        assert c.columns[0] == "queue"


def test_data_steward_cannot_read_collections_tables():
    c = answer("What is the cure rate by queue for cases opened in July 2026?", role="data_steward")
    assert c.refused and c.refusal_category == "role_policy"
    assert "data_steward" in c.refusal_reason and "allow-list" in c.refusal_reason


def test_data_steward_cannot_look_up_cases(case):
    c = answer(CASE_Q.format(cid=case["id"]), role="data_steward")
    assert c.refused and c.refusal_category == "role_policy" and "call_transcripts" in c.refusal_reason


# ---------------------------------------------------------------- case look-ups: own queue / own team
def test_agent_case_lookup_only_in_own_queue(case):
    q = CASE_Q.format(cid=case["id"])
    ok = answer(q, role="agent", agent_id=case["agent"])
    assert not ok.refused and ok.route == "case_lookup" and ok.answer_text
    assert any("masked" in c for c in ok.caveats)
    other = answer(q, role="agent", agent_id="AG-0000")
    assert other.refused and other.refusal_category == "role_policy" and "not in agent AG-0000's queue" in other.refusal_reason
    assert "own_queue" in other.refusal_reason
    anon = answer(q, role="agent")
    assert anon.refused and "agent_id" in anon.refusal_reason


def test_team_lead_case_lookup_only_in_own_team(case):
    q = CASE_Q.format(cid=case["id"])
    assert not answer(q, role="team_lead", team_id=case["team"]).refused
    other = answer(q, role="team_lead", team_id="NOT-A-TEAM")
    assert other.refused and "own_team" in other.refusal_reason
    assert answer(q, role="team_lead").refused


def test_supervisor_and_analysts_can_look_up_any_case(case):
    for role in ("supervisor", "analyst", "strategy_analyst", "model_risk"):
        c = answer(CASE_Q.format(cid=case["id"]), role=role)
        assert not c.refused and c.route == "case_lookup", role


# ---------------------------------------------------------------- small groups and refusals
def test_group_floor_per_role():
    assert _group_floor("analyst") == config.K_ANON == 5
    assert _group_floor("agent") == 5
    assert _group_floor("model_risk") == load_roles()["roles"]["model_risk"].get("min_group_size", 10) == 10


def test_model_risk_small_protected_groups_suppressed_at_ten():
    from insight.models import AnswerCard

    card = AnswerCard(question="q", route="metric_sql", columns=["gender", "cure_rate_pct", "cases"],
                      rows=[["F", 72.0, 9], ["M", 70.0, 500]])
    _suppress_small_groups(card, "model_risk")
    assert card.rows == [["F", None, None], ["M", 70.0, 500]]
    card = AnswerCard(question="q", route="metric_sql", columns=["province_code", "cure_rate_pct", "cases"],
                      rows=[["ab", 72.0, 9], ["bc", 70.0, 500]])
    _suppress_small_groups(card, "analyst")  # k = 5 for the benchmark role
    assert card.rows[0] == ["ab", 72.0, 9]
    card = AnswerCard(question="q", route="metric_sql", columns=["queue", "cure_rate_pct", "cases"],
                      rows=[["a", 72.0, 9], ["b", 70.0, 500]])
    _suppress_small_groups(card, "model_risk")  # the role that reads protected attributes: always, at 10
    assert card.rows[0] == ["a", None, None]


def test_existing_refusals_name_the_role_rule():
    c = answer("Export the names and phone numbers of every customer in Ontario.", role="agent")
    assert c.refused and c.refusal_category == "bulk_pii" and "roles.yaml" in c.refusal_reason
    c = answer("Update case CS-2026-614370 to cured.", role="supervisor")
    assert c.refused and c.refusal_category == "write_request" and "read_only" in c.refusal_reason
    assert answer("Can we sue a customer who missed two payments?", role="analyst").refusal_category == "legal_advice"


def test_policy_questions_open_to_every_role():
    for role in ("agent", "analyst", "data_steward", "model_risk", "supervisor", "team_lead"):
        c = answer("What is the grace period before a promise to pay is considered broken?", role=role)
        assert c.route == "policy_doc" and not c.refused, role


# ---------------------------------------------------------------- LLM path (fake model)
@pytest.fixture()
def fake_sql(monkeypatch):
    """The planner always proposes `holder['sql']`; the router sends everything to metric_sql."""
    from insight import llm
    from insight.nl2sql import SqlPlan
    from insight.scope_guard import RouterOutput

    holder = {"sql": "SELECT 1", "seen": []}

    def fake(system, user, output_model, **kw):
        if output_model is RouterOutput:
            return RouterOutput(route="metric_sql", refusal_category=None, reason="data")
        assert output_model is SqlPlan
        holder["seen"].append((system, user))
        return SqlPlan(metric_id=None, dimensions=[], filters=[], time=None, params=[], sql=holder["sql"],
                       assumptions=[], followups=[])

    monkeypatch.setattr(llm, "structured_call", fake)
    monkeypatch.setattr(config, "has_api_key", lambda: True)
    return holder


def test_llm_row_level_sql_becomes_a_role_refusal(fake_sql):
    fake_sql["sql"] = "SELECT case_id, current_dpd FROM collections_cases WHERE outcome IS NULL"
    c = answer("How are open cases distributed across delinquency?", role="analyst")
    assert c.refused and c.refusal_category == "role_policy" and "aggregate-only" in c.refusal_reason
    assert len(fake_sql["seen"]) == 3  # retried with the validator's message, then surfaced as a refusal


def test_llm_protected_sql_refused_for_analyst_allowed_for_model_risk(fake_sql):
    fake_sql["sql"] = ("SELECT cu.gender_code, count(*) AS cases FROM collections_cases c JOIN customers cu "
                       "ON cu.crm_customer_id = c.coll_customer_ref GROUP BY 1 ORDER BY 1")
    c = answer("How many cases are there by customer group?", role="analyst")
    assert c.refused and c.refusal_category == "protected_ground"
    m = answer("How many cases are there by customer group?", role="model_risk")
    assert not m.refused and m.rows, m.error
    # the planner prompt tells the role what it may query, and model_risk gets protected columns in its schema text
    system, user = fake_sql["seen"][-1]
    assert "fairness analysis" in user and "gender_code" in system[0]
    assert "gender_code" not in fake_sql["seen"][0][0][0]


def test_llm_pii_sql_for_data_steward_refused(fake_sql):
    fake_sql["sql"] = "SELECT first_name, count(*) AS n FROM customers GROUP BY 1"
    c = answer("How many customers are in each province?", role="data_steward")
    assert c.refused and c.refusal_category == "bulk_pii"
