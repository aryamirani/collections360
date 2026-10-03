"""Layer 4 on the real data (skipped when gold is not built, e.g. in CI): demo case, routing cases found in the
data, the API plug point, learned timing, and policy invariants over a sample of open cases."""

import pytest

from decisioning.context import data_available, paths

pytestmark = pytest.mark.skipif(not data_available(), reason="gold case_360 / c360_customer not built")

DEMO_CASE, DEMO_CUSTOMER = "CS-2026-629664", "GC-00002938E115"


def _q(p) -> str:
    return "read_parquet('" + p.as_posix().replace("'", "''") + "')"


@pytest.fixture(scope="module")
def con():
    from decisioning.context import connect

    c = connect()
    yield c
    c.close()


def _case_with(con, where: str) -> str | None:
    p = paths()
    row = con.execute(f"""SELECT c.case_id FROM {_q(p['case_360'])} c JOIN {_q(p['c360'])} g USING (golden_customer_id)
                          WHERE c.is_open AND {where} ORDER BY c.case_id LIMIT 1""").fetchone()
    return row[0] if row else None


def test_demo_context():
    from decisioning.context import load_case_context

    ctx = load_case_context(DEMO_CASE)
    assert ctx["golden_customer_id"] == DEMO_CUSTOMER
    assert "EUH-5504" in ctx["crm_customer_ids"]
    assert ctx["time_zone"] == "America/Toronto" and ctx["province_code"] == "ON"
    assert ctx["contact_restrictions"] == []
    assert ctx["case_hardship_flag"] is True
    assert not any(k.startswith(("vulnerab", "accessib")) for k in ctx)


def test_demo_recommendation():
    from decisioning.guardrail import load_rules
    from decisioning.nba import recommend

    r = recommend(DEMO_CASE)
    from decisioning.scorer import models_available

    assert not r.is_placeholder and (r.model_version is None) == (not models_available())
    assert r.case_id == DEMO_CASE and r.golden_customer_id == DEMO_CUSTOMER
    assert r.hardship.flag and r.hardship.safeguard_applied and r.hardship.specialist_routing
    assert "HP-LOAN-RED3" in r.hardship.eligible_programs
    from decisioning.actions import pressure

    assert pressure(r.action) <= 1
    ids = {t.rule_id for t in r.rule_trace}
    assert {x["id"] for x in load_rules().rules} <= ids and "HS-RESTRICT-01" in ids
    assert r.incumbent_action == "sms_payment_link"
    assert r.requires_approval in ("team_lead", "supervisor")
    assert len(r.explanation) > 50 and r.alternatives


@pytest.mark.parametrize("where,action", [
    ("list_contains(g.contact_restrictions, 'cease') AND len(g.contact_restrictions) = 1", "stop_contact"),
    ("list_contains(g.contact_restrictions, 'representative_only') AND len(g.contact_restrictions) = 1",
     "route_to_representative"),
    ("list_contains(g.contact_restrictions, 'insolvency_stay')", "route_to_representative"),
    ("c.dispute_status = 'open' AND len(g.contact_restrictions) = 1", "dispute_investigation"),
])
def test_routing_cases_from_the_data(con, where, action):
    from decisioning.nba import recommend

    cid = _case_with(con, where)
    assert cid, where
    assert recommend(cid).action == action


def test_api_serves_the_real_recommendation():
    from fastapi.testclient import TestClient

    from api.main import app

    r = TestClient(app).get(f"/nba/{DEMO_CASE}")
    assert r.status_code == 200
    body = r.json()
    assert body["is_placeholder"] is False and body["rule_trace"] and body["explanation"]


def test_unknown_case_is_a_safe_no_op():
    from decisioning.nba import recommend

    r = recommend("CS-DOES-NOT-EXIST")
    assert r.action == "no_contact_wait" and r.confidence_flag == "low"


def test_learned_timing_matches_the_data():
    from decisioning.timing import rpc_by_hour

    wk = rpc_by_hour()["weekday"]
    evening = sum(wk[h][0] for h in (17, 18)) / 2
    morning = sum(wk[h][0] for h in (9, 10)) / 2
    assert evening > morning + 0.15


def test_policy_invariants_on_a_sample_of_open_cases(con):
    from decisioning.actions import ACTIONS
    from decisioning.context import load_case_context
    from decisioning.nba import decide
    from decisioning.timing import rpc_by_hour

    p = paths()
    ids = [r[0] for r in con.execute(
        f"SELECT case_id FROM {_q(p['case_360'])} WHERE is_open ORDER BY hash(case_id) LIMIT 40").fetchall()]
    rates = rpc_by_hour()
    for cid in ids:
        ctx = load_case_context(cid)
        d = decide(ctx, rpc_rates=rates)
        a = d.chosen.action
        blocked = {b.action for b in d.guardrail.blocked + d.safeguard.blocked}
        assert a not in blocked or a == "no_contact_wait", (cid, a)
        restr = set(ctx["contact_restrictions"])
        if restr & {"cease", "insolvency_stay", "deceased", "representative_only"}:
            assert not ACTIONS[a].customer_contact, (cid, a, restr)
        if d.safeguard.active:
            assert ACTIONS[a].pressure <= 2, (cid, a)
        if ACTIONS[a].channel == "call":
            w = d.chosen.window
            assert w.start_local >= "07:00" and w.end_local <= "21:00", (cid, w)


def test_batch_context_loader_equals_single_case_loader(con):
    """The nightly batch and the real-time card share one definition: load_case_contexts == load_case_context."""
    from decisioning.context import load_case_context, load_case_contexts

    ids = [r[0] for r in con.execute(f"""SELECT case_id FROM {_q(paths()['case_360'])}
                                         ORDER BY hash(case_id) LIMIT 40""").fetchall()] + [DEMO_CASE]
    batch = load_case_contexts(ids)
    assert set(batch) == set(ids)
    for cid in ids[:15] + [DEMO_CASE]:
        assert load_case_context(cid) == batch[cid], cid


def test_model_scorer_keeps_hardship_monotone(con):
    """With the trained models ranking actions, turning a hardship signal on never raises the recommended pressure."""
    from decisioning.actions import pressure
    from decisioning.context import load_case_contexts
    from decisioning.nba import HARDSHIP_KEYS_OFF, decide, online_features
    from decisioning.safeguard import load_programs
    from decisioning.scorer import models_available
    from decisioning.timing import rpc_by_hour

    if not models_available():
        pytest.skip("models not trained (make train)")
    ids = [r[0] for r in con.execute(f"""SELECT case_id FROM {_q(paths()['case_360'])} WHERE is_open
                                         ORDER BY hash(case_id) LIMIT 80""").fetchall()]
    rates, programs = rpc_by_hour(), load_programs()
    checked = 0
    for cid, ctx in load_case_contexts(ids).items():
        ctx["_features"] = online_features(cid)
        if not ctx["_features"]:
            continue
        off = {**ctx, **HARDSHIP_KEYS_OFF}
        on = {**off, "case_hardship_flag": True, "case_hardship_source": "agent_coded"}
        p_off = pressure(decide(off, programs=programs, rpc_rates=rates).chosen.action)
        p_on = pressure(decide(on, programs=programs, rpc_rates=rates).chosen.action)
        p_real = pressure(decide(ctx, programs=programs, rpc_rates=rates).chosen.action)
        assert p_on <= p_off and p_real <= p_off, cid
        checked += 1
    assert checked >= 50
