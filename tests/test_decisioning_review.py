# ruff: noqa: DTZ001  (decision times are naive customer-local datetimes by design)
"""Layer 4 part 2 without data: kill-switch, greedy allocation under capacity, the team-lead approval gate on
automated messages, the supervisor queue and replay comparison (synthetic plans, temporary decision log)."""

import json
from datetime import datetime

import pandas as pd
import pytest

from api.schemas import DecisionCreate
from decisioning import killswitch, nightly, plan, review
from decisioning.actions import pressure
from decisioning.context import make_context
from decisioning.nba import decide, incumbent_scores, to_response
from decisioning.replay import _norm

MON_9 = datetime(2026, 9, 28, 9, 0)


@pytest.fixture
def tmp_log(tmp_path, monkeypatch):
    monkeypatch.setenv("C360_DECISIONS_DIR", str(tmp_path))
    monkeypatch.setenv("C360_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


# ------------------------------------------------------------------------------------------- kill-switch


def test_killswitch_serves_the_incumbent_when_allowed():
    ctx = make_context(current_dpd=45, incumbent_action="sms_payment_link", _killswitch=True)
    d = decide(ctx, MON_9, programs=[])
    assert d.chosen.action == "sms_payment_link" and d.chosen.method == "incumbent"
    r = to_response(d)
    assert r.model_version == "killswitch:incumbent" and r.confidence_flag == "low"


def test_killswitch_never_bypasses_the_guardrail_or_hardship():
    blocked = make_context(current_dpd=45, incumbent_action="call_evening", contact_restrictions=["cease"],
                           _killswitch=True)
    assert decide(blocked, MON_9, programs=[]).chosen.action == "stop_contact"
    hard = make_context(current_dpd=120, incumbent_action="escalate_senior_agent", case_hardship_flag=True,
                        case_hardship_source="agent_coded", _killswitch=True)
    off = make_context(current_dpd=120, incumbent_action="escalate_senior_agent", _killswitch=True)
    assert pressure(decide(hard, MON_9, programs=[]).chosen.action) <= pressure(decide(off, MON_9,
                                                                                       programs=[]).chosen.action)
    assert pressure(decide(hard, MON_9, programs=[]).chosen.action) <= 2


def test_incumbent_scorer_falls_back_to_the_baseline_for_unknown_actions():
    ctx = make_context(current_dpd=45, incumbent_action="something_new")
    from decisioning.guardrail import evaluate

    g = evaluate(ctx, None, MON_9)
    assert incumbent_scores(ctx, g.allowed)[0].method == "rule_heuristic"


def test_killswitch_state_needs_a_reason_and_is_logged(tmp_log):
    with pytest.raises(ValueError):
        killswitch.set_state(True, "mr-1", " ")
    killswitch.set_state(True, "mr-1", "calibration drift")
    assert killswitch.state()["enabled"] is True
    killswitch.set_state(False, "mr-1", "fixed")
    assert killswitch.state()["enabled"] is False
    assert [h["enabled"] for h in killswitch.history()] == [False, True]


# ------------------------------------------------------------------------------------------- allocation


def _plan_rows():
    alt_digital = json.dumps([{"action": "sms_payment_link", "channel": "sms", "start": "09:00", "end": "21:00"}])
    rows = [
        {"case_id": "A", "team_id": "T1", "channel": "call", "action": "call_evening", "start_local": "17:00",
         "end_local": "19:00", "expected_value_cad": 50.0, "routed_by": None, "requires_approval": "none",
         "alternatives_json": alt_digital},
        {"case_id": "B", "team_id": "T1", "channel": "call", "action": "call_evening", "start_local": "17:00",
         "end_local": "19:00", "expected_value_cad": 40.0, "routed_by": None, "requires_approval": "none",
         "alternatives_json": alt_digital},
        {"case_id": "C", "team_id": "T1", "channel": "call", "action": "call_evening", "start_local": "17:00",
         "end_local": "19:00", "expected_value_cad": 30.0, "routed_by": None, "requires_approval": "none",
         "alternatives_json": "[]"},
        {"case_id": "D", "team_id": "T1", "channel": "none", "action": "route_to_representative",
         "start_local": None, "end_local": None, "expected_value_cad": None, "routed_by": "GR-REP-01",
         "requires_approval": "none", "alternatives_json": "[]"},
        {"case_id": "E", "team_id": "T1", "channel": "email", "action": "email_payment_link", "start_local": None,
         "end_local": None, "expected_value_cad": 5.0, "routed_by": None, "requires_approval": "none",
         "alternatives_json": "[]"},
        {"case_id": "F", "team_id": "T1", "channel": "none", "action": "offer_hardship_plan", "start_local": None,
         "end_local": None, "expected_value_cad": None, "routed_by": None, "requires_approval": "supervisor",
         "alternatives_json": "[]"},
    ]
    return pd.DataFrame(rows)


def test_greedy_allocation_respects_capacity_and_falls_back():
    cap = {"call_band": {"08-12": 10, "12-17": 10, "17-21": 10}, "message": {"sms": 5, "email": 5},
           "team_calls": {"T1": 10}, "team_evening": {"T1": 1}}
    out = nightly.allocate(_plan_rows(), cap).set_index("case_id")
    assert out.loc["A", "allocation"] == "planned"  # highest value gets the one evening slot
    assert out.loc["B", "allocation"] == "planned_other_slot"  # same call, daytime band
    assert (out.loc["B", "start_local"], out.loc["B", "end_local"]) == ("12:00", "17:00")
    assert out.loc["C", "allocation"] == "planned_other_slot"


def test_allocation_falls_back_then_defers_when_no_call_slot_is_left():
    cap = {"call_band": {"08-12": 0, "12-17": 0, "17-21": 10}, "message": {"sms": 5, "email": 5},
           "team_calls": {"T1": 10}, "team_evening": {"T1": 1}}
    out = nightly.allocate(_plan_rows(), cap).set_index("case_id")
    assert out.loc["A", "allocation"] == "planned"
    assert out.loc["B", "allocation"] == "planned_fallback" and out.loc["B", "planned_action"] == "sms_payment_link"
    assert out.loc["C", "allocation"] == "deferred_capacity"
    assert out.loc["D", "allocation"] == "route"
    assert out.loc["E", "review_status"] == "pending_team_lead"
    assert out.loc["B", "review_status"] == "pending_team_lead"  # automated message after fallback
    assert out.loc["A", "review_status"] == "ready_for_agent"
    assert out.loc["F", "review_status"] == "awaiting_supervisor"


def test_band_mapping():
    assert [nightly._band(s) for s in ("07:00", "09:30", "12:00", "16:59", "17:00", "20:30")] == \
        ["08-12", "08-12", "12-17", "12-17", "17-21", "17-21"]


# ------------------------------------------------------------------------------------------- approval gate


@pytest.fixture
def team_plan_file(tmp_log, monkeypatch):
    cap = {"call_band": {}, "message": {}, "team_calls": {}, "team_evening": {}}
    df = nightly.allocate(_plan_rows(), cap)
    df.insert(0, "plan_id", "PLAN-T1-20260928")
    for c in ("planned_channel", "action_label", "agent_id", "queue", "hardship_safeguard", "cost_cad"):
        if c not in df:
            df[c] = None
    df["planned_channel"] = df["planned_channel"].fillna(df["channel"])
    df["action_label"] = df["action"]
    df["hardship_safeguard"] = df["case_id"] == "F"
    p = nightly.plan_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def test_messages_are_held_until_the_team_lead_approves(team_plan_file):
    from api import decision_log

    rows = {r["case_id"]: r for r in plan.nightly_plan("T1")}
    assert rows["E"]["approval_status"] == "held_until_team_lead"
    assert rows["A"]["approval_status"] == "ready_for_agent"
    decision_log.append(DecisionCreate(stage="team_lead", role="team_lead", user_id="lead-T1",
                                       subject_type="nightly_plan", plan_id="PLAN-T1-20260928", decision="reject",
                                       reason="too many emails"))
    assert {r["case_id"]: r for r in plan.nightly_plan("T1")}["E"]["approval_status"] == "held_sent_back"
    decision_log.append(DecisionCreate(stage="team_lead", role="team_lead", user_id="lead-T1",
                                       subject_type="nightly_plan", plan_id="PLAN-T1-20260928", decision="accept"))
    assert {r["case_id"]: r for r in plan.nightly_plan("T1")}["E"]["approval_status"] == "approved_to_send"
    assert plan.summary("T1")["approval"]["status"] == "approved"


def test_supervisor_queue_from_plan_and_agent_changes(team_plan_file):
    from api import decision_log

    q = review.supervisor_queue()
    assert [(i["case_id"], i["approval_type"]) for i in q] == [("F", "hardship_plan")]
    decision_log.append(DecisionCreate(stage="agent", role="agent", user_id="AG-1", case_id="A", decision="modify",
                                       reason="customer asked to settle", final_action="offer_settlement",
                                       recommended_action="call_evening"))
    q = review.supervisor_queue()
    assert q[0]["case_id"] == "A" and q[0]["approval_type"] == "settlement" and q[0]["source"] == "agent_change"
    decision_log.append(DecisionCreate(stage="supervisor", role="supervisor", user_id="sup", case_id="F",
                                       subject_type="hardship_plan", decision="accept"))
    assert [i["case_id"] for i in review.supervisor_queue()] == ["A"]
    rows = {r["case_id"]: r for r in plan.nightly_plan("T1")}
    assert rows["F"]["approval_status"] == "supervisor_approved"


def test_approval_types_are_decision_log_subjects():
    from typing import get_args

    subjects = set(get_args(DecisionCreate.model_fields["subject_type"].annotation))
    for a in ("offer_hardship_plan", "offer_settlement", "legal_referral", "stop_contact", "call_evening"):
        assert review.approval_type(a) in subjects


# ------------------------------------------------------------------------------------------- replay


def test_replay_ignores_run_ids_but_not_decisions():
    a = {"scores": {"p_cure": 0.123456}, "expected_value_cad": 10.004,
         "reasons": [{"code": "R_X", "text": "t", "contribution": 0.1}]}
    b = {"scores": {"p_cure": 0.12346}, "expected_value_cad": 10.0,
         "reasons": [{"code": "R_X", "text": "t", "contribution": 0.2}]}
    assert all(_norm(f, a[f]) == _norm(f, b[f]) for f in a)
    assert _norm("reasons", [{"code": "R_X", "text": "t"}]) != _norm("reasons", [{"code": "R_Y", "text": "t"}])


def test_replay_of_a_placeholder_is_not_a_match():
    from decisioning.replay import replay_nba

    assert replay_nba({"case_id": "CS-1", "is_placeholder": True})["match"] is False


def test_env_override_forces_the_killswitch_off(tmp_log, monkeypatch):
    killswitch.set_state(True, "mr-1", "drift")
    monkeypatch.setenv("C360_KILLSWITCH", "0")
    assert killswitch.state()["enabled"] is False
    monkeypatch.setenv("C360_KILLSWITCH", "1")
    killswitch.set_state(False, "mr-1", "fixed")
    assert killswitch.state()["enabled"] is True


def test_supervisor_decision_on_another_item_does_not_release_the_plan_item(team_plan_file):
    from api import decision_log

    decision_log.append(DecisionCreate(stage="supervisor", role="supervisor", user_id="sup", case_id="F",
                                       subject_type="settlement", decision="accept"))
    assert {r["case_id"]: r for r in plan.nightly_plan("T1")}["F"]["approval_status"] == "awaiting_supervisor"


def test_killswitch_never_offers_a_hardship_plan_without_hardship():
    ctx = make_context(current_dpd=45, incumbent_action="hardship_review", _killswitch=True)
    d = decide(ctx, MON_9, programs=[])
    assert d.chosen.action != "offer_hardship_plan"


def test_a_hardship_plan_always_needs_at_least_its_own_approval():
    from decisioning.nba import incumbent_action_key

    assert incumbent_action_key("offer_hardship_plan") == "offer_hardship_plan"
    assert incumbent_action_key("hardship_review") == "offer_hardship_plan"
    assert incumbent_action_key("unknown_thing") is None


def test_deferred_items_are_never_released(team_plan_file):
    cap = {"call_band": {"08-12": 0, "12-17": 0, "17-21": 0}, "message": {"sms": 0, "email": 0},
           "team_calls": {"T1": 0}, "team_evening": {"T1": 0}}
    out = nightly.allocate(_plan_rows(), cap).set_index("case_id")
    assert out.loc["C", "review_status"] == "deferred" and out.loc["E", "review_status"] == "deferred"


def test_fallback_rows_carry_the_new_action_label_and_cost():
    cap = {"call_band": {"08-12": 0, "12-17": 0, "17-21": 10}, "message": {"sms": 5, "email": 5},
           "team_calls": {"T1": 10}, "team_evening": {"T1": 1}}
    rows = _plan_rows().assign(action_label="x", cost_cad=2.4, p_response=0.2)
    out = nightly.allocate(rows, cap).set_index("case_id")
    assert out.loc["B", "planned_action"] == "sms_payment_link"
    assert out.loc["B", "action_label"] == "SMS with a payment link" and out.loc["B", "cost_cad"] < 0.1
