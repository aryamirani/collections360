# ruff: noqa: DTZ001  (decision times are naive customer-local datetimes by design)
"""Layer 4 rule-only NBA baseline: routing, least-pressure-sufficient pick, hardship, approvals, explanation and the
NBAResponse shape (synthetic contexts, no data needed)."""

from datetime import date, datetime

import pytest

from api.schemas import ACTION_CATALOGUE, NBAResponse
from decisioning.actions import ACTIONS
from decisioning.context import make_context
from decisioning.nba import ScoredAction, decide, register_scorer, score_actions, stage_target, to_response
from decisioning.safeguard import _program_from_row

MON_9 = datetime(2026, 9, 28, 9, 0)
PROGRAMS = [_program_from_row({
    "program_id": "HP-CARD-MIN", "program_name": "Reduced minimum payment", "product_types": '["card"]',
    "min_hardship_level": "possible", "max_dpd": 90, "min_months_on_book": 6, "max_uses_12m": 1,
    "excludes_insolvency": "true", "excludes_broken_plan_90d": "true", "requires_income_evidence": "false",
    "duration_months": 3, "approver_level": "agent"})]


def nba(**overrides):
    return decide(make_context(**overrides), MON_9, programs=PROGRAMS)


def resp(**overrides) -> NBAResponse:
    return to_response(nba(**overrides))


# ------------------------------------------------------------------------------------------- routing


@pytest.mark.parametrize("overrides,action,approval", [
    ({"contact_restrictions": ["cease"]}, "stop_contact", "supervisor"),
    ({"deceased_flag": True}, "stop_contact", "supervisor"),
    ({"credit_counselling_agency_flag": True}, "route_to_representative", "none"),
    ({"bankruptcy_flag": True}, "route_to_representative", "none"),
    ({"dispute_status": "open"}, "dispute_investigation", "none"),
    ({"contact_restrictions": ["fraud_review"]}, "dispute_investigation", "none"),
])
def test_routing_rules_win(overrides, action, approval):
    d = nba(**overrides)
    assert d.chosen.action == action and d.routed_by
    assert d.requires_approval == approval
    r = to_response(d)
    assert d.routed_by in r.explanation


# ------------------------------------------------------------------------------------------- stage heuristic


def test_open_promise_means_wait():
    d = nba(current_ptp_due_date=date(2026, 10, 10), promises_open=1, current_ptp_amount=200.0, current_dpd=40)
    assert d.chosen.action == "no_contact_wait"
    assert "promised" in to_response(d).explanation


def test_promise_due_soon_gets_a_light_reminder():
    d = nba(current_ptp_due_date=date(2026, 9, 29), promises_open=1, current_dpd=40)
    assert d.chosen.pressure == 1


def test_early_stage_uses_a_digital_nudge_on_the_preferred_channel():
    d = nba(current_dpd=10, preferred_channel="sms")
    assert d.chosen.pressure == 1 and d.chosen.channel == "sms"
    assert nba(current_dpd=10, preferred_channel="email").chosen.action == "email_payment_link"


def test_early_stage_ignored_nudges_escalate_one_step():
    assert nba(current_dpd=20, digital_nudges_14d=3, digital_engaged_14d=0).chosen.pressure == 2


def test_mid_stage_calls_and_late_stage_uses_a_senior_agent():
    assert nba(current_dpd=60).chosen.channel == "call" and nba(current_dpd=60).chosen.pressure == 3
    assert nba(current_dpd=130).chosen.action == "escalate_senior_agent"


def test_evening_call_when_the_customer_prefers_evenings():
    assert nba(current_dpd=60, preferred_contact_window_start="18:00").chosen.action == "call_evening"


def test_blocked_calls_never_jump_to_a_final_demand():
    d = nba(current_dpd=60, consent_call=False)
    assert d.chosen.pressure <= 3
    assert d.chosen.action not in ("final_demand_letter", "legal_referral", "offer_settlement")
    assert d.chosen.channel != "call"


def test_settlement_and_legal_are_never_auto_picked():
    for dpd in (5, 60, 150, 200):
        assert nba(current_dpd=dpd).chosen.action not in ("offer_settlement", "legal_referral", "final_demand_letter")


def test_hardship_skilled_call_only_for_hardship_cases():
    assert nba(current_dpd=60).chosen.action != "refer_hardship_specialist"


def test_stage_target_without_dpd_uses_queue():
    assert stage_target(make_context(current_dpd=None, queue="late_stage")).pressure == 4


def test_closed_case_waits():
    assert nba(is_open=False, case_status="closed").chosen.action == "no_contact_wait"


# ------------------------------------------------------------------------------------------- hardship and approvals


def test_hardship_case_gets_a_supportive_action_and_approval():
    d = nba(current_dpd=60, primary_product="card", case_hardship_flag=True, case_hardship_source="agent_coded")
    assert d.chosen.action in ("offer_hardship_plan", "refer_hardship_specialist")
    assert d.chosen.pressure <= 1 and d.requires_approval in ("team_lead", "supervisor")
    r = to_response(d)
    assert r.hardship.flag and r.hardship.safeguard_applied and r.hardship.specialist_routing
    assert r.hardship.eligible_programs == ["HP-CARD-MIN"]
    assert "POL-COLL-004" in r.explanation and "HP-CARD-MIN" in r.explanation


def test_hardship_with_open_promise_waits_and_still_routes():
    d = nba(current_dpd=40, current_ptp_due_date=date(2026, 10, 14), promises_open=1, case_hardship_flag=True)
    assert d.chosen.action == "no_contact_wait"
    assert to_response(d).hardship.specialist_routing


def test_complaint_needs_team_lead():
    d = nba(current_dpd=60, complaint_flag=True)
    assert d.chosen.channel == "call" and d.requires_approval == "team_lead"


# ------------------------------------------------------------------------------------------- response shape


def test_response_is_a_complete_nba_card():
    r = resp(current_dpd=60, consent_sms=False, nba_recommendation_last="sms_payment_link")
    assert isinstance(r, NBAResponse) and not r.is_placeholder and r.model_version is None
    assert r.action in ACTION_CATALOGUE and r.channel == ACTIONS[r.action].channel
    assert len(r.explanation) > 40 and "GR-CONSENT-SMS-01" in r.explanation
    ids = {t.rule_id for t in r.rule_trace}
    assert "GR-STAY-01" in ids and "HS-RESTRICT-01" in ids and "NB-DNCL-01" in ids
    assert any(b.rule_id == "GR-CONSENT-SMS-01" for b in r.blocked_actions)
    assert r.alternatives and all(a.why_not for a in r.alternatives)
    assert any(a.why_not.startswith("Blocked by GR-CONSENT-SMS-01") for a in r.alternatives)
    assert r.incumbent_action == "sms_payment_link"
    assert r.rule_version.startswith("contact ") and r.feature_snapshot_id.startswith("ctx-")
    assert r.timing.start_local and r.timing.time_zone == "America/Toronto"
    assert 1 <= len(r.reasons) <= 3


def test_extension_actions_are_registered_in_the_catalogue():
    for a in ("route_to_representative", "dispute_investigation", "complaint_escalation"):
        assert ACTION_CATALOGUE[a]["pressure"] == 0


def test_scorer_seam_can_be_swapped_and_restored():
    def prefer_email(ctx, allowed):
        return [ScoredAction(a.action, a.channel, a.window, a.pressure, 1.0 if a.action == "email_payment_link"
                             else 0.0, method="test") for a in allowed if a.action not in ("stop_contact",)]

    register_scorer(prefer_email)
    try:
        assert nba(current_dpd=60).chosen.action == "email_payment_link"
    finally:
        register_scorer(None)
    assert nba(current_dpd=60).chosen.channel == "call"
    scored = score_actions(make_context(current_dpd=60), [])
    assert scored == []


# ------------------------------------------------------------------------------------------- learned timing

RATES = {"weekday": {h: (0.6 if 17 <= h <= 19 else 0.3, 1000) for h in range(8, 21)},
         "weekend": {h: (0.5, 1000) for h in range(8, 21)}}


def test_learned_timing_prefers_the_best_slot_and_narrows_the_window():
    d = decide(make_context(current_dpd=60), MON_9, programs=PROGRAMS, rpc_rates=RATES)
    assert d.chosen.action == "call_evening"
    assert (d.chosen.window.start_local, d.chosen.window.end_local) == ("17:00", "19:00")
    r = to_response(d)
    assert any(x.code == "R_BEST_HOUR" for x in r.reasons) and "60%" in r.explanation


def test_customer_stated_window_beats_learned_timing():
    d = decide(make_context(current_dpd=60, preferred_contact_window_start="09:00"), MON_9, programs=PROGRAMS,
               rpc_rates=RATES)
    assert d.chosen.action == "call_daytime"


def test_without_learned_rates_the_full_window_is_kept():
    d = nba(current_dpd=60)
    assert d.chosen.window.start_local == "09:00"


def test_text_cease_request_needs_supervisor_before_contact():
    d = nba(current_dpd=60, contact_restrictions=["cease_requested_text"])
    assert d.chosen.channel == "call" and d.requires_approval == "supervisor"
    assert "cease request" in to_response(d).explanation
