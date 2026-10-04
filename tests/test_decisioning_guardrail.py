# ruff: noqa: DTZ001  (decision times are naive customer-local datetimes by design)
"""Layer 4 guardrail: one unit test per contact rule (synthetic contexts, no data needed).

`TRIGGERS` holds, for every rule id in governance/policy_rules/contact_rules.yaml, a context that makes the rule
fire; `test_every_rule_fires` checks the set matches the YAML exactly, so adding a rule without a test fails CI.
The detailed tests below check each rule's effect (what is blocked, routed, modified or moved).
"""

from datetime import datetime

import pytest

from api.schemas import BlockedAction, RuleTraceItem
from decisioning.actions import ACTIONS
from decisioning.context import make_context
from decisioning.guardrail import EVALUATORS, evaluate, load_rules
from governance import tags

MON_9 = datetime(2026, 9, 28, 9, 0)  # snapshot day, a Monday
SUN_9 = datetime(2026, 9, 27, 9, 0)
WED_HOLIDAY = datetime(2026, 9, 30, 9, 0)  # National Day for Truth and Reconciliation

TRIGGERS = {
    "GR-STAY-01": ({"contact_restrictions": ["insolvency_stay"]}, MON_9, "blocked"),
    "GR-DECEASED-01": ({"deceased_flag": True}, MON_9, "blocked"),
    "GR-REP-01": ({"credit_counselling_agency_flag": True}, MON_9, "blocked"),
    "GR-CEASE-01": ({"contact_restrictions": ["cease"]}, MON_9, "blocked"),
    "GR-CEASE-REVIEW-01": ({"contact_restrictions": ["cease_requested_text"]}, MON_9, "modified"),
    "GR-DISPUTE-01": ({"dispute_status": "open"}, MON_9, "blocked"),
    "GR-FRAUD-01": ({"contact_restrictions": ["fraud_review"]}, MON_9, "blocked"),
    "GR-COMPLAINT-01": ({"complaint_flag": True}, MON_9, "modified"),
    "GR-DNC-01": ({"internal_do_not_call_flag": True}, MON_9, "blocked"),
    "GR-CONSENT-CALL-01": ({"consent_call": False}, MON_9, "blocked"),
    "GR-CONSENT-SMS-01": ({"consent_sms": False}, MON_9, "blocked"),
    "GR-CONSENT-EMAIL-01": ({"consent_email": False}, MON_9, "blocked"),
    "GR-CONSENT-PUSH-01": ({"consent_push": False}, MON_9, "blocked"),
    "GR-AUTODIAL-01": ({"consent_autodialer": False}, MON_9, "modified"),
    "GR-REACH-01": ({"has_phone": False}, MON_9, "blocked"),
    "GR-DATA-EMAIL-01": ({"email_invalid_flag": True}, MON_9, "blocked"),
    "GR-HOURS-01": ({}, datetime(2026, 9, 28, 22, 30), "modified"),
    "GR-SUNDAY-01": ({"sunday_contact_permitted": False}, SUN_9, "modified"),
    "GR-HOLIDAY-01": ({}, WED_HOLIDAY, "modified"),
    "GR-CAP-01": ({"recent_attempts_local": [datetime(2026, 9, 23, 10), datetime(2026, 9, 25, 11),
                                             datetime(2026, 9, 27, 18)]}, MON_9, "blocked"),
    "GR-VOICEMAIL-01": ({"voicemail_permitted": False}, MON_9, "modified"),
    "GR-WORK-01": ({"contact_at_work_permitted": False}, MON_9, "modified"),
    "GR-LANG-01": ({"preferred_language": "FR"}, MON_9, "modified"),
    "NB-DNCL-01": ({"national_dncl_flag": True}, MON_9, "pass"),
    "NB-CASL-01": ({"casl_express_consent_email": False}, MON_9, "pass"),
}


def run(now=MON_9, candidates=None, **overrides):
    return evaluate(make_context(**overrides), candidates, now)


def outcome(res, rule_id):
    return next(t for t in res.trace if t.rule_id == rule_id).outcome


def blocked_by(res, rule_id):
    return {b.action for b in res.blocked if b.rule_id == rule_id}


# ------------------------------------------------------------------------------------------- rule book


def test_rule_book_is_versioned_and_owned_by_compliance():
    rb = load_rules()
    assert rb.owner == "Compliance"
    assert rb.rule_version
    ids = [r["id"] for r in rb.rules]
    assert len(ids) == len(set(ids))
    for r in rb.rules:
        assert r["kind"] in EVALUATORS, r["id"]
        assert r["citation"]["doc_id"] and r["citation"]["section"], r["id"]
        assert r.get("columns"), r["id"]
        assert r["effect"]["type"] in ("block", "route", "require_approval", "modify", "time", "none"), r["id"]
        assert r.get("reason"), r["id"]


def test_citations_use_current_policy_versions():
    current = {"POL-COLL-001": "3.0", "POL-COLL-004": "4.2", "POL-COLL-007": "2.0", "PRC-COLL-012": "1.4",
               "REG-SUM-001": "2026.1", "REG-SUM-001-QC": "2026.1"}
    for r in load_rules().rules:
        for c in (r["citation"], r.get("also_cites") or {}):
            if c.get("doc_id") in current:
                assert str(c["version"]) == current[c["doc_id"]], r["id"]


def test_rules_never_read_protected_or_proxy_columns():
    for r in load_rules().rules:
        for col in r["columns"]:
            if " " in col or col.endswith("*"):
                continue
            table, _, name = col.rpartition(".")
            entry = tags.lookup(table or None, name)
            assert not tags.is_blocked(entry), f"{r['id']} reads {col} ({entry})"


def test_every_rule_fires():
    assert set(TRIGGERS) == {r["id"] for r in load_rules().rules}


@pytest.mark.parametrize("rule_id", sorted(TRIGGERS))
def test_rule_triggers(rule_id):
    overrides, now, expected = TRIGGERS[rule_id]
    res = run(now, **overrides)
    assert outcome(res, rule_id) == expected, [t for t in res.trace if t.rule_id == rule_id]
    # and in the permissive baseline the rule does not fire
    base = run(now if rule_id not in ("GR-HOURS-01", "GR-SUNDAY-01", "GR-HOLIDAY-01") else MON_9)
    assert outcome(base, rule_id) in ("pass", "not_applicable")


def test_permissive_context_blocks_nothing():
    res = run()
    assert res.blocked == []
    assert set(res.allowed_actions()) == set(ACTIONS)
    assert res.routes == []
    assert all(t.outcome in ("pass", "not_applicable") for t in res.trace)


# ------------------------------------------------------------------------------------------- hard stops


@pytest.mark.parametrize("overrides", [{"contact_restrictions": ["insolvency_stay"]}, {"bankruptcy_flag": True},
                                       {"consumer_proposal_flag": True}, {"insolvency_hold_flag": True},
                                       {"case_status": "insolvency_hold"}])
def test_stay_stops_all_collection_and_routes_to_trustee(overrides):
    res = run(**overrides)
    assert all(ACTIONS[a].kind == "internal" for a in res.allowed_actions())
    assert {"call_daytime", "sms_payment_link", "send_letter", "legal_referral",
            "refer_hardship_specialist"} <= blocked_by(res, "GR-STAY-01")
    assert res.routes[0] == ("route_to_representative", "GR-STAY-01")


def test_deceased_stops_contact():
    res = run(deceased_hold_flag=True)
    assert res.routes[0] == ("stop_contact", "GR-DECEASED-01")
    assert "final_demand_letter" in blocked_by(res, "GR-DECEASED-01")
    assert res.max_pressure() == 0


def test_cease_blocks_calls_texts_emails_push_but_letters_continue():
    res = run(cease_contact_flag=True)
    blocked = blocked_by(res, "GR-CEASE-01")
    assert {a for a, s in ACTIONS.items() if s.channel in ("call", "sms", "email", "push")} == blocked
    assert res.is_allowed("send_letter")
    assert res.routes[0] == ("stop_contact", "GR-CEASE-01")


@pytest.mark.parametrize("flag", ["credit_counselling_agency_flag", "legal_representative_flag",
                                  "third_party_rep_flag"])
def test_representative_only_routes_to_representative(flag):
    res = run(**{flag: True})
    assert not any(ACTIONS[a].customer_contact for a in res.allowed_actions())
    assert res.routes[0] == ("route_to_representative", "GR-REP-01")


def test_representative_wins_over_cease_when_both():
    res = run(contact_restrictions=["cease", "representative_only"])
    assert res.routes[0][0] == "route_to_representative"


def test_dispute_pauses_payment_requests_only():
    res = run(dispute_status="open", dispute_flag=True)
    assert {"sms_payment_link", "call_daytime", "offer_payment_plan", "final_demand_letter"} <= \
        blocked_by(res, "GR-DISPUTE-01")
    assert res.is_allowed("refer_hardship_specialist")  # supportive call, not a payment request
    assert res.routes[0] == ("dispute_investigation", "GR-DISPUTE-01")
    assert outcome(run(dispute_status="resolved_bank"), "GR-DISPUTE-01") == "pass"


def test_fraud_review_pauses_payment_requests():
    res = run(fraud_victim_flag=True)
    assert "email_payment_link" in blocked_by(res, "GR-FRAUD-01")
    assert res.routes[0] == ("dispute_investigation", "GR-FRAUD-01")


def test_complaint_requires_team_lead_approval_for_contact():
    res = run(complaint_flag=True)
    assert res.is_allowed("call_daytime")
    assert res.approval_for("call_daytime")[0] == "team_lead"
    assert res.approval_for("no_contact_wait")[0] == "none"


# ------------------------------------------------------------------------------------------- consents


def test_internal_dnc_blocks_calls_only():
    res = run(contact_restrictions=["internal_do_not_call"])
    assert blocked_by(res, "GR-DNC-01") == {a for a, s in ACTIONS.items() if s.channel == "call"}
    assert res.is_allowed("sms_payment_link")


def test_call_consent_missing_counts_as_no_consent():
    assert "call_daytime" in blocked_by(run(consent_call=None), "GR-CONSENT-CALL-01")


def test_mobile_call_consent_only_matters_for_mobile_numbers():
    assert "call_evening" in blocked_by(run(consent_call_mobile=False), "GR-CONSENT-CALL-01")
    res = run(consent_call_mobile=False, primary_phone_type="landline")
    assert res.is_allowed("call_evening")


@pytest.mark.parametrize("field,channel,rule", [("consent_sms", "sms", "GR-CONSENT-SMS-01"),
                                                ("consent_email", "email", "GR-CONSENT-EMAIL-01"),
                                                ("consent_push", "push", "GR-CONSENT-PUSH-01")])
def test_channel_consents(field, channel, rule):
    res = run(**{field: False})
    assert blocked_by(res, rule) == {a for a, s in ACTIONS.items() if s.channel == channel}


def test_bounced_email_is_blocked():
    assert "email_payment_link" in blocked_by(run(email_bounce_flag=True), "GR-CONSENT-EMAIL-01")


def test_no_autodialer_consent_means_manual_dial():
    res = run(consent_autodialer=False)
    call = res.get("call_daytime")
    assert call is not None and any("dial manually" in m for m in call.modifications)
    assert not any("dial" in m for m in res.get("sms_payment_link").modifications)


def test_no_phone_blocks_call_and_sms():
    res = run(has_phone=False)
    assert {"call_daytime", "sms_payment_link"} <= blocked_by(res, "GR-REACH-01")
    assert res.is_allowed("email_payment_link")


# ------------------------------------------------------------------------------------------- time


def test_hours_after_close_moves_calls_to_next_morning():
    res = run(datetime(2026, 9, 28, 22, 30))
    w = res.get("call_daytime").window
    assert (str(w.day), w.start_local, w.end_local) == ("2026-09-29", "07:00", "17:00")


def test_hours_use_customer_window_but_never_wider_than_policy():
    res = run(datetime(2026, 9, 28, 6, 0), permitted_call_start_local="08:30", permitted_call_end_local="23:30")
    w = res.get("call_evening").window
    assert (w.start_local, w.end_local) == ("17:00", "21:00")
    assert res.get("call_daytime").window.start_local == "08:30"


def test_hours_window_starts_at_decision_time():
    w = run(datetime(2026, 9, 28, 10, 2)).get("call_daytime").window
    assert (str(w.day), w.start_local) == ("2026-09-28", "10:05")


def test_time_zone_falls_back_to_province():
    res = run(time_zone=None, province_code="NL")
    assert res.time_zone == "America/St_Johns"


def test_sunday_permitted_limits_calls_to_afternoon():
    w = run(SUN_9).get("call_daytime").window
    assert (str(w.day), w.start_local, w.end_local) == ("2026-09-27", "13:00", "17:00")


def test_sunday_not_permitted_moves_to_monday():
    w = run(SUN_9, sunday_contact_permitted=False).get("call_daytime").window
    assert str(w.day) == "2026-09-28"


def test_quebec_never_calls_on_sunday():
    res = run(SUN_9, province_code="QC", contact_rule_set="QC-STD-2026", sunday_contact_permitted=True)
    assert str(res.get("sms_payment_link").window.day) == "2026-09-28"
    assert outcome(res, "GR-SUNDAY-01") == "modified"
    assert str(res.get("email_payment_link").window.day) == "2026-09-27"  # Sunday rule is calls/texts only


def test_statutory_holiday_moves_every_contact():
    res = run(WED_HOLIDAY)
    for a in ("call_daytime", "sms_payment_link", "email_payment_link", "send_letter"):
        assert str(res.get(a).window.day) == "2026-10-01", a
    assert str(res.get("no_contact_wait").window.day) == "2026-09-30"


def test_holiday_ahead_is_listed_in_trace():
    detail = next(t for t in run().trace if t.rule_id == "GR-HOLIDAY-01").detail
    assert "30 Sep" in detail


# ------------------------------------------------------------------------------------------- caps


def test_cap_blocks_calls_and_payment_reminders_until_it_frees():
    attempts = [datetime(2026, 9, 23, 10), datetime(2026, 9, 25, 11), datetime(2026, 9, 27, 18)]
    res = run(recent_attempts_local=attempts)
    blocked = blocked_by(res, "GR-CAP-01")
    assert {a for a, s in ACTIONS.items() if s.counts_toward_cap} == blocked
    assert res.is_allowed("send_letter") and res.is_allowed("no_contact_wait")
    reason = next(b.reason for b in res.blocked if b.rule_id == "GR-CAP-01")
    assert "Wed 30 Sep" in reason  # 23 Sep 10:00 + 7 days


def test_cap_counts_only_the_rolling_seven_days():
    attempts = [datetime(2026, 9, 20, 10), datetime(2026, 9, 25, 11), datetime(2026, 9, 27, 18)]
    assert outcome(run(recent_attempts_local=attempts), "GR-CAP-01") == "pass"


def test_cap_falls_back_to_case_count_without_history():
    assert outcome(run(recent_attempts_local=None, contacts_last_7d=3), "GR-CAP-01") == "blocked"


def test_cap_never_looser_than_policy():
    attempts = [datetime(2026, 9, 26, h) for h in (9, 10, 11)]
    assert outcome(run(recent_attempts_local=attempts, contact_cap_7d=10), "GR-CAP-01") == "blocked"


# ------------------------------------------------------------------------------------------- disclosure; language


def test_voicemail_not_permitted_is_a_call_modification():
    res = run(voicemail_permitted=False)
    assert "do not leave a voicemail" in res.get("call_daytime").modifications


def test_work_line_only_blocks_calls_when_work_contact_not_permitted():
    res = run(contact_at_work_permitted=False, primary_phone_type="work")
    assert "call_daytime" in blocked_by(res, "GR-WORK-01")
    assert run(contact_at_work_permitted=True, primary_phone_type="work").is_allowed("call_daytime")


@pytest.mark.parametrize("overrides,lang", [({"preferred_language": "FR"}, "FR"),
                                            ({"preferred_language": None, "province_code": "QC"}, "FR"),
                                            ({"language_of_service": "FR", "preferred_language": None}, "FR"),
                                            ({"preferred_language": "EN", "province_code": "QC"}, "EN"),
                                            ({"preferred_language": "ZH"}, "EN")])
def test_service_language(overrides, lang):
    res = run(**overrides)
    assert res.service_language == lang
    if lang == "FR":
        assert "serve in French" in res.get("sms_payment_link").modifications
    # language never blocks or changes pressure
    assert res.blocked == []


# ------------------------------------------------------------------------------------------- non-blockers


def test_national_dncl_is_not_a_blocker():
    res = run(national_dncl_flag=True)
    assert res.blocked == [] and res.is_allowed("call_daytime")
    assert "not a blocker" in next(t for t in res.trace if t.rule_id == "NB-DNCL-01").detail


def test_casl_consent_not_needed_for_collection_email():
    res = run(casl_express_consent_email=False)
    assert res.is_allowed("email_payment_link")


# ------------------------------------------------------------------------------------------- API shapes


def test_trace_and_blocks_convert_to_api_models():
    res = run(contact_restrictions=["cease"], consent_sms=False)
    items = res.rule_trace_items()
    assert all(isinstance(i, RuleTraceItem) and i.rule_version == res.rule_version for i in items)
    assert len(items) == len(load_rules().rules)
    blocked = res.blocked_action_items()
    assert all(isinstance(b, BlockedAction) and "POL-COLL-001" in b.reason for b in blocked)
    assert len({b.action for b in blocked}) == len(blocked)


def test_candidates_subset_is_respected():
    res = run(candidates=["call_daytime", "sms_payment_link"], consent_sms=False)
    assert "sms_payment_link" not in res.allowed_actions()
    assert "call_daytime" in res.allowed_actions()
    assert "email_payment_link" not in res.allowed_actions()


# ------------------------------------------------------------------------------------------- province edge cases


@pytest.mark.parametrize("raw,expected", [("PQ", "QC"), ("Quebec", "QC"), ("Ont.", "ON"), ("B.C.", "BC"),
                                          ("Alta.", "AB"), ("on", "ON"), (None, None)])
def test_province_aliases_are_normalised(raw, expected):
    from decisioning.guardrail import province

    assert province({"province_code": raw}) == expected


def test_quebec_alias_still_gets_the_no_sunday_and_french_rules():
    res = run(SUN_9, province_code="PQ", contact_rule_set=None, preferred_language=None, time_zone=None)
    assert res.service_language == "FR" and res.time_zone == "America/Toronto"
    assert str(res.get("call_daytime").window.day) == "2026-09-28"


def test_province_falls_back_to_the_case_rule_set_and_bad_time_zone_to_province():
    res = run(province_code=None, contact_rule_set="NL-STD-2026", time_zone="Mars/Olympus")
    assert res.time_zone == "America/St_Johns"


def test_text_cease_request_is_a_supervisor_review_not_a_block():
    res = run(contact_restrictions=["cease_requested_text"])
    assert res.blocked == [] and res.routes == []
    assert res.approval_for("call_daytime")[0] == "supervisor"
    assert res.approval_for("no_contact_wait")[0] == "supervisor"  # the case always reaches human review
    assert any("cease request" in m for m in res.get("sms_payment_link").modifications)
    assert outcome(res, "GR-CEASE-01") == "pass"


def test_invalid_email_blocks_only_the_email_channel():
    res = run(email_invalid_flag=True, has_email=False)
    assert "email_payment_link" in blocked_by(res, "GR-DATA-EMAIL-01")
    assert not {"call_daytime", "sms_payment_link"} & blocked_by(res, "GR-DATA-EMAIL-01")
