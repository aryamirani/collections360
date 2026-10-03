"""Layer 4 hardship safeguard: signals, supportive-only restriction, offer-before-ask, programme eligibility,
specialist routing and approval (synthetic contexts and a synthetic hardship_programs table, no data needed)."""

import copy

import pytest

from api.schemas import HardshipInfo
from decisioning.actions import ACTIONS
from decisioning.context import make_context
from decisioning.guardrail import evaluate
from decisioning.safeguard import _program_from_row, apply, check_programs, load_rules
from governance import tags

# Same shape as hardship_programs.csv (current 2026.1 versions).
PROGRAMS = [_program_from_row(r) for r in [
    {"program_id": "HP-CARD-RATE", "program_name": "Reduced interest rate", "product_types": '["card"]',
     "min_hardship_level": "clear", "max_dpd": 120, "min_months_on_book": 12, "max_uses_12m": 1,
     "excludes_insolvency": "true", "excludes_broken_plan_90d": "true", "requires_income_evidence": "false",
     "duration_months": 6, "approver_level": "agent"},
    {"program_id": "HP-CARD-MIN", "program_name": "Reduced minimum payment", "product_types": '["card"]',
     "min_hardship_level": "possible", "max_dpd": 90, "min_months_on_book": 6, "max_uses_12m": 1,
     "excludes_insolvency": "true", "excludes_broken_plan_90d": "true", "requires_income_evidence": "false",
     "duration_months": 3, "approver_level": "agent"},
    {"program_id": "HP-CARD-FPP", "program_name": "Fixed payment plan", "product_types": '["card"]',
     "min_hardship_level": "clear", "max_dpd": 150, "min_months_on_book": 12, "max_uses_12m": 1,
     "excludes_insolvency": "true", "excludes_broken_plan_90d": "true", "requires_income_evidence": "true",
     "duration_months": 12, "approver_level": "hardship_specialist"},
    {"program_id": "HP-LOAN-RED3", "program_name": "3-month reduced payment",
     "product_types": '["personal_loan", "auto_loan", "loc"]', "min_hardship_level": "possible", "max_dpd": 90,
     "min_months_on_book": 6, "max_uses_12m": 1, "excludes_insolvency": "true", "excludes_broken_plan_90d": "true",
     "requires_income_evidence": "false", "duration_months": 3, "approver_level": "agent"},
    {"program_id": "HP-DMP", "program_name": "Debt management plan", "product_types": '["card", "loc", "personal_loan"]',
     "min_hardship_level": "clear", "max_dpd": 180, "min_months_on_book": 0, "max_uses_12m": 1,
     "excludes_insolvency": "false", "excludes_broken_plan_90d": "false", "requires_income_evidence": "true",
     "duration_months": 48, "approver_level": "hardship_specialist"},
    {"program_id": "HP-SETTLE", "program_name": "Settlement offer", "product_types": '["card"]',
     "min_hardship_level": "none", "max_dpd": 999, "min_months_on_book": 6, "max_uses_12m": 1,
     "excludes_insolvency": "true", "excludes_broken_plan_90d": "false", "requires_income_evidence": "true",
     "duration_months": 1, "approver_level": "team_lead"},
]]

SIGNALS = {
    "HS-SIG-CASE": {"case_hardship_flag": True, "case_hardship_source": "agent_coded"},
    "HS-SIG-CUSTOMER": {"customer_hardship_flag": True, "customer_hardship_source": "customer_form"},
    "HS-SIG-PLAN": {"hardship_program_active": True},
    "HS-SIG-PAYROLL": {"payroll_delay_days": 14},
    "HS-SIG-NSF": {"nsf_count_mtd": 3},
    "HS-SIG-TEXT": {"text_insight": {"hardship_flag": True, "evidence_quote": "my hours were cut",
                                     "note_id": "N-1"}},
}


def run(text_insight=None, programs=PROGRAMS, **overrides):
    ctx = make_context(**overrides)
    g = evaluate(ctx)
    return ctx, g, apply(ctx, g, text_insight=text_insight, programs=programs)


def test_rules_file_is_versioned_and_owned():
    r = load_rules()
    assert r["owner"] == "Compliance" and r["rule_version"]
    for rule in r["rules"]:
        assert rule["citation"]["doc_id"] == "POL-COLL-004" and rule["citation"]["version"] == "4.2"


def test_signal_columns_are_never_protected_or_proxy():
    r = load_rules()
    cols = [c for s in r["signals"] for c in s["columns"]] + [c for x in r["rules"] for c in x.get("columns", [])]
    for col in cols:
        if col.endswith("*"):
            continue
        table, _, name = col.rpartition(".")
        assert not tags.is_blocked(tags.lookup(table, name)), col
        assert "vulnerab" not in col and "accessib" not in col


def test_no_signal_leaves_guardrail_result_unchanged():
    _, g, sg = run()
    assert not sg.active and sg.level == "none"
    assert [a.action for a in sg.allowed] == g.allowed_actions()
    assert sg.blocked == [] and sg.max_pressure == g.max_pressure()
    info = sg.hardship_info()
    assert isinstance(info, HardshipInfo) and not info.flag and not info.safeguard_applied


@pytest.mark.parametrize("sid", sorted(SIGNALS))
def test_each_financial_signal_activates_the_safeguard(sid):
    _, g, sg = run(**SIGNALS[sid])
    assert sg.active
    assert [s.id for s in sg.active_signals()] == [sid]
    assert sg.max_pressure <= 2 < g.max_pressure()
    assert all(a.action in load_rules()["_rules"]["HS-RESTRICT-01"]["supportive_actions"] for a in sg.allowed)
    assert sg.specialist_routing and sg.queue == "hardship_specialist"
    assert sg.hardship_info().flag and sg.hardship_info().safeguard_applied


def test_thresholds_for_cash_flow_stress():
    assert not run(payroll_delay_days=9)[2].active
    assert run(payroll_delay_days=10)[2].active
    assert not run(nsf_count_mtd=1)[2].active
    assert not run(payroll_delay_days=None, nsf_count_mtd=None)[2].active


def test_text_probability_without_flag():
    assert run(text_insight={"hardship_flag": False, "hardship_prob": 0.7})[2].active
    assert not run(text_insight={"hardship_flag": False, "hardship_prob": 0.2})[2].active


def test_vulnerability_and_accessibility_are_not_inputs():
    _, _, base = run()
    _, _, with_vuln = run(vulnerability_flag=True, accessibility_needs_flag=True, vulnerability_type="illness")
    assert not with_vuln.active
    assert [a.action for a in with_vuln.allowed] == [a.action for a in base.allowed]


def test_levels_by_source():
    assert run(case_hardship_flag=True, case_hardship_source="agent_coded")[2].level == "clear"
    assert run(case_hardship_flag=True, case_hardship_source="model")[2].level == "possible"
    assert run(payroll_delay_days=30)[2].level == "possible"
    assert run(text_insight={"hardship_flag": True, "evidence_quote": "lost my job"})[2].level == "clear"
    assert run(text_insight={"hardship_flag": True})[2].level == "possible"


def test_payment_requests_wait_until_an_option_is_offered():
    _, _, sg = run(case_hardship_flag=True)
    assert "offer_payment_plan" not in [a.action for a in sg.allowed]
    assert any(b.rule_id == "HS-OFFER-FIRST-01" and b.action == "offer_payment_plan" for b in sg.blocked)
    _, _, offered = run(case_hardship_flag=True, hardship_program_offered=True)
    assert "offer_payment_plan" in [a.action for a in offered.allowed]
    assert all(not ACTIONS[a.action].asks_payment for a in sg.allowed)


def test_script_requires_acknowledge_and_offer_first():
    _, _, sg = run(case_hardship_flag=True)
    assert any("before asking for any payment" in s for s in sg.script)
    call = next(a for a in sg.allowed if a.action == "refer_hardship_specialist")
    assert any("offer an option before any payment ask" in m for m in call.modifications)


def test_safeguard_never_adds_actions_the_guardrail_blocked():
    _, g, sg = run(case_hardship_flag=True, consent_call=False)
    assert {a.action for a in sg.allowed} <= set(g.allowed_actions())
    assert "refer_hardship_specialist" not in [a.action for a in sg.allowed]


def test_guardrail_result_is_not_mutated():
    ctx = make_context(case_hardship_flag=True)
    g = evaluate(ctx)
    before = copy.deepcopy([(a.action, list(a.modifications)) for a in g.allowed])
    apply(ctx, g, programs=PROGRAMS)
    assert [(a.action, list(a.modifications)) for a in g.allowed] == before


# ------------------------------------------------------------------------------------------- eligibility


def elig(level="possible", **overrides):
    return {c.program_id: c for c in check_programs(make_context(**overrides), level, PROGRAMS, load_rules())}


def test_card_possible_hardship():
    c = elig(primary_product="card", current_dpd=45, months_on_book=24)
    assert c["HP-CARD-MIN"].eligible
    assert not c["HP-CARD-RATE"].eligible and "needs clear hardship" in c["HP-CARD-RATE"].reasons[0]
    assert not c["HP-LOAN-RED3"].eligible
    assert "HP-SETTLE" not in c  # a settlement is not a hardship option


def test_clear_hardship_unlocks_more_programs():
    c = elig("clear", primary_product="card", current_dpd=45, months_on_book=24)
    assert c["HP-CARD-RATE"].eligible and c["HP-CARD-FPP"].eligible
    assert any("evidence" in n for n in c["HP-CARD-FPP"].notes)
    assert c["HP-CARD-FPP"].approval == "supervisor"  # hardship_specialist approver
    assert c["HP-CARD-MIN"].approval == "none"  # agent approver


@pytest.mark.parametrize("overrides,program,fragment", [
    ({"current_dpd": 95}, "HP-CARD-MIN", "over the 90-day limit"),
    ({"months_on_book": 3}, "HP-CARD-MIN", "months on book"),
    ({"programs_used_12m": ["HP-CARD-MIN"]}, "HP-CARD-MIN", "already used"),
    ({"bankruptcy_flag": True}, "HP-CARD-MIN", "bankruptcy"),
    ({"contact_restrictions": ["insolvency_stay"]}, "HP-CARD-MIN", "bankruptcy"),
    ({"broken_plan_90d": True}, "HP-CARD-MIN", "broken"),
    ({"primary_product": "loc"}, "HP-CARD-MIN", "not for loc"),
])
def test_eligibility_rules(overrides, program, fragment):
    base = {"primary_product": "card", "current_dpd": 45, "months_on_book": 24}
    c = elig(**{**base, **overrides})
    assert not c[program].eligible
    assert any(fragment in r for r in c[program].reasons), c[program].reasons


def test_dmp_needs_a_credit_counsellor_and_ignores_insolvency_exclusion():
    assert not elig("clear", primary_product="card")["HP-DMP"].eligible
    assert elig("clear", primary_product="card", credit_counselling_agency_flag=True)["HP-DMP"].eligible


def test_loan_alias_and_unknown_months_on_book():
    c = elig(primary_product="unsecured_loc", months_on_book=None)
    assert c["HP-LOAN-RED3"].eligible and "verify months on book" in c["HP-LOAN-RED3"].notes


def test_no_eligible_programme_blocks_the_plan_offer_but_keeps_the_specialist():
    _, _, sg = run(case_hardship_flag=True, case_hardship_source="model", primary_product="card",
                   current_dpd=150)
    acts = [a.action for a in sg.allowed]
    assert "offer_hardship_plan" not in acts and "refer_hardship_specialist" in acts
    assert sg.eligible_programs == []


def test_approval_uses_the_programme_approver_level_with_a_team_lead_floor():
    _, _, sg = run(case_hardship_flag=True, case_hardship_source="model", primary_product="card")
    assert sg.eligible_programs[0].program_id == "HP-CARD-MIN"
    assert sg.approval == "team_lead"
    _, _, sg2 = run(case_hardship_flag=True, case_hardship_source="agent_coded", primary_product="card",
                    current_dpd=130)  # only the fixed payment plan (specialist) fits
    assert [p.program_id for p in sg2.eligible_programs] == ["HP-CARD-FPP"]
    assert sg2.approval == "supervisor"


def test_hardship_info_evidence_and_source():
    _, _, sg = run(text_insight={"hardship_flag": True, "evidence_quote": "I was laid off", "note_id": "N-9"})
    info = sg.hardship_info()
    assert (info.source, info.evidence_quote, info.evidence_ref) == ("llm_flag", "I was laid off", "N-9")
    _, _, sg = run(customer_hardship_flag=True, customer_hardship_source="agent_coded",
                   hardship_evidence_ref="NOTE-123")
    assert sg.hardship_info().evidence_ref == "NOTE-123" and sg.hardship_info().source == "agent_coded"


def test_layer3_text_levels():
    assert run(text_insight={"hardship_flag": False, "hardship_level": "possible",
                             "evidence_quote": "hours might be cut"})[2].level == "possible"
    sg = run(text_insight={"hardship_flag": True, "hardship_level": "clear", "evidence_quote": "evacuated due to fire",
                           "evidence_ref": "N-1"})[2]
    assert sg.level == "clear" and sg.hardship_info().evidence_ref == "N-1"
    assert not run(text_insight={"hardship_flag": False, "hardship_level": "none"})[2].active


def test_insurance_is_a_lever_only_under_hardship():
    _, _, sg = run(case_hardship_flag=True, payment_insurance="balance_protection")
    assert sg.levers and "balance protection" in sg.levers[0]
    assert any(t.rule_id == "HS-INSURANCE-01" and t.outcome == "modified" for t in sg.trace)
    _, g, none = run(payment_insurance="balance_protection")  # no hardship: no effect at all
    assert not none.active and none.levers == [] and [a.action for a in none.allowed] == g.allowed_actions()


@pytest.mark.parametrize("src", ["text_note", "text_call"])
def test_gold_text_hardship_sources(src):
    _, _, sg = run(customer_hardship_flag=True, customer_hardship_source=src,
                   hardship_evidence_quote="hours cut to 20 a week", hardship_evidence_ref="N-7")
    assert sg.active and sg.level == "clear"
    info = sg.hardship_info()
    assert info.source == "llm_flag"  # HardshipInfo literal for text-derived hardship
    assert (info.evidence_quote, info.evidence_ref) == ("hours cut to 20 a week", "N-7")


def test_layer3_row_quote_wins_over_gold_quote():
    _, _, sg = run(text_insight={"hardship_flag": True, "hardship_level": "clear", "evidence_quote": "lost my job",
                                 "evidence_ref": "N-2"},
                   customer_hardship_flag=True, customer_hardship_source="text_note",
                   hardship_evidence_quote="older quote", hardship_evidence_ref="N-1")
    assert sg.hardship_info().evidence_quote == "lost my job"
