# ruff: noqa: DTZ001  (decision times are naive customer-local datetimes by design)
"""Monotone hardship safeguard (organiser rule: hardship can lower pressure, never raise it).

Property-style counterfactual test over many random synthetic cases (seeded, no data needed): for every case and
every FINANCIAL hardship signal,
  - turning the signal ON never increases the maximum allowed pressure, never adds an allowed action, and never
    increases the pressure of the recommended action;
  - turning a signal OFF (from a case with several signals on) never decreases the maximum allowed or the
    recommended pressure, and no hardship combination allows an action the no-hardship case does not.
The same property is checked with an adversarial scorer that always prefers the most pressure, to show the guarantee
comes from the policy layer (guardrail -> safeguard -> monotone cap), not from the scorer.
"""

import random
from datetime import datetime, timedelta

import pytest

from api.schemas import AS_OF_DATE
from decisioning.actions import ACTIONS
from decisioning.context import make_context
from decisioning.nba import decide, register_scorer
from decisioning.safeguard import _program_from_row

N_CASES = 300
SEED = 20261004

PROGRAMS = [_program_from_row(r) for r in [
    {"program_id": "HP-CARD-MIN", "product_types": '["card"]', "min_hardship_level": "possible", "max_dpd": 90,
     "min_months_on_book": 6, "max_uses_12m": 1, "excludes_insolvency": "true", "excludes_broken_plan_90d": "true",
     "requires_income_evidence": "false", "duration_months": 3, "approver_level": "agent"},
    {"program_id": "HP-CARD-FPP", "product_types": '["card"]', "min_hardship_level": "clear", "max_dpd": 150,
     "min_months_on_book": 12, "max_uses_12m": 1, "excludes_insolvency": "true", "excludes_broken_plan_90d": "true",
     "requires_income_evidence": "true", "duration_months": 12, "approver_level": "hardship_specialist"},
    {"program_id": "HP-LOAN-RED3", "product_types": '["personal_loan", "auto_loan", "loc"]',
     "min_hardship_level": "possible", "max_dpd": 90, "min_months_on_book": 6, "max_uses_12m": 1,
     "excludes_insolvency": "true", "excludes_broken_plan_90d": "true", "requires_income_evidence": "false",
     "duration_months": 3, "approver_level": "agent"},
    {"program_id": "HP-DMP", "product_types": '["card", "loc", "personal_loan"]', "min_hardship_level": "clear",
     "max_dpd": 180, "min_months_on_book": 0, "max_uses_12m": 1, "excludes_insolvency": "false",
     "excludes_broken_plan_90d": "false", "requires_income_evidence": "true", "duration_months": 48,
     "approver_level": "hardship_specialist"},
]]

HARDSHIP_OFF = {"case_hardship_flag": False, "case_hardship_source": None, "customer_hardship_flag": False,
                "customer_hardship_source": None, "hardship_program_active": False, "payroll_delay_days": 0,
                "nsf_count_mtd": 0, "text_insight": None}


def signal_on(name: str, rng: random.Random) -> dict:
    return {
        "case_flag": {"case_hardship_flag": True,
                      "case_hardship_source": rng.choice(["agent_coded", "customer_form", "model"])},
        "customer_flag": {"customer_hardship_flag": True,
                          "customer_hardship_source": rng.choice(["agent_coded", "customer_form", "model"])},
        "plan_active": {"hardship_program_active": True},
        "payroll_delay": {"payroll_delay_days": rng.randint(10, 300)},
        "nsf": {"nsf_count_mtd": rng.randint(2, 6)},
        "text_flag": {"text_insight": {"hardship_flag": True,
                                       "evidence_quote": rng.choice([None, "my hours were cut"]),
                                       "note_id": "N-1"}},
    }[name]


SIGNALS = ["case_flag", "customer_flag", "plan_active", "payroll_delay", "nsf", "text_flag"]


def random_case(rng: random.Random, i: int) -> tuple[dict, datetime]:
    restr = [r for r in ("cease", "representative_only", "insolvency_stay", "deceased", "dispute_hold",
                         "fraud_review", "internal_do_not_call", "cease_requested_text") if rng.random() < 0.06]

    def consent():
        return rng.choices([True, False, None], weights=[80, 15, 5])[0]

    now = datetime.combine(AS_OF_DATE + timedelta(days=rng.randint(-2, 6)), datetime.min.time()) \
        + timedelta(hours=rng.randint(5, 23), minutes=rng.choice([0, 17, 42]))
    attempts = sorted(now - timedelta(hours=rng.randint(1, 160)) for _ in range(rng.randint(0, 4)))
    due = rng.choice([None, AS_OF_DATE + timedelta(days=rng.randint(-10, 20))])
    ctx = make_context(
        case_id=f"CS-RAND-{i}",
        contact_restrictions=restr,
        consent_call=consent(), consent_call_mobile=consent(), consent_autodialer=consent(),
        consent_sms=consent(), consent_email=consent(), consent_push=consent(),
        voicemail_permitted=consent(), contact_at_work_permitted=consent(),
        has_phone=rng.random() < 0.95, has_email=rng.random() < 0.9,
        primary_phone_type=rng.choice(["mobile", "landline", "voip", "work"]),
        province_code=rng.choice(["ON", "QC", "BC", "AB", "NS", "NL", "SK"]),
        time_zone=rng.choice([None, "America/Toronto", "America/Vancouver", "America/St_Johns"]),
        sunday_contact_permitted=consent(),
        preferred_language=rng.choice(["EN", "FR", "ZH", None]),
        preferred_channel=rng.choice([None, "sms", "email", "app", "phone"]),
        current_dpd=rng.randint(1, 200),
        primary_product=rng.choice(["card", "personal_loan", "auto_loan", "loc", "overdraft", "mortgage"]),
        current_ptp_due_date=due, promises_open=1 if due else 0,
        current_ptp_amount=rng.choice([None, 150.0, 600.0]) if due else None,
        broken_ptp_90d=rng.randint(0, 2),
        recent_attempts_local=attempts,
        digital_nudges_14d=rng.randint(0, 3), digital_engaged_14d=rng.randint(0, 1),
        complaint_flag=rng.random() < 0.05,
        dispute_status="open" if rng.random() < 0.05 else None,
        hardship_program_offered=rng.random() < 0.3,
        months_on_book=rng.choice([None, 3, 8, 24]),
        programs_used_12m=rng.choice([[], ["HP-CARD-MIN"], ["HP-LOAN-RED3"]]),
        broken_plan_90d=rng.random() < 0.1,
        credit_counselling_agency_flag=rng.random() < 0.05,
        is_open=rng.random() < 0.97,
        payment_insurance=rng.choice([None, "balance_protection", "creditor"]),
        **HARDSHIP_OFF,
    )
    return ctx, now


RATES = {"weekday": {h: (0.6 if 17 <= h <= 19 else 0.3, 1000) for h in range(8, 21)},
         "weekend": {h: (0.45, 1000) for h in range(8, 21)}}


def measure(ctx: dict, now: datetime) -> tuple[int, int, set[str]]:
    d = decide(ctx, now, programs=PROGRAMS, rpc_rates=RATES)
    return d.safeguard.max_pressure, d.chosen.pressure, {a.action for a in d.safeguard.allowed}


def check_property(n_cases: int, seed: int) -> dict:
    rng = random.Random(seed)
    stats = {"pairs": 0, "lowered_max": 0, "lowered_pick": 0}
    for i in range(n_cases):
        base, now = random_case(rng, i)
        off_max, off_pick, off_allowed = measure(base, now)
        # ON: each signal alone
        for sig in SIGNALS:
            on_max, on_pick, on_allowed = measure({**base, **signal_on(sig, rng)}, now)
            assert on_max <= off_max, (i, sig, "max allowed pressure rose", off_max, on_max)
            assert on_pick <= off_pick, (i, sig, "recommended pressure rose", off_pick, on_pick)
            assert on_allowed <= off_allowed, (i, sig, "hardship added actions", on_allowed - off_allowed)
            stats["pairs"] += 1
            stats["lowered_max"] += on_max < off_max
            stats["lowered_pick"] += on_pick < off_pick
        # OFF: from several signals on, turning one off never lowers pressure
        on_sigs = rng.sample(SIGNALS, rng.randint(2, 4))
        many = dict(base)
        for sig in on_sigs:
            many.update(signal_on(sig, rng))
        m_max, m_pick, m_allowed = measure(many, now)
        for sig in on_sigs:
            fewer = {**many, **{k: HARDSHIP_OFF[k] for k in signal_on(sig, rng)}}
            f_max, f_pick, f_allowed = measure(fewer, now)
            assert f_max >= m_max, (i, sig, "turning a signal off lowered max pressure")
            assert f_pick >= m_pick, (i, sig, "turning a signal off lowered the recommended pressure")
            # (the supportive set itself may differ between hardship levels: clearer evidence makes more
            # programmes eligible, so offer_hardship_plan can appear; it never exceeds the no-hardship set)
            assert m_allowed <= off_allowed and f_allowed <= off_allowed, (i, sig, "hardship added actions")
            stats["pairs"] += 1
    return stats


def test_hardship_never_raises_pressure():
    stats = check_property(N_CASES, SEED)
    assert stats["pairs"] >= N_CASES * len(SIGNALS)
    # the property is not vacuous: hardship really lowers pressure in many cases
    assert stats["lowered_max"] > N_CASES
    assert stats["lowered_pick"] > N_CASES // 2


@pytest.fixture
def adversarial_scorer():
    from decisioning.nba import ScoredAction

    def most_pressure(ctx, allowed):
        return [ScoredAction(a.action, a.channel, a.window, a.pressure, float(a.pressure), method="adversarial")
                for a in sorted(allowed, key=lambda a: (-a.pressure, a.action))]

    register_scorer(most_pressure)
    yield
    register_scorer(None)


def test_monotone_even_with_a_pressure_seeking_scorer(adversarial_scorer):
    stats = check_property(120, SEED + 1)
    assert stats["pairs"] > 0


def test_hardship_on_a_simple_mid_stage_case_lowers_pressure():
    ctx = make_context(current_dpd=60, **HARDSHIP_OFF)
    now = datetime(2026, 9, 28, 9, 0)
    off = decide(ctx, now, programs=PROGRAMS)
    on = decide({**ctx, "case_hardship_flag": True, "case_hardship_source": "agent_coded"}, now, programs=PROGRAMS)
    assert ACTIONS[off.chosen.action].pressure == 3
    assert on.chosen.action in ("offer_hardship_plan", "refer_hardship_specialist")
    assert on.chosen.pressure < off.chosen.pressure
    assert on.counterfactual_pressure == off.chosen.pressure
