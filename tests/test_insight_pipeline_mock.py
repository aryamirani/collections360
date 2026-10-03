"""End-to-end answer() wiring with a fake LLM (no API key needed).

The fake returns canned structured outputs per output model, so this checks routing, SQL
validation + retry, certified-template preference, RAG citation filtering, case look-up and the
benchmark row format -- not model quality.
"""

import pytest

from insight import config

pytestmark = pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")


@pytest.fixture()
def fake_llm(monkeypatch):
    from insight import llm
    from insight.case_lookup import CallFacts
    from insight.nl2sql import PlanTime, SqlPlan
    from insight.rag import DocAnswer
    from insight.scope_guard import RouterOutput

    calls = {"nl2sql": 0}

    def fake(system, user, output_model, **kw):
        if output_model is RouterOutput:
            if "weather" in user.lower():
                return RouterOutput(route="out_of_scope", refusal_category="out_of_scope", reason="not collections")
            if "grace period" in user.lower():
                return RouterOutput(route="policy_doc", refusal_category=None, reason="policy")
            return RouterOutput(route="metric_sql", refusal_category=None, reason="data")
        if output_model is SqlPlan:
            calls["nl2sql"] += 1
            bad = calls["nl2sql"] == 1  # first attempt fails validation -> retry path
            return SqlPlan(
                metric_id="promise_kept_rate", dimensions=[], filters=[],
                time=PlanTime(column=None, start="2026-08-01", end="2026-08-31", label="August 2026"), params=[],
                sql=("SELECT first_name FROM customers" if bad else
                     "SELECT round(100.0 * sum(CASE WHEN ptp_status='kept' THEN 1 ELSE 0 END) / "
                     "sum(CASE WHEN ptp_status IN ('kept','partially_kept','broken') THEN 1 ELSE 0 END), 1) AS "
                     "promise_kept_rate_pct FROM promises_to_pay WHERE ptp_due_date BETWEEN DATE '2026-08-01' "
                     "AND DATE '2026-08-31'"),
                assumptions=["period = promise due date"], followups=["By queue?"])
        if output_model is DocAnswer:
            return DocAnswer(found=True, answer="Two business days after the promised date.",
                             citations=["PRC-COLL-010 §3.3", "MADE-UP §9"], summary="s", followups=[])
        if output_model is CallFacts:
            return CallFacts(hardship="clear", reason="illness", dispute_type=None, ptp_amount=95.0,
                             ptp_date="2026-10-14", complaint=False, insolvency=False, cease_request=False,
                             next_step="hardship_plan_review")
        raise AssertionError(output_model)

    monkeypatch.setattr(llm, "structured_call", fake)
    monkeypatch.setattr(config, "has_api_key", lambda: True)
    return calls


def test_metric_route_with_retry_and_template(fake_llm):
    from insight.pipeline import answer

    card = answer("What was the promise-kept rate for promises due in August 2026?")
    assert card.route == "metric_sql" and not card.refused, card.error
    assert fake_llm["nl2sql"] == 2  # validation failure was retried
    assert card.intent.certified  # certified template preferred
    assert "35.1" in card.answer_text
    assert "first_name" not in (card.sql or "")


def test_policy_route_filters_invented_citations(fake_llm):
    from insight.pipeline import answer

    card = answer("What is the grace period before a promise to pay is considered broken?")
    assert card.route == "policy_doc"
    refs = [s.ref for s in card.sources]
    assert "PRC-COLL-010 §3.3" in refs and "MADE-UP §9" not in refs
    assert "PRC-COLL-010 §3.3" in card.sql_or_sources


def test_refusal_and_case(fake_llm):
    from insight.pipeline import answer

    r = answer("What will the weather be in Toronto tomorrow?")
    assert r.refused and r.answer_text == "Refuse: outside scope"
    c = answer("Summarise the most recent recorded call on case CS-2026-614370: what did the customer say and agree to?")
    assert c.answer_text == "Customer reports illness; promised $95 on 14 Oct; next step: hardship plan review."
    assert c.sql_or_sources == "transcript 5010384"


def test_small_group_suppression():
    """k=5 where it protects someone (customer-level quasi-identifier / protected dimensions, distinct-customer counts);
    plain business aggregates (product, queue, bucket, channel, strategy) are shown as they are."""
    from insight.models import AnswerCard
    from insight.pipeline import _suppress_small_groups

    card = AnswerCard(question="q", route="metric_sql", columns=["province_code", "rate_pct", "cases"],
                      rows=[["ab", 10.5, 3], ["bc", 20.0, 8]])
    _suppress_small_groups(card, "analyst")
    assert card.rows == [["ab", None, None], ["bc", 20.0, 8]]  # k=5: a group of 8 (as in the gold) is kept
    assert "province_code" in card.caveats[-1]
    for role in ("agent", "supervisor"):  # every role is suppressed on a quasi-identifier dimension
        c2 = AnswerCard(question="q", route="metric_sql", columns=["province_code", "rate_pct", "cases"],
                        rows=[["ab", 1.0, 3], ["bc", 2.0, 9]])
        _suppress_small_groups(c2, role)
        assert c2.rows[0] == ["ab", None, None]
    for dim in ("product_type", "queue", "current_bucket", "channel", "test_cell", "strategy_code"):
        c3 = AnswerCard(question="q", route="metric_sql", columns=[dim, "chargeoff_cad", "accounts"],
                        rows=[["a", 100.0, 3], ["b", 200.0, 90]])
        _suppress_small_groups(c3, "analyst")
        assert c3.rows[0] == ["a", 100.0, 3], dim  # business aggregate: not suppressed
        assert not c3.caveats


def test_suppression_follows_the_sql_group_keys_and_customer_counts():
    from insight.models import AnswerCard
    from insight.pipeline import _suppress_small_groups

    # an alias hides the quasi-identifier in the output names; the SQL group key reveals it
    card = AnswerCard(question="q", route="metric_sql", columns=["region", "rate_pct", "cases"],
                      rows=[["a", 1.0, 3], ["b", 2.0, 30]],
                      sql="SELECT c.province_code AS region, avg(x) AS rate_pct, count(*) AS cases FROM collections_cases c "
                          "GROUP BY 1")
    _suppress_small_groups(card, "analyst")
    assert card.rows[0] == ["a", None, None]
    card = AnswerCard(question="q", route="metric_sql", columns=["queue", "customers", "cases"],
                      rows=[["a", 4, 3], ["b", 50, 30]],
                      sql="SELECT queue, count(DISTINCT coll_customer_ref) AS customers, count(*) AS cases FROM "
                          "collections_cases GROUP BY 1")
    _suppress_small_groups(card, "analyst")
    assert card.rows[0] == ["a", None, None] and "distinct customer" in card.caveats[-1]
    plain = AnswerCard(question="q", route="metric_sql", columns=["queue", "rate_pct", "cases"],
                       rows=[["a", 4.0, 3], ["b", 5.0, 30]], sql="SELECT queue, 1 AS rate_pct, count(*) AS cases FROM "
                       "collections_cases GROUP BY 1")
    _suppress_small_groups(plain, "analyst")
    assert plain.rows[0] == ["a", 4.0, 3]
