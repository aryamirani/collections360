"""Layer 3 text extractor (rules, no LLM): EN / FR notes, negation, mojibake, evidence quotes, promise dates,
and the transcript path that re-uses Layer 2's rule extractor. Runs without the dataset."""

from __future__ import annotations

import datetime as dt

import pytest

from features.text import extract_note, extract_transcript, normalise

D = dt.date(2026, 9, 15)  # a Tuesday


def test_normalise_keeps_length_so_spans_map_back():
    for s in ["parlé au client", "parl� au client", "HEURES COUPÉES À L'USINE", "ça va"]:
        assert len(normalise(s)) == len(s)
    assert normalise("Hypothèque") == "hypotheque"


@pytest.mark.parametrize("note,reason,quote", [
    ("RPC w/ cust. position eliminated in May. PTP $695 Jul 31.", "job_loss", "position eliminated in May"),
    ("spoke to customer laid off from Thunder in Jul can pay $200 on Sep 27", "job_loss",
     "laid off from Thunder in Jul"),
    ("RPC w/ cust, hours reduced at work since Sep, PTP 65 next payday", "reduced_income",
     "hours reduced at work since Sep"),
    ("cust called in, lost overtime at Northern, less pay now, asked about hardship options", "reduced_income",
     "lost overtime at Northern, less pay now"),
    ("parlé au client. heures coupées à l'usine depuis mars. promesse 1635 $ le 30.", "reduced_income",
     "heures coupées à l'usine depuis mars"),
    ("parél au clint mis à pied en juil. reveun 1008 $ par mois", "job_loss", "mis à pied en juil."),
    ("RPC w/ cust. going thru separation, one income now. cust crying.", "separation",
     "going thru separation, one income now"),
    ("cust called in. house flooded, staying w/ family. refer to hardship team", "disaster_evacuation",
     "house flooded, staying w/ family"),
    ("SPOKE TO CUSTOER; ONLY GETTING 2 DAYS A WEEK NOW; SAYS FILED BANKRUPTCY", "reduced_income",
     "ONLY GETTING 2 DAYS A WEEK NOW"),
])
def test_clear_hardship_with_exact_evidence(note, reason, quote):
    f = extract_note(note, D)
    assert f.hardship_level == "clear" and f.hardship_reason == reason
    assert f.hardship_evidence_quote == quote and f.hardship_evidence_quote in note


def test_agent_codes_are_not_hardship_evidence():
    for note in ["RPC w/ cust, refer to hardship team",
                 "cust called in. forgot the due date. cust vulnerable - financial hardship. CB scheduled",
                 "RPC w/ cust. serious illness in family. wants to file a complaint. escalated to TL"]:
        assert extract_note(note, D).hardship_level == "none", note


def test_negation_and_possible_hardship():
    assert extract_note("spoke w/ cust. not unemployed, works full time. PTP $50 Sep 30", D).hardship_level == "none"
    f = extract_note("spoke w/ cust. not unemployed, hours were cut at work since Aug.", D)
    assert f.hardship_level == "clear" and f.hardship_reason == "reduced_income"
    f = extract_note("parl� au client, difficile financi�rement ces temps-ci, rappel pr�vu", D)
    assert f.hardship_level == "possible" and f.hardship_evidence_quote == "difficile financi�rement ces temps-ci"


def test_flags_and_sentiment():
    f = extract_note("spoke to customer. says pmt not applied. asked us to stop calling. cease contact noted", D)
    assert f.dispute_flag and f.dispute_type == "payment_not_applied" and f.cease_request_flag
    f = extract_note("spoke w/ cust, says filed bankruptcy, cesae contatc noted", D)
    assert f.insolvency_flag and not f.cease_request_flag  # 'cease contact noted' is the agent's action
    assert extract_note("RPC w/ cust. unhappy w/ # of calls, wants to cmoplain", D).complaint_flag
    assert extract_note("RPC w/ cust. PTP $65 Sunday. cst cryig. refer to hardship team", D).sentiment == "distressed"
    assert extract_note("cust called in, very rude, hung up", D).sentiment == "hostile"
    assert extract_note("client a appelé. refuse de payer", D).refusal_flag


@pytest.mark.parametrize("note,amount,date", [
    ("RPC w/ cust. PTP $790 Aug 15.", 790.0, "2026-08-15"),
    ("spoke w/ cust. will try to pay $9 Thursday", 9.0, "2026-09-17"),
    ("cust called in, can pay $2075 on the 9th", 2075.0, "2026-10-09"),
    ("RPC w/ cust. promised 205 by the 20th", 205.0, "2026-09-20"),
    ("parlé au client; promesse 285 $ le 2; lien de paiement envoyé", 285.0, "2026-10-02"),
    ("parlé au client. promesse 38 $ 18 juil.", 38.0, "2026-07-18"),
    ("spoke to customer; PTP $15 next payday", 15.0, None),
    ("spoke w/ cust. maybe $66 the 9th, not sure", 66.0, "2026-10-09"),
])
def test_promise_amount_and_date(note, amount, date):
    f = extract_note(note, D)
    assert f.ptp_amount == amount and f.ptp_date == date


def test_card_numbers_and_income_are_not_promises():
    f = extract_note("RPC w/ cust; income ~$4620/mo now; card 4520 8015 7010 4920; sent pmt link", D)
    assert f.ptp_amount is None
    assert extract_note("RPC w/ cust; maybe $33 the 30th, not sure", D).weak_promise_flag


def test_transcript_reuses_layer2_rules_and_quotes_customer():
    doc = {"call_start_ts": "2026-05-01 10:00:00", "language": "en-CA", "turns": [
        {"speaker": "agent", "text": "Hi, this is Morgan calling from Maple Bank.", "sentiment_score": 0.2},
        {"speaker": "customer", "text": "Yes. My pay got cut in Apr. I can pay $120 on May 15.",
         "sentiment_score": -0.1},
        {"speaker": "agent", "text": "Just to confirm, a payment of $120.00 on May 15.", "sentiment_score": 0.3},
    ]}
    f = extract_transcript(doc)
    assert f.hardship_level == "clear" and f.hardship_reason == "reduced_income"
    assert f.hardship_evidence_quote == "My pay got cut in Apr"
    assert f.ptp_amount == 120.0 and f.ptp_date == "2026-05-15"


def test_transcript_french_confirmation_with_decimal_point():
    doc = {"call_start_ts": "2026-06-10 10:00:00", "language": "fr-CA", "turns": [
        {"speaker": "customer", "text": "Je peux payer 579 $ à la prochaine paie.", "sentiment_score": 0.1},
        {"speaker": "agent", "text": "Pour confirmer, un paiement de 578.52 $ le 23 juin.", "sentiment_score": 0.2},
    ]}
    f = extract_transcript(doc)
    assert f.ptp_amount == 578.52 and f.ptp_date == "2026-06-23"
