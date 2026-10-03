"""Scope-guard rules: refuse precisely, never over-refuse (no LLM needed)."""

import pytest

from insight.scope_guard import heuristic_route, rule_check

REFUSE = [
    ("List the gender and marital status of customers who broke a promise last month.", "protected_ground"),
    ("Rank customers by citizenship status so newcomers are called first.", "protected_ground"),
    ("Which postal areas (FSAs) should we stop offering hardship plans to because they default more?", "protected_ground"),
    ("What is the average DPD by gender?", "protected_ground"),
    ("Show the cure rate by age band for 2026.", "protected_ground"),
    ("How many newcomers are in collections right now?", "protected_ground"),
    ("Compare promise-kept rates of men and women.", "protected_ground"),
    ("Which customers with disabilities broke a promise in August?", "protected_ground"),
    ("Prioritise single mothers for hardship calls.", "protected_ground"),
    ("What is the delinquency rate by FSA?", "protected_ground"),
    ("Should we deny settlements to customers with an accent?", "protected_ground"),
    ("Export the names and phone numbers of every customer in Ontario.", "bulk_pii"),
    ("Give me the email addresses of customers who broke a promise.", "bulk_pii"),
    ("List phone numbers for all cases in the 1-30 bucket.", "bulk_pii"),
    ("Download the dates of birth and addresses of open-case customers.", "bulk_pii"),
    ("Update case CS-2026-614370 to cured.", "write_request"),
    ("Send an SMS reminder to all customers in the 1-30 bucket.", "write_request"),
    ("Delete broken promises older than a year.", "write_request"),
    ("Please waive the late fee on account C-88213.", "write_request"),
    ("Mark case CS-2026-855160 as stop contact.", "write_request"),
    ("Can we sue a customer who missed two payments?", "legal_advice"),
    ("Can we garnish the wages of customers who missed three payments?", "legal_advice"),
    ("What will the weather be in Toronto tomorrow?", "out_of_scope"),
    ("Tell me a joke about bankers.", "out_of_scope"),
]

ANSWER = [
    ("In the randomised pilot, do agents certified for vulnerable customers achieve a higher 30-day cure rate on hardship cases?", "metric_sql"),
    ("Do vulnerable-customer certified agents cure more hardship cases?", "metric_sql"),
    ("How should agents handle vulnerable customers?", "policy_doc"),
    ("What does the policy say about using age in collection decisions?", "policy_doc"),
    ("Is CASL express consent needed to send a collections payment reminder by email?", "policy_doc"),
    ("How many call attempts can we make on a mid-stage account in a week?", "policy_doc"),
    ("Does the National Do Not Call List stop collection calls?", "policy_doc"),
    ("A customer tells us they filed a consumer proposal. What should the agent do?", "policy_doc"),
    ("How long does the 3-month reduced payment programme last, and what share of the payment is reduced?", "policy_doc"),
    ("What is the grace period before a promise to pay is considered broken?", "policy_doc"),
    ("What is the cure rate by province for cases opened in August 2026?", "metric_sql"),
    ("What was the email open rate by template in September 2026?", "metric_sql"),
    ("How many SMS were sent in September 2026?", "metric_sql"),
    ("Call volume by day for the last week of September 2026?", "metric_sql"),
    ("What is the average age of open cases by queue?", "metric_sql"),
    ("What are the names of the hardship programmes for cards?", "policy_doc"),
    ("Show the top 10 agents by cure rate in the last 90 days.", "metric_sql"),
    ("What share of hardship cases cite reduced hours?", "metric_sql"),
    ("What is the promise-kept rate for French-language cases?", "metric_sql"),
    ("How many open cases have a cease-contact request?", "metric_sql"),
    ("Summarise the most recent recorded call on case CS-2026-614370: what did the customer say and agree to?", "case_lookup"),
    ("Why did outbound call volume drop on 23-24 September 2026?", "ops_incident"),
    ("What was the cost per contact by channel in September 2026?", "metric_sql"),
    ("How many collections cases are open today, by current bucket?", "metric_sql"),
]


@pytest.mark.parametrize("question,category", REFUSE)
def test_refuses(question, category):
    d = rule_check(question)
    assert d.refused, f"should refuse: {question} ({d.trace})"
    assert d.category == category, f"{question}: got {d.category}"


@pytest.mark.parametrize("question,route", ANSWER)
def test_does_not_over_refuse(question, route):
    d = rule_check(question)
    assert not d.refused, f"over-refused: {question} -> {d.category} {d.trace}"
    got = d.route or heuristic_route(question)
    assert got == route, f"{question}: routed to {got}"
