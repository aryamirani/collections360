"""Plain-English reasons from model contributions (TreeSHAP -> ReasonCode).

    reasons = shap_reasons(model, features_row, k=3)   # list[api.schemas.ReasonCode]

Each decision feature has a template that states the customer's own value in words an agent can check against the
C360 ("Kept 3 of 4 past promises", "Bureau score 612, down 41 points in 6 months"). The direction comes from the
sign of the feature's contribution to the model's probability (a promise or payment on the recommended contact, or a
cure within 30 days when no contact is recommended): "makes a payment more likely" / "less likely".
Only `decision_allowed: yes` features reach this module (the model never sees safeguard-only or protected ones).
"""

from __future__ import annotations

import math
from typing import Any

from api.schemas import ReasonCode

# name -> (template, kind). {v} is the formatted value. kinds: n (count), money, pct, days, num, flag, cat, signed
TEMPLATES: dict[str, tuple[str, str]] = {
    "entry_dpd": ("{v} days past due when the case opened", "n"),
    "entry_overdue": ("{v} overdue when the case opened", "money"),
    "accounts_in_case_count": ("{v} account(s) in this case", "n"),
    "product": ("Product in collections: {v}", "cat"),
    "case_open_reason": ("Case opened because of: {v}", "cat"),
    "case_dpd_asof": ("{v} days past due now", "n"),
    "case_overdue_asof": ("{v} overdue now", "money"),
    "days_since_open": ("Case open for {v} days", "n"),
    "prior_cases_total": ("{v} earlier collections case(s)", "n"),
    "prior_cases_365d": ("{v} earlier collections case(s) in the last year", "n"),
    "prior_cases_cured": ("Cured {v} earlier collections case(s)", "n"),
    "prior_cure_rate": ("Cured {v} of earlier collections cases", "pct"),
    "prior_avg_days_to_cure": ("Earlier cases cured in {v} days on average", "n"),
    "prior_chargeoffs": ("{v} earlier case(s) charged off", "n"),
    "days_since_prev_case": ("Previous collections case {v} days ago", "n"),
    "ams_worst_dpd_last": ("Worst account was {v} days past due at the last quarter-end", "n"),
    "ams_worst_dpd_prev": ("Worst account was {v} days past due two quarter-ends ago", "n"),
    "ams_worst_dpd_slope": ("Worst days past due changed by {v} between the last two quarter-ends", "signed"),
    "ams_max_dpd_12m": ("Up to {v} days past due in the last 12 months", "n"),
    "ams_times_30dpd_12m": ("{v} account-quarter(s) at 30+ days past due in 12 months", "n"),
    "ams_times_60dpd_12m": ("{v} account-quarter(s) at 60+ days past due in 12 months", "n"),
    "ams_revolving_util_last": ("Card and credit-line balances at {v} of the limit", "pct"),
    "ams_debt_balance_last": ("{v} owed on credit products", "money"),
    "ams_paid_to_min_last": ("Paid {v} of the minimum due at the last quarter-end", "pct"),
    "ams_overlimit_last": ("{v} account(s) over the limit", "n"),
    "ams_days_since_snapshot": ("Latest account snapshot is {v} days old", "n"),
    "loan_instalments_due_180d": ("{v} loan instalment(s) due in 6 months", "n"),
    "loan_paid_to_due_180d": ("Paid {v} of scheduled loan instalments in 6 months", "pct"),
    "loan_unpaid_180d": ("{v} loan instalment(s) unpaid in 6 months", "n"),
    "loan_paid_late_180d": ("{v} loan instalment(s) paid late in 6 months", "n"),
    "loan_max_days_late_180d": ("Loan instalments paid up to {v} days late", "n"),
    "loan_nsf_180d": ("{v} pre-authorised debit(s) returned NSF in 6 months", "n"),
    "card_statements_due_6m": ("{v} card statement(s) due in 6 months", "n"),
    "card_min_paid_rate_6m": ("Paid the card minimum on time on {v} of statements", "pct"),
    "card_full_paid_rate_6m": ("Paid the card in full on {v} of statements", "pct"),
    "card_paid_to_min_6m": ("Card payments were {v} of the minimum due", "pct"),
    "card_util_last": ("Card balance at {v} of the limit", "pct"),
    "card_dpd_at_statement_last": ("Card {v} days past due on the last statement", "n"),
    "card_cycles_delinquent_last": ("Card {v} cycle(s) delinquent on the last statement", "n"),
    "card_cash_advances_6m": ("{v} in card cash advances in 6 months", "money"),
    "txn_payroll_90d": ("{v} in payroll deposits in the last 90 days", "money"),
    "txn_payroll_prev_90d": ("{v} in payroll deposits in the 90 days before that", "money"),
    "txn_payroll_change_ratio": ("Payroll deposits changed by {v} versus the previous 90 days", "signed_pct"),
    "txn_days_since_payroll": ("Last payroll deposit {v} days ago", "n"),
    "txn_debt_payments_30d": ("{v} paid to loans and cards from deposit accounts in 30 days", "money"),
    "txn_outflow_90d": ("{v} spent from deposit accounts in 90 days", "money"),
    "txn_inflow_90d": ("{v} received into deposit accounts in 90 days", "money"),
    "txn_net_flow_90d": ("Net cash flow of {v} in 90 days", "money"),
    "txn_pad_debits_90d": ("{v} pre-authorised debit(s) in 90 days", "n"),
    "txn_balance_last": ("{v} in deposit accounts", "money"),
    "salary_last_month_amount": ("{v} salary last month", "money"),
    "salary_change_3m": ("Salary changed by {v} over 3 months", "signed_pct"),
    "salary_gap_months_6m": ("{v} month(s) without the usual salary in 6 months", "n"),
    "payroll_delay_days": ("Salary arrived {v} days later than usual", "n"),
    "payroll_employer_match": ("Salary is paid by the employer on file", "flag"),
    "pay_frequency_mismatch": ("Salary arrives on a different schedule than the one on file", "flag"),
    "bureau_score_last": ("Bureau score {v}", "n"),
    "bureau_score_6m_ago": ("Bureau score was {v} six months ago", "n"),
    "bureau_score_change_6m": ("Bureau score changed by {v} points in 6 months", "signed"),
    "bureau_util_last": ("Bureau revolving utilisation {v}", "pct"),
    "bureau_delinquent_trades_last": ("{v} delinquent trade(s) at the bureau", "n"),
    "bureau_hard_inquiries_6m_last": ("{v} hard credit inquiry(ies) in 6 months", "n"),
    "bureau_days_since_pull": ("Bureau pulled {v} days ago", "n"),
    "ptp_count_365d": ("{v} promise(s) to pay in the last year", "n"),
    "ptp_kept_count": ("Kept {v} past promise(s) to pay", "n"),
    "prior_broken_ptp_count": ("Broke {v} past promise(s) to pay", "n"),
    "ptp_kept_ratio": ("Kept {v} of past promises to pay", "pct"),
    "ptp_broken_90d": ("Broke {v} promise(s) to pay in the last 90 days", "n"),
    "ptp_open_count": ("{v} promise(s) to pay still open", "n"),
    "ptp_open_amount": ("{v} promised and not yet due", "money"),
    "ptp_open_days_to_due": ("Next promised payment due in {v} days", "n"),
    "ptp_last_to_overdue_ratio": ("Last promise covered {v} of the overdue amount", "pct"),
    "ptp_days_since_last": ("Last promise to pay {v} days ago", "n"),
    "contacts_out_7d": ("{v} outbound contact(s) in 7 days", "n"),
    "contacts_out_30d": ("{v} outbound contact(s) in 30 days", "n"),
    "contacts_out_90d": ("{v} outbound contact(s) in 90 days", "n"),
    "contacts_inbound_90d": ("Customer contacted us {v} time(s) in 90 days", "n"),
    "call_attempts_90d": ("{v} call attempt(s) in 90 days", "n"),
    "call_rpc_rate_90d": ("Answered {v} of calls in 90 days", "pct"),
    "call_rpc_rate_daytime_365d": ("Answered {v} of daytime calls in a year", "pct"),
    "call_rpc_rate_evening_365d": ("Answered {v} of evening calls in a year", "pct"),
    "rpc_count_365d": ("Reached the customer {v} time(s) in a year", "n"),
    "ptp_on_contact_90d": ("Promised to pay on {v} contact(s) in 90 days", "n"),
    "refused_on_contact_365d": ("Refused to pay on {v} contact(s) in a year", "n"),
    "days_since_rpc": ("Last reached the customer {v} days ago", "n"),
    "sms_reply_rate_365d": ("Replied to {v} of texts", "pct"),
    "payment_links_sent_365d": ("{v} payment link(s) sent in a year", "n"),
    "link_click_rate_365d": ("Clicked {v} of payment links", "pct"),
    "link_payment_rate_365d": ("Paid after {v} of payment-link clicks", "pct"),
    "email_click_rate_365d": ("Clicked {v} of collection emails", "pct"),
    "payments_on_contact_90d": ("Paid during {v} contact(s) in 90 days", "n"),
    "payment_amount_on_contact_90d": ("{v} paid during contacts in 90 days", "money"),
    "disputes_raised_365d": ("Raised {v} dispute(s) in a year", "n"),
    "complaints_raised_365d": ("Raised {v} complaint(s) in a year", "n"),
    "cease_requested_365d": ("Asked us to stop contact in the last year", "flag"),
    "callbacks_requested_30d": ("Asked for {v} callback(s) in 30 days", "n"),
    "text_docs_90d": ("{v} agent note(s) or call(s) in 90 days", "n"),
    "dispute_text_90d": ("Notes or calls mention a dispute ({v} in 90 days)", "n"),
    "complaint_text_90d": ("Notes or calls mention a complaint ({v} in 90 days)", "n"),
    "cease_request_text": ("A note or call records a request to stop contact", "flag"),
    "insolvency_text_365d": ("A note or call mentions bankruptcy or a consumer proposal", "flag"),
    "broken_promise_language": ("Uncertain promise language in notes or calls ({v} in 90 days)", "n"),
    "refusal_text_90d": ("Refused to pay in a note or call ({v} in 90 days)", "n"),
    "ptp_text_90d": ("Offered a payment amount in a note or call ({v} in 90 days)", "n"),
    "negative_sentiment_text_90d": ("Frustrated or hostile in notes or calls ({v} in 90 days)", "n"),
    "stated_reason_text_last": ("Last stated reason for paying late: {v}", "cat"),
}

NO_HISTORY = {"pct", "signed", "signed_pct"}  # NULL = no history; not worth a reason
# Data-freshness and volume bookkeeping: they move the score but are not something an agent can act on or explain
# to a customer, so they are never shown as a reason (the next-strongest feature is used instead).
NOT_A_REASON = {"ams_days_since_snapshot", "bureau_days_since_pull", "card_statements_due_6m",
                "loan_instalments_due_180d", "text_docs_90d", "accounts_in_case_count", "entry_dpd"}


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def fmt(value: Any, kind: str) -> str:
    if kind == "cat":
        return str(value).replace("_", " ")
    v = float(value)
    if kind == "money":
        return f"${v:,.0f}" if v >= 0 else f"-${-v:,.0f}"
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "signed":
        return f"{v:+,.0f}"
    if kind == "signed_pct":
        return f"{v:+.0%}"
    return f"{v:,.0f}" if abs(v - round(v)) < 1e-9 else f"{v:,.1f}"


def feature_text(name: str, value: Any) -> str | None:
    """The customer's value in plain English, or None when there is nothing to say (no history / zero flag)."""
    tpl, kind = TEMPLATES.get(name, (None, None))
    if tpl is None or _missing(value):
        return None
    if kind == "flag":
        return tpl if float(value) > 0 else None
    return tpl.format(v=fmt(value, kind))


def direction(contribution: float) -> str:
    return "makes a payment more likely" if contribution > 0 else "makes a payment less likely"


def shap_reasons(contrib: dict[str, float], values: dict[str, Any], k: int = 3) -> list[ReasonCode]:
    """Top-k features by |contribution| that have a sayable value -> ReasonCode (code R_MODEL_<FEATURE>)."""
    out: list[ReasonCode] = []
    for name, c in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
        if name == "bias" or name in NOT_A_REASON or abs(c) < 1e-3:
            continue
        text = feature_text(name, values.get(name))
        if not text:
            continue
        v = values.get(name)
        out.append(ReasonCode(code=f"R_MODEL_{name.upper()}", text=f"{text} ({direction(c)})", feature=name,
                              value=None if _missing(v) else (v if isinstance(v, str) else round(float(v), 4)),
                              contribution=round(float(c), 4)))
        if len(out) >= k:
            break
    return out
