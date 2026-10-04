"""THE feature registry: one definition per feature, used for both training (offline) and live scoring (online).

Concepts mirror Feast (we do not run Feast itself, see docs/handoff/layer3_features.md "Design"):
* entity        -> `case_id` at a decision date `as_of_date` (customer-level history is reached through the case's
                   `golden_customer_id`)
* feature view  -> `FeatureView`: one parameterised DuckDB SQL per family. It reads a spine table (`{spine}`:
                   case_id, as_of_date, golden_customer_id, ...) and returns one row per (case_id, as_of_date)
* feature       -> `Feature`: name, description, source columns, `decision_allowed` (yes | safeguard_only | no),
                   fill value for "no history", owner

Point-in-time rule (every view): only rows with an event timestamp/date STRICTLY BEFORE `as_of_date` are read, and
outcomes of past events count only if they were known before `as_of_date` (e.g. a promise counts as broken only when
its status changed before as_of). The training set runs these views with as_of_date = case_open_date; the online
store runs the same views with as_of_date = 2026-09-28 for open cases.

No protected attribute or proxy is read (governance/column_tags.yaml); features/feature_list.yaml is generated from
this registry (`write_feature_list`) and checked by the governance CI test.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import yaml

from features import config
from features.config import sql_str


@dataclass(frozen=True)
class Feature:
    name: str
    description: str
    source: tuple[str, ...]
    decision_allowed: str = "yes"
    fill: float | None = None  # value when the customer has no history in the window (counts -> 0)
    dtype: str = "DOUBLE"  # DOUBLE | VARCHAR
    # decision_allowed='no' quasi-identifier sources used only inside a comparison (the feature is the match flag;
    # the value itself never reaches the model). governance/checks.py allows exactly these, never protected / proxies.
    comparison_only: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureView:
    name: str
    family: str
    description: str
    sql: str  # uses {spine}; must return case_id, as_of_date and every feature column
    features: tuple[Feature, ...]
    entity: str = "case_id"
    owner: str = config.OWNER
    lookback_days: int | None = None
    tables: tuple[str, ...] = field(default_factory=tuple)

    def render(self, spine: str) -> str:
        return self.sql.format(spine=spine)


def F(name, description, source, decision_allowed="yes", fill=None, dtype="DOUBLE", comparison_only=()) -> Feature:
    src = tuple(source) if isinstance(source, (list, tuple)) else (source,)
    return Feature(name, description, src, decision_allowed, fill, dtype, tuple(comparison_only))


# ============================================================================================ sources
SOURCES = {
    "src_cases": config.SILVER / "collections_cases.parquet",
    "src_case360": config.GOLD / "case_360.parquet",
    "src_ce": config.GOLD / "contact_events.parquet",
    "src_ptp": config.SILVER / "promises_to_pay.parquet",
    "src_ams": config.SILVER / "account_monthly_snapshot.parquet",
    "src_li": config.SILVER / "loan_instalments.parquet",
    "src_cs": config.SILVER / "card_statements.parquet",
    "src_txn": config.SILVER / "transactions.parquet",
    "src_sal": config.SILVER / "salary_credit_history.parquet",
    "src_bh": config.SILVER / "bureau_history.parquet",
    "src_ext": config.SILVER / "external.parquet",
    "src_xw": config.IDENTITY / "identity_crosswalk.parquet",
    "src_axw": config.IDENTITY / "account_crosswalk.parquet",
    "src_text": config.TEXT_INSIGHTS,
}


def register_sources(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Views over the Layer 1 Parquet (and text_insights when built). Returns the missing sources."""
    missing = []
    # resolved at call time (sample builds re-root outputs)
    sources = dict(SOURCES, src_text=config.TEXT_INSIGHTS, src_paymatch=config.FEATURES_DIR / "payroll_employer_match.parquet")
    for name, path in sources.items():
        if Path(path).exists():
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sql_str(Path(path).as_posix())})")
        else:
            missing.append(name)
    return missing


# ============================================================================================ views
# Conventions inside the SQL: `s` is the spine row, `{spine}` the spine table. Each view joins INNER and the
# assembler LEFT JOINs the result back to the spine (missing = no history -> Feature.fill).

CASE_CONTEXT = FeatureView(
    name="case_context",
    family="delinquency",
    description="The case as it looked at the decision date: entry DPD/overdue, product, open reason, and the DPD/"
                "overdue estimated from the latest contact on the case before as_of (open-time columns only; current-"
                "state case columns such as current_dpd, total_overdue, outcome are never used).",
    tables=("collections_cases", "contact_history"),
    sql="""
WITH lc AS (
    SELECT s.case_id, s.as_of_date,
           arg_max(e.dpd_at_contact, e.contact_ts_utc) AS dpd_c,
           arg_max(e.overdue_at_contact, e.contact_ts_utc) AS od_c,
           max(e.contact_ts_utc)::DATE AS ts_c
    FROM {spine} s
    JOIN src_ce e ON e.case_id = s.case_id AND e.contact_ts_utc < s.as_of_date AND e.dpd_at_contact IS NOT NULL
    GROUP BY s.case_id, s.as_of_date
)
SELECT s.case_id, s.as_of_date,
       c.entry_dpd::DOUBLE AS entry_dpd,
       c.entry_overdue::DOUBLE AS entry_overdue,
       c.accounts_in_case_count::DOUBLE AS accounts_in_case_count,
       c.primary_product AS product,
       c.case_open_reason AS case_open_reason,
       coalesce(lc.dpd_c + date_diff('day', lc.ts_c, s.as_of_date),
                c.entry_dpd + date_diff('day', c.case_open_date, s.as_of_date))::DOUBLE AS case_dpd_asof,
       coalesce(lc.od_c, c.entry_overdue)::DOUBLE AS case_overdue_asof
FROM {spine} s
JOIN src_cases c USING (case_id)
LEFT JOIN lc ON lc.case_id = s.case_id AND lc.as_of_date = s.as_of_date
""",
    features=(
        F("entry_dpd", "Days past due when the case entered collections", "collections_cases.entry_dpd"),
        F("entry_overdue", "Overdue amount (CAD) when the case entered collections", "collections_cases.entry_overdue"),
        F("accounts_in_case_count", "Number of accounts in the case", "collections_cases.accounts_in_case_count"),
        F("product", "Primary product of the case (categorical)", "collections_cases.primary_product",
          dtype="VARCHAR"),
        F("case_open_reason", "Why the case opened: missed_payment / returned_pad / overlimit / manual (categorical)",
          "collections_cases.case_open_reason", dtype="VARCHAR"),
        F("case_dpd_asof", "DPD at as_of: latest DPD seen on a contact for this case + days since, else entry DPD "
          "+ days since open (= entry_dpd at case open)",
          ["collections_cases.entry_dpd", "contact_history.dpd_at_contact", "collections_cases.case_open_date"]),
        F("case_overdue_asof", "Overdue at as_of: latest overdue seen on a contact for this case, else entry overdue",
          ["collections_cases.entry_overdue", "contact_history.overdue_at_contact"]),
    ),
)

CASE_HISTORY = FeatureView(
    name="case_history",
    family="delinquency",
    lookback_days=None,
    description="The customer's earlier collections cases (all systems via golden_customer_id), counting outcomes "
                "only when they were known before as_of.",
    tables=("collections_cases",),
    sql="""
WITH p AS (
    SELECT g.golden_customer_id, c.case_id, c.case_open_date, c.cure_date, c.days_to_cure, c.outcome, c.outcome_date
    FROM src_cases c JOIN src_case360 g USING (case_id)
    WHERE g.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
)
SELECT s.case_id, s.as_of_date,
       count(*)::DOUBLE AS prior_cases_total,
       count(*) FILTER (WHERE p.case_open_date >= s.as_of_date - INTERVAL 365 DAY)::DOUBLE AS prior_cases_365d,
       count(*) FILTER (WHERE p.cure_date < s.as_of_date)::DOUBLE AS prior_cases_cured,
       (count(*) FILTER (WHERE p.cure_date < s.as_of_date))::DOUBLE
           / nullif(count(*) FILTER (WHERE p.outcome_date < s.as_of_date), 0) AS prior_cure_rate,
       avg(p.days_to_cure) FILTER (WHERE p.cure_date < s.as_of_date)::DOUBLE AS prior_avg_days_to_cure,
       count(*) FILTER (WHERE p.outcome = 'charged_off' AND p.outcome_date < s.as_of_date)::DOUBLE
           AS prior_chargeoffs,
       date_diff('day', max(p.case_open_date), s.as_of_date)::DOUBLE AS days_since_prev_case
FROM {spine} s
JOIN p ON p.golden_customer_id = s.golden_customer_id AND p.case_open_date < s.as_of_date AND p.case_id <> s.case_id
GROUP BY s.case_id, s.as_of_date
""",
    features=(
        F("prior_cases_total", "Earlier collections cases of this customer (any product)",
          "collections_cases.case_open_date", fill=0),
        F("prior_cases_365d", "Earlier cases opened in the 365 days before as_of", "collections_cases.case_open_date",
          fill=0),
        F("prior_cases_cured", "Earlier cases cured before as_of", "collections_cases.cure_date", fill=0),
        F("prior_cure_rate", "Cured / closed among earlier cases closed before as_of",
          ["collections_cases.cure_date", "collections_cases.outcome_date"]),
        F("prior_avg_days_to_cure", "Average days to cure of earlier cured cases", "collections_cases.days_to_cure"),
        F("prior_chargeoffs", "Earlier cases charged off before as_of",
          ["collections_cases.outcome", "collections_cases.outcome_date"], fill=0),
        F("days_since_prev_case", "Days since the previous case opened", "collections_cases.case_open_date"),
    ),
)

DELINQUENCY = FeatureView(
    name="account_delinquency",
    family="delinquency",
    lookback_days=366,
    description="Quarter-end account snapshots (account_monthly_snapshot holds quarter-ends only) of all the "
                "customer's accounts: worst DPD at the latest and previous snapshot before as_of, the slope, 12-month "
                "counts of 30+/60+ DPD, revolving utilisation and payment vs minimum due.",
    tables=("account_monthly_snapshot",),
    sql="""
WITH cm AS (
    SELECT x.golden_customer_id, a.month_end_date AS d,
           max(a.dpd) AS worst_dpd,
           count(*) FILTER (WHERE a.dpd >= 30) AS n30,
           count(*) FILTER (WHERE a.dpd >= 60) AS n60,
           sum(a.balance) FILTER (WHERE a.product_type IN ('card', 'unsecured_loc', 'student_loc')) AS rev_bal,
           sum(a.limit_or_original_amount) FILTER (WHERE a.product_type IN ('card', 'unsecured_loc', 'student_loc'))
               AS rev_lim,
           sum(a.balance) FILTER (WHERE a.product_type NOT IN ('savings', 'tfsa_savings', 'chequing')) AS debt_bal,
           sum(a.minimum_due) AS min_due,
           sum(a.payment_made) AS paid,
           count(*) FILTER (WHERE a.overlimit_flag) AS n_overlimit
    FROM src_ams a JOIN src_axw x USING (account_id)
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine}) AND a.month_end_date IS NOT NULL
    GROUP BY ALL
), j AS (
    SELECT s.case_id, s.as_of_date, cm.*,
           row_number() OVER (PARTITION BY s.case_id, s.as_of_date ORDER BY cm.d DESC) AS rn
    FROM {spine} s
    JOIN cm ON cm.golden_customer_id = s.golden_customer_id AND cm.d < s.as_of_date
           AND cm.d >= s.as_of_date - INTERVAL 366 DAY
), a AS (
    SELECT case_id, as_of_date,
           max(worst_dpd) FILTER (WHERE rn = 1)::DOUBLE AS ams_worst_dpd_last,
           max(worst_dpd) FILTER (WHERE rn = 2)::DOUBLE AS ams_worst_dpd_prev,
           max(worst_dpd)::DOUBLE AS ams_max_dpd_12m,
           sum(n30)::DOUBLE AS ams_times_30dpd_12m,
           sum(n60)::DOUBLE AS ams_times_60dpd_12m,
           max(rev_bal / nullif(rev_lim, 0)) FILTER (WHERE rn = 1)::DOUBLE AS ams_revolving_util_last,
           max(debt_bal) FILTER (WHERE rn = 1)::DOUBLE AS ams_debt_balance_last,
           max(paid / nullif(min_due, 0)) FILTER (WHERE rn = 1)::DOUBLE AS ams_paid_to_min_last,
           max(n_overlimit) FILTER (WHERE rn = 1)::DOUBLE AS ams_overlimit_last,
           max(date_diff('day', d, as_of_date)) FILTER (WHERE rn = 1)::DOUBLE AS ams_days_since_snapshot
    FROM j GROUP BY case_id, as_of_date
)
SELECT *, ams_worst_dpd_last - ams_worst_dpd_prev AS ams_worst_dpd_slope FROM a
""",
    features=(
        F("ams_worst_dpd_last", "Worst DPD across the customer's accounts at the latest quarter-end before as_of",
          "account_monthly_snapshot.dpd"),
        F("ams_worst_dpd_prev", "Worst DPD at the quarter-end before that", "account_monthly_snapshot.dpd"),
        F("ams_worst_dpd_slope", "Change in worst DPD between the last two quarter-ends (+ = worsening)",
          "account_monthly_snapshot.dpd"),
        F("ams_max_dpd_12m", "Max DPD over quarter-ends in the 12 months before as_of", "account_monthly_snapshot.dpd"),
        F("ams_times_30dpd_12m", "Account-quarters at 30+ DPD in the 12 months before as_of",
          "account_monthly_snapshot.dpd", fill=0),
        F("ams_times_60dpd_12m", "Account-quarters at 60+ DPD in the 12 months before as_of",
          "account_monthly_snapshot.dpd", fill=0),
        F("ams_revolving_util_last", "Card + line of credit balance / limit at the latest quarter-end",
          ["account_monthly_snapshot.balance", "account_monthly_snapshot.limit_or_original_amount"]),
        F("ams_debt_balance_last", "Total balance of credit products at the latest quarter-end",
          "account_monthly_snapshot.balance"),
        F("ams_paid_to_min_last", "Payment made / minimum due at the latest quarter-end",
          ["account_monthly_snapshot.payment_made", "account_monthly_snapshot.minimum_due"]),
        F("ams_overlimit_last", "Accounts over limit at the latest quarter-end", "account_monthly_snapshot.overlimit_flag"),
        F("ams_days_since_snapshot", "Age (days) of the latest quarter-end snapshot",
          "account_monthly_snapshot.month_end_date"),
    ),
)

LOAN_PAYMENTS = FeatureView(
    name="loan_payments",
    family="payments",
    lookback_days=180,
    description="Loan instalments due in the 180 days before as_of: paid vs scheduled (payments counted only if "
                "paid before as_of), late and unpaid instalments, PAD NSF failures.",
    tables=("loan_instalments",),
    sql="""
WITH li AS (
    SELECT x.golden_customer_id, l.due_date, l.due_amount, l.paid_amount, l.paid_date, l.days_late_when_paid,
           l.pad_result, l.pad_attempt_date
    FROM src_li l JOIN src_axw x ON x.account_id = l.loan_id
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
)
SELECT s.case_id, s.as_of_date,
       count(*)::DOUBLE AS loan_instalments_due_180d,
       (sum(CASE WHEN li.paid_date < s.as_of_date THEN li.paid_amount ELSE 0 END)
           / nullif(sum(li.due_amount), 0))::DOUBLE AS loan_paid_to_due_180d,
       count(*) FILTER (WHERE li.paid_date IS NULL OR li.paid_date >= s.as_of_date)::DOUBLE AS loan_unpaid_180d,
       count(*) FILTER (WHERE li.paid_date < s.as_of_date AND li.days_late_when_paid > 0)::DOUBLE
           AS loan_paid_late_180d,
       max(li.days_late_when_paid) FILTER (WHERE li.paid_date < s.as_of_date)::DOUBLE AS loan_max_days_late_180d,
       count(*) FILTER (WHERE li.pad_result = 'nsf' AND coalesce(li.pad_attempt_date, li.due_date) < s.as_of_date)
           ::DOUBLE AS loan_nsf_180d
FROM {spine} s
JOIN li ON li.golden_customer_id = s.golden_customer_id AND li.due_date < s.as_of_date
       AND li.due_date >= s.as_of_date - INTERVAL 180 DAY
GROUP BY s.case_id, s.as_of_date
""",
    features=(
        F("loan_instalments_due_180d", "Loan instalments due in the 180 days before as_of", "loan_instalments.due_date",
          fill=0),
        F("loan_paid_to_due_180d", "Amount paid (before as_of) / amount scheduled, 180 days",
          ["loan_instalments.paid_amount", "loan_instalments.due_amount", "loan_instalments.paid_date"]),
        F("loan_unpaid_180d", "Instalments due in 180 days and still unpaid at as_of",
          ["loan_instalments.paid_date", "loan_instalments.due_date"], fill=0),
        F("loan_paid_late_180d", "Instalments paid late (before as_of), 180 days",
          "loan_instalments.days_late_when_paid", fill=0),
        F("loan_max_days_late_180d", "Max days late of instalments paid before as_of, 180 days",
          "loan_instalments.days_late_when_paid"),
        F("loan_nsf_180d", "Pre-authorised debit (PAD) attempts returned NSF, 180 days",
          ["loan_instalments.pad_result", "loan_instalments.pad_attempt_date"], fill=0),
    ),
)

CARD_PAYMENTS = FeatureView(
    name="card_payments",
    family="payments",
    lookback_days=210,
    description="Card statements: min-payment and full-payment rates for statements DUE before as_of (6 months), "
                "payment / minimum due, latest utilisation and DPD at statement, cash advances.",
    tables=("card_statements",),
    sql="""
WITH cs AS (
    SELECT x.golden_customer_id, c.statement_date, c.due_date, c.min_paid_flag, c.paid_in_full_flag,
           c.amount_paid_by_due, c.minimum_due, c.closing_balance, c.credit_limit_at_statement, c.dpd_at_statement,
           c.cycles_delinquent_at_statement, c.cash_advances_amount
    FROM src_cs c JOIN src_axw x ON x.account_id = c.card_account_id
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
)
SELECT s.case_id, s.as_of_date,
       count(*) FILTER (WHERE cs.due_date < s.as_of_date AND cs.due_date >= s.as_of_date - INTERVAL 180 DAY)::DOUBLE
           AS card_statements_due_6m,
       avg(cs.min_paid_flag::INT) FILTER (WHERE cs.due_date < s.as_of_date
           AND cs.due_date >= s.as_of_date - INTERVAL 180 DAY)::DOUBLE AS card_min_paid_rate_6m,
       avg(cs.paid_in_full_flag::INT) FILTER (WHERE cs.due_date < s.as_of_date
           AND cs.due_date >= s.as_of_date - INTERVAL 180 DAY)::DOUBLE AS card_full_paid_rate_6m,
       (sum(cs.amount_paid_by_due) FILTER (WHERE cs.due_date < s.as_of_date
           AND cs.due_date >= s.as_of_date - INTERVAL 180 DAY)
        / nullif(sum(cs.minimum_due) FILTER (WHERE cs.due_date < s.as_of_date
           AND cs.due_date >= s.as_of_date - INTERVAL 180 DAY), 0))::DOUBLE AS card_paid_to_min_6m,
       arg_max(cs.closing_balance / nullif(cs.credit_limit_at_statement, 0), cs.statement_date)::DOUBLE
           AS card_util_last,
       arg_max(cs.dpd_at_statement, cs.statement_date)::DOUBLE AS card_dpd_at_statement_last,
       arg_max(cs.cycles_delinquent_at_statement, cs.statement_date)::DOUBLE AS card_cycles_delinquent_last,
       sum(cs.cash_advances_amount) FILTER (WHERE cs.statement_date >= s.as_of_date - INTERVAL 180 DAY)::DOUBLE
           AS card_cash_advances_6m
FROM {spine} s
JOIN cs ON cs.golden_customer_id = s.golden_customer_id AND cs.statement_date < s.as_of_date
       AND cs.statement_date >= s.as_of_date - INTERVAL 210 DAY
GROUP BY s.case_id, s.as_of_date
""",
    features=(
        F("card_statements_due_6m", "Card statements with a due date in the 180 days before as_of",
          "card_statements.due_date", fill=0),
        F("card_min_paid_rate_6m", "Share of those statements where the minimum was paid by the due date",
          "card_statements.min_paid_flag"),
        F("card_full_paid_rate_6m", "Share paid in full", "card_statements.paid_in_full_flag"),
        F("card_paid_to_min_6m", "Amount paid by due date / minimum due, 6 months",
          ["card_statements.amount_paid_by_due", "card_statements.minimum_due"]),
        F("card_util_last", "Closing balance / credit limit on the latest statement before as_of",
          ["card_statements.closing_balance", "card_statements.credit_limit_at_statement"]),
        F("card_dpd_at_statement_last", "DPD on the latest statement before as_of", "card_statements.dpd_at_statement"),
        F("card_cycles_delinquent_last", "Cycles delinquent on the latest statement",
          "card_statements.cycles_delinquent_at_statement"),
        F("card_cash_advances_6m", "Cash advances (CAD) on statements in the 180 days before as_of",
          "card_statements.cash_advances_amount", fill=0),
    ),
)

CASHFLOW_TXN = FeatureView(
    name="cashflow_transactions",
    family="cashflow",
    lookback_days=180,
    description="Deposit-account transactions of the customer, 180 days before as_of: payroll in the last 90 days vs "
                "the 90 before, days since the last payroll credit, debt payments, in/out flow and the latest "
                "balance. Government benefit credits are excluded (benefit_type is a proxy, e.g. child benefit). "
                "transactions.returned_flag is never set in this release, so NSF comes from loan PADs.",
    tables=("transactions",),
    sql="""
WITH t AS (
    SELECT x.golden_customer_id, t.account_id, t.posting_date AS d, t.txn_ts, abs(t.amount) AS amt, t.direction,
           t.txn_type, t.balance_after
    FROM src_txn t JOIN src_axw x USING (account_id)
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine}) AND t.txn_type <> 'government_benefit'
), j AS (
    SELECT s.case_id, s.as_of_date, t.*
    FROM {spine} s
    JOIN t ON t.golden_customer_id = s.golden_customer_id AND t.d < s.as_of_date
          AND t.d >= s.as_of_date - INTERVAL 180 DAY
), bal AS (
    SELECT case_id, as_of_date, sum(b) AS bal FROM (
        SELECT case_id, as_of_date, account_id, arg_max(balance_after, txn_ts) AS b FROM j GROUP BY ALL
    ) GROUP BY ALL
), a AS (
    SELECT case_id, as_of_date,
           coalesce(sum(amt) FILTER (WHERE txn_type = 'payroll' AND d >= as_of_date - INTERVAL 90 DAY), 0)::DOUBLE
               AS txn_payroll_90d,
           coalesce(sum(amt) FILTER (WHERE txn_type = 'payroll' AND d < as_of_date - INTERVAL 90 DAY), 0)::DOUBLE
               AS txn_payroll_prev_90d,
           date_diff('day', max(d) FILTER (WHERE txn_type = 'payroll'), as_of_date)::DOUBLE AS txn_days_since_payroll,
           coalesce(sum(amt) FILTER (WHERE txn_type IN ('loan_payment', 'card_payment')
               AND d >= as_of_date - INTERVAL 30 DAY), 0)::DOUBLE AS txn_debt_payments_30d,
           coalesce(sum(amt) FILTER (WHERE direction = 'debit' AND d >= as_of_date - INTERVAL 90 DAY), 0)::DOUBLE
               AS txn_outflow_90d,
           coalesce(sum(amt) FILTER (WHERE direction = 'credit' AND d >= as_of_date - INTERVAL 90 DAY), 0)::DOUBLE
               AS txn_inflow_90d,
           count(*) FILTER (WHERE txn_type = 'pad' AND d >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS txn_pad_debits_90d
    FROM j GROUP BY case_id, as_of_date
)
SELECT a.*,
       CASE WHEN a.txn_payroll_prev_90d > 0 THEN a.txn_payroll_90d / a.txn_payroll_prev_90d - 1 END
           AS txn_payroll_change_ratio,
       a.txn_inflow_90d - a.txn_outflow_90d AS txn_net_flow_90d,
       bal.bal::DOUBLE AS txn_balance_last
FROM a LEFT JOIN bal USING (case_id, as_of_date)
""",
    features=(
        F("txn_payroll_90d", "Payroll credits (CAD) in the 90 days before as_of",
          ["transactions.txn_type", "transactions.amount"], fill=0),
        F("txn_payroll_prev_90d", "Payroll credits in days 91-180 before as_of",
          ["transactions.txn_type", "transactions.amount"], fill=0),
        F("txn_payroll_change_ratio", "Payroll last 90 days / previous 90 days - 1 (income drop < 0)",
          ["transactions.txn_type", "transactions.amount"]),
        F("txn_days_since_payroll", "Days since the last payroll credit (within 180 days)",
          ["transactions.txn_type", "transactions.posting_date"]),
        F("txn_debt_payments_30d", "Loan + card payments out of deposit accounts, 30 days",
          ["transactions.txn_type", "transactions.amount"], fill=0),
        F("txn_outflow_90d", "Debits (CAD), 90 days", ["transactions.direction", "transactions.amount"], fill=0),
        F("txn_inflow_90d", "Credits excl. government benefits (CAD), 90 days",
          ["transactions.direction", "transactions.amount", "transactions.txn_type"], fill=0),
        F("txn_net_flow_90d", "Inflow - outflow, 90 days", ["transactions.direction", "transactions.amount"], fill=0),
        F("txn_pad_debits_90d", "Pre-authorised debits, 90 days", "transactions.txn_type", fill=0),
        F("txn_balance_last", "Sum of the latest balance on each deposit account before as_of",
          "transactions.balance_after"),
    ),
)

CASHFLOW_SALARY = FeatureView(
    name="cashflow_salary",
    family="cashflow",
    lookback_days=220,
    description="Monthly salary credit history: the latest complete month before as_of, 3-month vs previous 3-month "
                "amount change, months with a gap, and payroll delay (day of the latest first credit vs the usual).",
    tables=("salary_credit_history",),
    sql="""
WITH sm AS (
    SELECT x.golden_customer_id,
           last_day(strptime(h.credit_month || '-01', '%Y-%m-%d'))::DATE AS m_end,
           sum(h.credit_amount_total) AS amt,
           sum(h.credit_count) AS cnt,
           bool_or(h.gap_flag) AS gap,
           min(day(h.first_credit_date)) AS first_day
    FROM src_sal h JOIN src_axw x ON x.account_id = h.deposit_account_id
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
    GROUP BY ALL
), j AS (
    SELECT s.case_id, s.as_of_date, sm.*,
           row_number() OVER (PARTITION BY s.case_id, s.as_of_date ORDER BY sm.m_end DESC) AS rn
    FROM {spine} s
    JOIN sm ON sm.golden_customer_id = s.golden_customer_id AND sm.m_end < s.as_of_date
           AND sm.m_end >= s.as_of_date - INTERVAL 220 DAY
)
SELECT case_id, as_of_date,
       max(amt) FILTER (WHERE rn = 1)::DOUBLE AS salary_last_month_amount,
       (avg(amt) FILTER (WHERE rn <= 3) / nullif(avg(amt) FILTER (WHERE rn BETWEEN 4 AND 6), 0) - 1)::DOUBLE
           AS salary_change_3m,
       count(*) FILTER (WHERE rn <= 6 AND (gap OR coalesce(cnt, 0) = 0))::DOUBLE AS salary_gap_months_6m,
       (max(first_day) FILTER (WHERE rn = 1) - avg(first_day) FILTER (WHERE rn BETWEEN 2 AND 7))::DOUBLE
           AS payroll_delay_days
FROM j GROUP BY case_id, as_of_date
""",
    features=(
        F("salary_last_month_amount", "Salary credits in the latest complete month before as_of",
          "salary_credit_history.credit_amount_total"),
        F("salary_change_3m", "Average of the last 3 months / previous 3 months - 1",
          "salary_credit_history.credit_amount_total"),
        F("salary_gap_months_6m", "Months without the usual salary credit, last 6 months",
          ["salary_credit_history.gap_flag", "salary_credit_history.credit_count"], fill=0),
        F("payroll_delay_days", "Day of month of the latest first salary credit minus the average of the 6 months "
          "before (+ = paid later than usual)", "salary_credit_history.first_credit_date"),
    ),
)

PAYROLL_MATCH = FeatureView(
    name="payroll_match",
    family="cashflow",
    lookback_days=120,
    description="Payroll credits (transactions, txn_type payroll) in the 120 days before as_of. "
                "payroll_employer_match: the latest credit's descriptor matches the employer declared in CRM "
                "(features/payroll.py: abbreviation-aware, rapidfuzz fallback; only the flag is used, never the name). "
                "pay_frequency_mismatch: the cadence of the credits (median gap: <= 10 days weekly, <= 20 twice a "
                "month, <= 40 monthly) differs from the declared pay_frequency (biweekly and semi-monthly both count "
                "as twice a month; 'irregular' or fewer than 3 credits -> missing). The declared employer and pay "
                "frequency are CRM values at the snapshot (CRM keeps no history of them).",
    tables=("transactions", "customers"),
    sql="""
WITH p AS (
    SELECT x.golden_customer_id, t.posting_date AS d, t.raw_description
    FROM src_txn t JOIN src_axw x ON x.account_id = t.account_id
    WHERE t.txn_type = 'payroll' AND x.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
), j AS (
    SELECT s.case_id, s.as_of_date, p.d, m.matched, m.declared_pay_frequency,
           row_number() OVER (PARTITION BY s.case_id, s.as_of_date ORDER BY p.d DESC, p.raw_description) AS rn,
           date_diff('day', lag(p.d) OVER (PARTITION BY s.case_id, s.as_of_date ORDER BY p.d, p.raw_description), p.d)
               AS gap
    FROM {spine} s
    JOIN p ON p.golden_customer_id = s.golden_customer_id AND p.d < s.as_of_date
          AND p.d >= s.as_of_date - INTERVAL 120 DAY
    LEFT JOIN src_paymatch m ON m.golden_customer_id = p.golden_customer_id AND m.raw_description = p.raw_description
), a AS (
    SELECT case_id, as_of_date, max(matched::INT) FILTER (WHERE rn = 1) AS match_last,
           max(declared_pay_frequency) AS decl, count(*) AS n, median(gap) FILTER (WHERE gap > 0) AS med_gap
    FROM j GROUP BY case_id, as_of_date
)
SELECT case_id, as_of_date, match_last::DOUBLE AS payroll_employer_match,
       CASE WHEN n < 3 OR med_gap IS NULL OR decl IS NULL OR decl NOT IN ('weekly', 'biweekly', 'semi_monthly', 'monthly')
                 THEN NULL
            WHEN (CASE WHEN med_gap <= 10 THEN 'weekly' WHEN med_gap <= 20 THEN 'twice_monthly'
                       WHEN med_gap <= 40 THEN 'monthly' ELSE 'irregular' END)
               = (CASE decl WHEN 'weekly' THEN 'weekly' WHEN 'monthly' THEN 'monthly' ELSE 'twice_monthly' END)
                 THEN 0 ELSE 1 END::DOUBLE AS pay_frequency_mismatch
FROM a
""",
    features=(
        F("payroll_employer_match", "1 if the latest payroll credit's payer matches the employer declared in CRM "
          "(financial-stability signal; only the match flag is used)",
          ["transactions.raw_description", "transactions.txn_type", "customers.employer_name"],
          comparison_only=["transactions.raw_description", "customers.employer_name"]),
        F("pay_frequency_mismatch", "1 if the observed payroll cadence (120 days) differs from the declared "
          "pay_frequency", ["transactions.posting_date", "transactions.txn_type", "customers.pay_frequency"]),
    ),
)

BUREAU = FeatureView(
    name="bureau",
    family="bureau",
    lookback_days=730,
    description="Credit bureau pulls before as_of (bureau_history + the latest `external` pull, same RS scale; CIF "
                "joined via the identity crosswalk): latest score, its change vs ~6 months earlier, utilisation, "
                "delinquent trades, hard inquiries, staleness.",
    tables=("bureau_history", "external"),
    sql="""
WITH b AS (
    SELECT x.golden_customer_id, h.pull_date, h.risk_score, h.revolving_utilisation, h.delinquent_trades_count,
           h.inquiries_hard_6m
    FROM src_bh h JOIN src_xw x ON x.system = 'core' AND x.source_key = lpad(h.bank_subject_ref, 10, '0')
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
    UNION ALL
    SELECT x.golden_customer_id, e.pull_date, e.risk_score, NULL, NULL, NULL
    FROM src_ext e JOIN src_xw x ON x.system = 'core' AND x.source_key = lpad(e.bank_subject_ref, 10, '0')
    WHERE x.golden_customer_id IN (SELECT golden_customer_id FROM {spine}) AND e.risk_score IS NOT NULL
), j AS (
    SELECT s.case_id, s.as_of_date, b.*
    FROM {spine} s
    JOIN b ON b.golden_customer_id = s.golden_customer_id AND b.pull_date < s.as_of_date
          AND b.pull_date >= s.as_of_date - INTERVAL 730 DAY
), a AS (
    SELECT case_id, as_of_date,
           arg_max(risk_score, pull_date) FILTER (WHERE risk_score IS NOT NULL)::DOUBLE AS bureau_score_last,
           arg_max(risk_score, pull_date) FILTER (WHERE risk_score IS NOT NULL
               AND pull_date <= as_of_date - INTERVAL 180 DAY)::DOUBLE AS bureau_score_6m_ago,
           arg_max(revolving_utilisation, pull_date) FILTER (WHERE revolving_utilisation IS NOT NULL)::DOUBLE
               AS bureau_util_last,
           arg_max(delinquent_trades_count, pull_date) FILTER (WHERE delinquent_trades_count IS NOT NULL)::DOUBLE
               AS bureau_delinquent_trades_last,
           arg_max(inquiries_hard_6m, pull_date) FILTER (WHERE inquiries_hard_6m IS NOT NULL)::DOUBLE
               AS bureau_hard_inquiries_6m_last,
           date_diff('day', max(pull_date), as_of_date)::DOUBLE AS bureau_days_since_pull
    FROM j GROUP BY case_id, as_of_date
)
SELECT *, bureau_score_last - bureau_score_6m_ago AS bureau_score_change_6m FROM a
""",
    features=(
        F("bureau_score_last", "Latest bureau risk score before as_of",
          ["bureau_history.risk_score", "external.risk_score"]),
        F("bureau_score_6m_ago", "Latest score pulled at least 180 days before as_of", "bureau_history.risk_score"),
        F("bureau_score_change_6m", "Score change over ~6 months (- = deteriorating)", "bureau_history.risk_score"),
        F("bureau_util_last", "Revolving utilisation on the latest bureau pull", "bureau_history.revolving_utilisation"),
        F("bureau_delinquent_trades_last", "Delinquent trades on the latest pull",
          "bureau_history.delinquent_trades_count"),
        F("bureau_hard_inquiries_6m_last", "Hard inquiries in 6 months, latest pull", "bureau_history.inquiries_hard_6m"),
        F("bureau_days_since_pull", "Days since the latest bureau pull", ["bureau_history.pull_date",
                                                                          "external.pull_date"]),
    ),
)

PROMISES = FeatureView(
    name="promises",
    family="promises",
    lookback_days=1095,
    description="Promises to pay made by the customer before as_of (3 years, any case). A promise counts as kept / "
                "broken only when its status changed before as_of; otherwise it is open at as_of.",
    tables=("promises_to_pay",),
    sql="""
WITH p AS (
    SELECT g.golden_customer_id, p.ptp_created_ts, p.ptp_due_date, p.ptp_amount, p.ptp_status, p.status_ts,
           p.ptp_to_overdue_ratio
    FROM src_ptp p JOIN src_case360 g USING (case_id)
    WHERE g.golden_customer_id IN (SELECT golden_customer_id FROM {spine})
), j AS (
    SELECT s.case_id, s.as_of_date, p.*,
           (p.ptp_status <> 'open' AND p.status_ts < s.as_of_date) AS resolved
    FROM {spine} s
    JOIN p ON p.golden_customer_id = s.golden_customer_id AND p.ptp_created_ts < s.as_of_date
          AND p.ptp_created_ts >= s.as_of_date - INTERVAL 1095 DAY
), a AS (
    SELECT case_id, as_of_date,
           count(*) FILTER (WHERE ptp_created_ts >= as_of_date - INTERVAL 365 DAY)::DOUBLE AS ptp_count_365d,
           count(*) FILTER (WHERE resolved AND ptp_status IN ('kept', 'partially_kept'))::DOUBLE AS ptp_kept_count,
           count(*) FILTER (WHERE resolved AND ptp_status = 'broken')::DOUBLE AS prior_broken_ptp_count,
           count(*) FILTER (WHERE resolved AND ptp_status = 'broken'
               AND status_ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS ptp_broken_90d,
           count(*) FILTER (WHERE NOT resolved)::DOUBLE AS ptp_open_count,
           coalesce(sum(ptp_amount) FILTER (WHERE NOT resolved), 0)::DOUBLE AS ptp_open_amount,
           date_diff('day', as_of_date, min(ptp_due_date) FILTER (WHERE NOT resolved))::DOUBLE
               AS ptp_open_days_to_due,
           arg_max(ptp_to_overdue_ratio, ptp_created_ts)::DOUBLE AS ptp_last_to_overdue_ratio,
           date_diff('day', max(ptp_created_ts)::DATE, as_of_date)::DOUBLE AS ptp_days_since_last
    FROM j GROUP BY case_id, as_of_date
)
SELECT *, ptp_kept_count / nullif(ptp_kept_count + prior_broken_ptp_count, 0) AS ptp_kept_ratio FROM a
""",
    features=(
        F("ptp_count_365d", "Promises made in the 365 days before as_of", "promises_to_pay.ptp_created_ts", fill=0),
        F("ptp_kept_count", "Promises kept (fully or partly) before as_of",
          ["promises_to_pay.ptp_status", "promises_to_pay.status_ts"], fill=0),
        F("prior_broken_ptp_count", "Promises broken before as_of (3 years)",
          ["promises_to_pay.ptp_status", "promises_to_pay.status_ts"], fill=0),
        F("ptp_kept_ratio", "Kept / (kept + broken) among promises resolved before as_of",
          ["promises_to_pay.ptp_status", "promises_to_pay.status_ts"]),
        F("ptp_broken_90d", "Promises that broke in the 90 days before as_of",
          ["promises_to_pay.ptp_status", "promises_to_pay.status_ts"], fill=0),
        F("ptp_open_count", "Promises still open at as_of", ["promises_to_pay.ptp_status", "promises_to_pay.status_ts"],
          fill=0),
        F("ptp_open_amount", "Amount (CAD) of promises open at as_of", "promises_to_pay.ptp_amount", fill=0),
        F("ptp_open_days_to_due", "Days from as_of to the earliest open promise's due date",
          "promises_to_pay.ptp_due_date"),
        F("ptp_last_to_overdue_ratio", "Promise amount / overdue at creation, latest promise",
          "promises_to_pay.ptp_to_overdue_ratio"),
        F("ptp_days_since_last", "Days since the latest promise was made", "promises_to_pay.ptp_created_ts"),
    ),
)

CONTACTABILITY = FeatureView(
    name="contactability",
    family="contactability",
    lookback_days=365,
    description="De-duplicated contact events of the customer (gold contact_events, unified channel), 365 days "
                "before as_of: contact volume, right-party-contact (RPC) rate by channel and time band, SMS replies, "
                "payment-link click -> payment (not email opens: Apple MPP inflates opens). Link / email / SMS "
                "response outcomes are counted only for contacts at least 7 days before as_of, so a response "
                "that lands after as_of cannot leak in.",
    tables=("contact_history",),
    sql="""
WITH e AS (
    SELECT golden_customer_id, contact_ts_utc AS ts, channel, direction, rpc_flag, contact_hour_local_corrected AS h,
           outcome_code_corrected AS outcome, outcome_inconsistency = 'left_message_but_answered' AS lm_ambiguous,

           sms_delivered_flag, sms_reply_flag, payment_link_id, link_clicked_flag, link_payment_flag,
           email_delivered_flag, email_clicked_flag, payment_taken_flag, payment_amount, dispute_raised_flag,
           complaint_raised_flag, cease_request_flag, hardship_mentioned_flag, callback_requested_flag
    FROM src_ce
    WHERE golden_customer_id IN (SELECT golden_customer_id FROM {spine}) AND channel <> 'system'
), j AS (
    SELECT s.case_id, s.as_of_date, e.* REPLACE (coalesce(e.lm_ambiguous, false) AS lm_ambiguous),
           e.ts < s.as_of_date - INTERVAL 7 DAY AS settled
    FROM {spine} s
    JOIN e ON e.golden_customer_id = s.golden_customer_id AND e.ts < s.as_of_date
          AND e.ts >= s.as_of_date - INTERVAL 365 DAY
)
SELECT case_id, as_of_date,
       count(*) FILTER (WHERE direction = 'outbound' AND ts >= as_of_date - INTERVAL 7 DAY)::DOUBLE
           AS contacts_out_7d,
       count(*) FILTER (WHERE direction = 'outbound' AND ts >= as_of_date - INTERVAL 30 DAY)::DOUBLE
           AS contacts_out_30d,
       count(*) FILTER (WHERE direction = 'outbound' AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS contacts_out_90d,
       count(*) FILTER (WHERE direction = 'inbound' AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS contacts_inbound_90d,
       count(*) FILTER (WHERE channel = 'call' AND direction = 'outbound'
           AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS call_attempts_90d,
       avg(rpc_flag::INT) FILTER (WHERE channel = 'call' AND direction = 'outbound' AND NOT lm_ambiguous
           AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS call_rpc_rate_90d,
       avg(rpc_flag::INT) FILTER (WHERE channel = 'call' AND direction = 'outbound' AND NOT lm_ambiguous
           AND h < 17)::DOUBLE AS call_rpc_rate_daytime_365d,
       avg(rpc_flag::INT) FILTER (WHERE channel = 'call' AND direction = 'outbound' AND NOT lm_ambiguous
           AND h >= 17)::DOUBLE AS call_rpc_rate_evening_365d,
       count(*) FILTER (WHERE outcome = 'PTP' AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS ptp_on_contact_90d,
       count(*) FILTER (WHERE outcome = 'RTP')::DOUBLE AS refused_on_contact_365d,
       count(*) FILTER (WHERE rpc_flag)::DOUBLE AS rpc_count_365d,
       date_diff('day', max(ts) FILTER (WHERE rpc_flag)::DATE, as_of_date)::DOUBLE AS days_since_rpc,
       avg(sms_reply_flag::INT) FILTER (WHERE channel = 'sms' AND sms_delivered_flag AND settled)::DOUBLE
           AS sms_reply_rate_365d,
       count(*) FILTER (WHERE payment_link_id IS NOT NULL AND settled)::DOUBLE AS payment_links_sent_365d,
       avg(link_clicked_flag::INT) FILTER (WHERE payment_link_id IS NOT NULL AND settled)::DOUBLE
           AS link_click_rate_365d,
       avg(link_payment_flag::INT) FILTER (WHERE payment_link_id IS NOT NULL AND settled)::DOUBLE
           AS link_payment_rate_365d,
       avg(email_clicked_flag::INT) FILTER (WHERE channel = 'email' AND email_delivered_flag AND settled)::DOUBLE
           AS email_click_rate_365d,
       count(*) FILTER (WHERE payment_taken_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS payments_on_contact_90d,
       coalesce(sum(payment_amount) FILTER (WHERE payment_taken_flag AND ts >= as_of_date - INTERVAL 90 DAY), 0)
           ::DOUBLE AS payment_amount_on_contact_90d,
       count(*) FILTER (WHERE dispute_raised_flag)::DOUBLE AS disputes_raised_365d,
       count(*) FILTER (WHERE complaint_raised_flag)::DOUBLE AS complaints_raised_365d,
       coalesce(max(cease_request_flag::INT), 0)::DOUBLE AS cease_requested_365d,
       count(*) FILTER (WHERE callback_requested_flag AND ts >= as_of_date - INTERVAL 30 DAY)::DOUBLE
           AS callbacks_requested_30d,
       count(*) FILTER (WHERE hardship_mentioned_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS hardship_mentioned_contacts_90d
FROM j GROUP BY case_id, as_of_date
""",
    features=(
        F("contacts_out_7d", "Outbound contacts (all channels) in the 7 days before as_of",
          ["contact_history.direction", "contact_history.contact_ts_utc"], fill=0),
        F("contacts_out_30d", "Outbound contacts, 30 days", ["contact_history.direction",
                                                             "contact_history.contact_ts_utc"], fill=0),
        F("contacts_out_90d", "Outbound contacts, 90 days", ["contact_history.direction",
                                                             "contact_history.contact_ts_utc"], fill=0),
        F("contacts_inbound_90d", "Customer-initiated contacts (inbound call / IVR / chat), 90 days",
          "contact_history.direction", fill=0),
        F("call_attempts_90d", "Outbound call attempts, 90 days", "contact_history.channel", fill=0),
        F("call_rpc_rate_90d", "Right-party-contact rate of outbound calls, 90 days (LM coded on an answered call is "
          "ambiguous and left out)", ["contact_history.rpc_flag", "contact_history.outcome_code"]),
        F("call_rpc_rate_daytime_365d", "RPC rate of outbound calls before 17:00 customer-local time (recomputed from "
          "UTC in customer_time_zone), 365 days", ["contact_history.rpc_flag", "contact_history.contact_ts_utc",
                                                    "contact_history.customer_time_zone"]),
        F("call_rpc_rate_evening_365d", "RPC rate of outbound calls from 17:00 customer-local time, 365 days",
          ["contact_history.rpc_flag", "contact_history.contact_ts_utc", "contact_history.customer_time_zone"]),
        F("ptp_on_contact_90d", "Contacts coded promise-to-pay (corrected code: RPC-NP with a promise counts as PTP, PTP "
          "without one as RPC-NP), 90 days", ["contact_history.outcome_code", "contact_history.ptp_made_flag"], fill=0),
        F("refused_on_contact_365d", "Contacts coded refused-to-pay, 365 days", "contact_history.outcome_code", fill=0),
        F("rpc_count_365d", "Right-party contacts (any channel), 365 days", "contact_history.rpc_flag", fill=0),
        F("days_since_rpc", "Days since the last right-party contact (within 365 days)", "contact_history.rpc_flag"),
        F("sms_reply_rate_365d", "Replies / delivered SMS (contacts >= 7 days before as_of)",
          ["contact_history.sms_reply_flag", "contact_history.sms_delivered_flag"]),
        F("payment_links_sent_365d", "Payment links sent (>= 7 days before as_of)", "contact_history.payment_link_id",
          fill=0),
        F("link_click_rate_365d", "Payment-link click rate", "contact_history.link_clicked_flag"),
        F("link_payment_rate_365d", "Payment-link click -> payment rate (the honest digital signal; opens are "
          "inflated by Apple MPP)", "contact_history.link_payment_flag"),
        F("email_click_rate_365d", "Email click rate among delivered emails (clicks, not opens)",
          ["contact_history.email_clicked_flag", "contact_history.email_delivered_flag"]),
        F("payments_on_contact_90d", "Contacts where a payment was taken, 90 days",
          "contact_history.payment_taken_flag", fill=0),
        F("payment_amount_on_contact_90d", "Amount paid on contacts (CAD), 90 days", "contact_history.payment_amount",
          fill=0),
        F("disputes_raised_365d", "Contacts where a dispute was raised, 365 days",
          "contact_history.dispute_raised_flag", fill=0),
        F("complaints_raised_365d", "Contacts where a complaint was raised, 365 days",
          "contact_history.complaint_raised_flag", fill=0),
        F("cease_requested_365d", "1 if the customer asked to stop contact in the 365 days before as_of",
          "contact_history.cease_request_flag", fill=0),
        F("callbacks_requested_30d", "Callbacks requested by the customer, 30 days",
          "contact_history.callback_requested_flag", fill=0),
        F("hardship_mentioned_contacts_90d", "Contacts where the agent coded a hardship mention, 90 days "
          "(safeguard only: may lower pressure, never raise it)", "contact_history.hardship_mentioned_flag",
          decision_allowed="safeguard_only", fill=0),
    ),
)

_TEXT_SRC = ("agent_notes.note_text", "call_transcripts.turn.text")

TEXT = FeatureView(
    name="text",
    family="text",
    lookback_days=365,
    description="Aggregates of data/features/text_insights.parquet (deterministic rule extraction over agent notes "
                "and call transcripts, features/text.py). A note / call counts only if its timestamp is before "
                "as_of. Hardship-derived features are safeguard_only.",
    tables=("agent_notes", "call_transcripts"),
    sql="""
WITH j AS (
    SELECT s.case_id, s.as_of_date, t.*
    FROM {spine} s
    JOIN src_text t ON t.golden_customer_id = s.golden_customer_id AND t.ts < s.as_of_date
          AND t.ts >= s.as_of_date - INTERVAL 365 DAY
)
SELECT case_id, as_of_date,
       count(*) FILTER (WHERE ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS text_docs_90d,
       coalesce(max(hardship_flag::INT) FILTER (WHERE ts >= as_of_date - INTERVAL 90 DAY), 0)::DOUBLE
           AS hardship_text_flag_90d,
       count(*) FILTER (WHERE hardship_level = 'possible' AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS hardship_text_possible_90d,
       coalesce(max(hardship_flag::INT), 0)::DOUBLE AS hardship_text_flag_365d,
       arg_max(hardship_reason, ts) FILTER (WHERE hardship_flag) AS hardship_text_reason_last,
       count(*) FILTER (WHERE sentiment = 'distressed' AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS distress_text_90d,
       count(*) FILTER (WHERE dispute_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS dispute_text_90d,
       count(*) FILTER (WHERE complaint_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS complaint_text_90d,
       coalesce(max(cease_request_flag::INT), 0)::DOUBLE AS cease_request_text,
       coalesce(max(insolvency_flag::INT), 0)::DOUBLE AS insolvency_text_365d,
       count(*) FILTER (WHERE weak_promise_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS broken_promise_language,
       count(*) FILTER (WHERE refusal_flag AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE AS refusal_text_90d,
       count(*) FILTER (WHERE ptp_amount IS NOT NULL AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS ptp_text_90d,
       count(*) FILTER (WHERE sentiment IN ('hostile', 'frustrated') AND ts >= as_of_date - INTERVAL 90 DAY)::DOUBLE
           AS negative_sentiment_text_90d,
       arg_max(stated_reason, ts) FILTER (WHERE stated_reason IS NOT NULL AND hardship_level = 'none')
           AS stated_reason_text_last
FROM j GROUP BY case_id, as_of_date
""",
    features=(
        F("text_docs_90d", "Agent notes + call transcripts in the 90 days before as_of", _TEXT_SRC, fill=0),
        F("hardship_text_flag_90d", "1 if a note/call in 90 days states a concrete hardship cause (job loss, "
          "reduced hours, illness, separation, rate reset, disaster...)", _TEXT_SRC, "safeguard_only", fill=0),
        F("hardship_text_possible_90d", "Notes/calls with possible hardship language ('money is tight'), 90 days",
          _TEXT_SRC, "safeguard_only", fill=0),
        F("hardship_text_flag_365d", "1 if a concrete hardship cause was stated in 365 days", _TEXT_SRC,
          "safeguard_only", fill=0),
        F("hardship_text_reason_last", "Latest stated hardship reason (categorical)", _TEXT_SRC, "safeguard_only",
          dtype="VARCHAR"),
        F("distress_text_90d", "Notes/calls where the customer was distressed (crying, anxious), 90 days",
          _TEXT_SRC, "safeguard_only", fill=0),
        F("dispute_text_90d", "Notes/calls raising a dispute (charge, late fee, payment not applied, fraud), 90 days",
          _TEXT_SRC, fill=0),
        F("complaint_text_90d", "Notes/calls where the customer wants to complain, 90 days", _TEXT_SRC, fill=0),
        F("cease_request_text", "1 if a note/call in 365 days records a request to stop contact", _TEXT_SRC, fill=0),
        F("insolvency_text_365d", "1 if bankruptcy / consumer proposal was mentioned in 365 days", _TEXT_SRC, fill=0),
        F("broken_promise_language", "Notes/calls with weak promise language ('maybe $X, not sure', 'will try to "
          "pay'), 90 days", _TEXT_SRC, fill=0),
        F("refusal_text_90d", "Notes/calls where the customer refuses to pay, 90 days", _TEXT_SRC, fill=0),
        F("ptp_text_90d", "Notes/calls with a promise amount, 90 days", _TEXT_SRC, fill=0),
        F("negative_sentiment_text_90d", "Notes/calls with hostile or frustrated sentiment, 90 days", _TEXT_SRC,
          fill=0),
        F("stated_reason_text_last", "Latest non-hardship stated delay reason: forgot / payroll_timing / travel / "
          "bank_error / dispute / refuses / other (categorical)", _TEXT_SRC, dtype="VARCHAR"),
    ),
)

REGISTRY: tuple[FeatureView, ...] = (CASE_CONTEXT, CASE_HISTORY, DELINQUENCY, LOAN_PAYMENTS, CARD_PAYMENTS,
                                     CASHFLOW_TXN, CASHFLOW_SALARY, PAYROLL_MATCH, BUREAU, PROMISES, CONTACTABILITY,
                                     TEXT)


def all_features(views: tuple[FeatureView, ...] = REGISTRY) -> list[tuple[FeatureView, Feature]]:
    return [(v, f) for v in views for f in v.features]


def feature_names(views: tuple[FeatureView, ...] = REGISTRY) -> list[str]:
    return [f.name for _, f in all_features(views)]


def categorical_features() -> list[str]:
    return [f.name for _, f in all_features() if f.dtype == "VARCHAR"]


def decision_features(include_safeguard: bool = False) -> list[str]:
    """Features a model may use to rank actions (`yes`). Safeguard-only ones may only lower pressure (Layer 4)."""
    ok = {"yes", "safeguard_only"} if include_safeguard else {"yes"}
    return [f.name for _, f in all_features() if f.decision_allowed in ok]


# ============================================================================================ compute
def compute_features(con: duckdb.DuckDBPyConnection, spine: str = "spine", out: str = "features",
                     views: tuple[FeatureView, ...] = REGISTRY, verbose: bool = False) -> dict[str, float]:
    """Run every feature view over `spine` and assemble one row per (case_id, as_of_date) into table `out`.

    This is the ONLY code path that computes feature values: the offline training set, the online store and the
    parity test all call it. Returns per-view timings (seconds)."""
    timings: dict[str, float] = {}
    have = {r[0] for r in con.execute("SELECT view_name FROM duckdb_views()").fetchall()}
    used = []
    for v in views:
        if v is TEXT and "src_text" not in have:
            if verbose:
                print("  [text] text_insights.parquet missing -> text features left NULL / filled")
            continue
        t0 = time.time()
        con.execute(f"CREATE OR REPLACE TEMP TABLE fv_{v.name} AS {v.render(spine)}")
        timings[v.name] = round(time.time() - t0, 2)
        used.append(v)
        if verbose:
            print(f"  [{v.name}] {timings[v.name]}s")
    cols, joins = [], []
    for v in views:
        for f in v.features:
            if v in used:
                expr = f"fv_{v.name}.{f.name}"
                if f.fill is not None:
                    expr = f"coalesce({expr}, {f.fill})"
            else:
                expr = "NULL" if f.fill is None else str(f.fill)
            cols.append(f"CAST({expr} AS {f.dtype}) AS {f.name}")
    for v in used:
        joins.append(f"LEFT JOIN fv_{v.name} ON fv_{v.name}.case_id = s.case_id "
                     f"AND fv_{v.name}.as_of_date = s.as_of_date")
    con.execute(f"CREATE OR REPLACE TABLE {out} AS SELECT s.case_id, s.as_of_date, s.golden_customer_id, "
                + ", ".join(cols) + f" FROM {spine} s " + " ".join(joins))
    for v in used:
        con.execute(f"DROP TABLE IF EXISTS fv_{v.name}")
    return timings


# ============================================================================================ governance export
def feature_list_doc() -> dict:
    feats = []
    for v, f in all_features():
        feats.append({
            "feature_name": f.name,
            "entity": v.entity,
            "family": v.family,
            "feature_view": v.name,
            "source": list(f.source),
            "decision_allowed": f.decision_allowed,
            **({"comparison_only": list(f.comparison_only)} if f.comparison_only else {}),
            "owner": v.owner,
            "dtype": f.dtype,
            "description": f.description,
        })
    return {
        "meta": {
            "generated_by": "features/definitions.py (write_feature_list). Do not edit by hand; edit the registry.",
            "feature_set_version": config.FEATURE_SET_VERSION,
            "entity": "case_id at as_of_date (customer history joined through golden_customer_id)",
            "as_of_rule": "only rows with event time strictly before as_of_date; past outcomes only if known "
                          "before as_of_date",
            "count": len(feats),
        },
        "features": feats,
    }


def write_feature_list(path: Path = config.FEATURE_LIST_YAML) -> Path:
    path.write_text(yaml.safe_dump(feature_list_doc(), sort_keys=False, allow_unicode=True, width=120))
    return path
