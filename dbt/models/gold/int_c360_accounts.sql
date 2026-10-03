-- account part of c360_customer: accounts present at the snapshot, summed / maxed per person
{{ config(materialized='table') }}
{%- set as_of = c360_snapshot_date() %}
with acct_x as (
    select account_id, system, source_key, golden_customer_id from {{ source('identity', 'account_crosswalk') }}
),
accts as (
    select a.golden_customer_id, 'card_accounts' as source_table, c.card_account_id as account_id, 'card' as family,
           greatest(coalesce(c.current_balance, 0), 0) as exposure, greatest(coalesce(c.past_due_amount, 0), 0) as overdue,
           c.dpd, c.bucket_mismatch_flag, coalesce(c.hardship_program_flag, false) as hardship_program,
           c.hardship_end_date, null::bigint as payroll_delay_days, null::bigint as nsf_count_mtd, c.extract_ts
    from {{ ref('card_accounts') }} c join acct_x a on a.account_id = c.card_account_id
    where c.snapshot_date = {{ as_of }}
    union all
    select a.golden_customer_id, 'loan_accounts', l.loan_id,
           case when l.product_type in ('unsecured_loc', 'student_loc') then 'loc' else l.product_type end,
           greatest(coalesce(l.total_outstanding, 0), 0), greatest(coalesce(l.past_due_amount, 0), 0),
           l.dpd, l.bucket_mismatch_flag, coalesce(l.hardship_program_flag, false),
           l.hardship_end_date, null, null, l.extract_ts
    from {{ ref('loan_accounts') }} l join acct_x a on a.account_id = l.loan_id
    where l.snapshot_date = {{ as_of }}
    union all
    select a.golden_customer_id, 'deposit_accounts', d.deposit_account_id,
           case when d.product_type = 'tfsa_savings' then 'savings' else d.product_type end,
           greatest(coalesce(d.overdraft_used, 0), 0), 0,
           d.overdraft_dpd, d.overdraft_bucket_mismatch_flag, false,
           null, d.payroll_delay_days, d.nsf_count_mtd, d.extract_ts
    from {{ ref('deposit_accounts') }} d join acct_x a on a.account_id = d.deposit_account_id
    where d.snapshot_date = {{ as_of }}
),
acct_agg as (
    select
        golden_customer_id,
        list(distinct family order by family) as products_held,
        count(*) as account_count,
        sum(exposure) as total_exposure_cad,
        sum(overdue) as total_overdue_cad,
        max(dpd) as worst_dpd,
        max_by(source_table, coalesce(dpd, -1)) as worst_dpd_table,
        max_by(account_id, coalesce(dpd, -1)) as worst_dpd_account_id,
        max_by(extract_ts, coalesce(dpd, -1)) as worst_dpd_extract_ts,
        bool_or(coalesce(bucket_mismatch_flag, false)) as any_bucket_mismatch,
        bool_or(hardship_program) as hardship_program,
        min(hardship_end_date) filter (where hardship_end_date >= {{ as_of }}) as hardship_end_date,
        max(payroll_delay_days) as payroll_delay_days,
        sum(nsf_count_mtd) as nsf_count_mtd
    from accts
    group by 1
)
select * from acct_agg
