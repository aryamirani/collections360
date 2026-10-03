-- Q2: every active source key maps to exactly one golden_customer_id; fails if > 0.5% of keys map to 0 or > 1.
with sk as (
    select s.system, s.source_key, count(distinct golden_customer_id) as n
    from (select golden_customer_id, unnest(source_keys) as s from {{ ref('c360_customer') }})
    group by 1, 2
),
active_accounts as (
    select card_account_id as account_id from {{ ref('card_accounts') }} where snapshot_date = {{ c360_snapshot_date() }}
    union all select loan_id from {{ ref('loan_accounts') }} where snapshot_date = {{ c360_snapshot_date() }}
    union all select deposit_account_id from {{ ref('deposit_accounts') }} where snapshot_date = {{ c360_snapshot_date() }}
),
acct as (
    select count(*) as total, count(*) filter (where x.account_id is null) as unmapped
    from active_accounts a
    left join {{ source('identity', 'account_crosswalk') }} x using (account_id)
),
cases as (
    select count(*) as total, count(*) filter (where golden_customer_id is null) as unmapped from {{ ref('case_360') }}
),
tot as (
    select
        (select count(*) filter (where n > 1) from sk) + (select unmapped from acct) + (select unmapped from cases) as bad,
        (select count(*) from sk) + (select total from acct) + (select total from cases) as total
)
select bad, total, round(100.0 * (1 - bad / total), 4) as linkage_pct from tot where bad > 0.005 * total
