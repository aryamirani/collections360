-- identity part of c360_customer (split out to keep memory under the 2.5 GB cap).
-- List aggregation over ~1M groups runs single-threaded (it hits the memory cap with 3 threads). No ORDER BY
-- inside list(); the list is sorted afterwards (struct sort =
-- system, then source_table, then source_key).
{{ config(materialized='table', pre_hook='SET threads=1', post_hook="SET threads={{ env_var('L1_DUCKDB_THREADS', '3') }}") }}

with xw as (
    select
        golden_customer_id,
        system,
        source_key,
        round(match_prob, 3)::decimal(4, 3) as match_confidence,
        rule,
        linked_at::timestamp as linked_ts
    from {{ source('identity', 'identity_crosswalk') }}
),

agg as (
    select
        golden_customer_id,
        list(struct_pack(
            system := system,
            source_table := case system
                when 'crm' then 'customers' when 'cards' then 'card_accounts' when 'lending' then 'loan_accounts'
                when 'core' then 'deposit_accounts|external|bureau_history' when 'collections' then 'collections_cases' end,
            source_key := source_key,
            match_confidence := match_confidence,
            match_rule := rule,
            linked_ts := linked_ts
        )) as source_keys,
        list(distinct system) as systems,
        bool_or(rule = 'splink') as any_splink
    from xw
    group by 1
)

select
    golden_customer_id,
    list_sort(source_keys) as source_keys,
    len(systems) as source_system_count,
    any_splink
from agg
