-- golden_summary + identity keys + CRM survivorship joined once and stored, so the final c360 join keeps
-- fewer hash tables in memory at the same time (8 GB machine, 2.5 GB DuckDB cap).
{{ config(materialized='table', pre_hook='SET threads=1', post_hook="SET threads={{ env_var('L1_DUCKDB_THREADS', '3') }}") }}

select
    gs.*,
    k.source_keys,
    k.source_system_count,
    k.any_splink,
    s.* exclude (golden_customer_id)
from {{ source('identity', 'golden_summary') }} gs
join {{ ref('int_c360_keys') }} k on k.golden_customer_id = gs.golden_customer_id
left join {{ ref('int_c360_crm') }} s on s.golden_customer_id = gs.golden_customer_id
