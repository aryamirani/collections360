-- Unified contact history (silver: de-duplicated, channel = coalesce(channel_v2, channel)) with the golden id.
-- Link: crm_customer_id -> crosswalk; fallback: the contact's case -> case_360.golden_customer_id.
-- Protected attributes / proxies of contact_history are excluded.
{{ config(location=gold_location('contact_events')) }}

{%- set excluded = protected_columns().get('contact_history', []) %}

with h as (
    select * exclude ({{ excluded | join(', ') }}) from {{ ref('contact_history') }}
),

km as (
    select * from {{ ref('int_crm_key_map') }}
),

cs as (
    select case_id, golden_customer_id from {{ ref('case_360') }}
)

select
    coalesce(km.golden_customer_id, cs.golden_customer_id) as golden_customer_id,
    case
        when km.golden_customer_id is not null then 'crm_customer_id'
        when cs.golden_customer_id is not null then 'case'
    end as golden_link_method,
    h.*
from h
left join km on km.crm_customer_id = h.crm_customer_id
left join cs on cs.case_id = h.case_id
