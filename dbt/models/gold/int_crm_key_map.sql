-- CRM-keyed ids (customers.crm_customer_id, and the collections refs / crm_customer_id on contact_history,
-- promises_to_pay, agent_notes) -> golden_customer_id. Collections refs that are not CRM records (orphans)
-- are only in the 'collections' system of the crosswalk, so both systems are used; CRM wins on conflict.
{{ config(materialized='view') }}

select
    source_key as crm_customer_id,
    golden_customer_id,
    system as key_system
from {{ source('identity', 'identity_crosswalk') }}
where system in ('crm', 'collections')
qualify row_number() over (partition by source_key order by (system = 'crm') desc, golden_customer_id) = 1
