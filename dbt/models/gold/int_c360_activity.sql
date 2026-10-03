-- collections activity part of c360_customer: open case, restrictions from cases, promises, contacts
{{ config(materialized='table') }}
{%- set as_of = c360_snapshot_date() %}
with km as (
    select * from {{ ref('int_crm_key_map') }}
),
cases as (
    select * from {{ ref('case_360') }} where golden_customer_id is not null
),
case_agg as (
    select
        golden_customer_id,
        count(*) filter (where is_open) as open_case_count,
        bool_or(coalesce(cease_contact_flag, false)) as r_cease,
        bool_or(coalesce(insolvency_hold_flag, false)) filter (where is_open) as r_insolvency,
        bool_or(coalesce(deceased_hold_flag, false)) as r_deceased,
        bool_or(coalesce(third_party_rep_flag, false)) filter (where is_open) as r_rep,
        bool_or(coalesce(dispute_flag, false) and dispute_status = 'open') filter (where is_open) as r_dispute,
        bool_or(coalesce(hardship_flag, false)) filter (where is_open) as hardship_open_case,
        bool_or(hardship_plan_end >= {{ as_of }}) as hardship_plan_active,
        min(hardship_plan_end) filter (where hardship_plan_end >= {{ as_of }}) as hardship_plan_end
    from cases
    group by 1
),
open_case as (
    select * from cases
    where is_open
    qualify row_number() over (
        partition by golden_customer_id order by current_dpd desc nulls last, case_open_date desc, case_id
    ) = 1
),
ptp_agg as (
    select
        km.golden_customer_id,
        count(*) filter (where p.ptp_status = 'broken' and p.ptp_due_date > {{ as_of }} - interval 90 day
                         and p.ptp_due_date <= {{ as_of }}) as broken_ptp_90d
    from {{ ref('promises_to_pay') }} p
    join km on km.crm_customer_id = p.crm_customer_id
    group by 1
),
contact_agg as (
    select
        golden_customer_id,
        max(contact_ts_local) filter (where rpc_flag) as last_rpc_ts,
        max_by(channel, contact_ts_local) filter (where direction <> 'internal') as last_contact_channel,
        count(*) filter (where direction = 'outbound' and contact_ts_local >= {{ as_of }} - interval 6 day
                         and contact_ts_local < {{ as_of }} + interval 1 day) as contacts_last_7d,
        bool_or(coalesce(hardship_mentioned_flag, false))
            filter (where contact_ts_local >= {{ as_of }} - interval 90 day) as hardship_mentioned_90d,
        max_by(note_id, contact_ts_local) filter (where hardship_mentioned_flag and note_id is not null) as hardship_note_id,
        max(extract_ts) as contact_extract_ts
    from {{ ref('contact_events') }}
    where golden_customer_id is not null
    group by 1
),
ids as (
    select golden_customer_id from case_agg union select golden_customer_id from ptp_agg union select golden_customer_id from contact_agg
)
select ids.golden_customer_id,
    cs.open_case_count, cs.r_cease as case_r_cease, cs.r_insolvency as case_r_insolvency, cs.r_deceased as case_r_deceased,
    cs.r_rep as case_r_rep, cs.r_dispute as case_r_dispute, cs.hardship_open_case, cs.hardship_plan_active, cs.hardship_plan_end,
    oc.case_id as open_case_id, oc.primary_account_id as open_case_primary_account_id, oc.province_code as case_province_code,
    oc.language_of_service, oc.contact_cap_7d, oc.current_ptp_amount, oc.current_ptp_due_date, oc.last_rpc_ts as case_last_rpc_ts,
    oc.last_contact_channel as case_last_contact_channel, oc.hardship_source as case_hardship_source, oc.source_extract_ts as case_extract_ts,
    pa.broken_ptp_90d,
    co.last_rpc_ts, co.last_contact_channel, co.contacts_last_7d, co.hardship_mentioned_90d, co.hardship_note_id, co.contact_extract_ts
from ids
left join case_agg cs using (golden_customer_id)
left join open_case oc using (golden_customer_id)
left join ptp_agg pa using (golden_customer_id)
left join contact_agg co using (golden_customer_id)
