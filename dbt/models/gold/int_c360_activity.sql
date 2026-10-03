-- collections activity part of c360_customer: open case, restrictions from cases, promises, contacts, and the
-- Layer 3 text signals (data/features/text_insights.parquet: one row per agent note / call transcript, 90 days to as_of).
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
-- Layer 3 text signals: notes and transcripts in the 90 days to the end of as_of day, per golden customer.
-- Text is evidence for review and for the hardship safeguard (can only lower pressure); a text cease request is
-- a review flag, never an automatic cease (see c360_customer.sql).
text_win as (
    select * from {{ source('features', 'text_insights') }}
    where golden_customer_id is not null
      and ts >= {{ as_of }} - interval 90 day and ts < {{ as_of }} + interval 1 day
),
text_agg as (
    select
        golden_customer_id,
        count(*) filter (where source = 'agent_note' and hardship_flag) as text_hardship_notes_90d,
        count(*) filter (where source = 'call_transcript' and hardship_flag) as text_hardship_calls_90d,
        count(*) filter (where cease_request_flag) as text_cease_mentions_90d,
        max_by(source_id, ts) filter (where cease_request_flag) as text_cease_ref,
        count(*) filter (where dispute_flag) as text_dispute_mentions_90d
    from text_win
    group by 1
),
text_hardship as (  -- latest hardship evidence: rows that carry a quote win over those without, then the newest
    select golden_customer_id,
           source_id as text_hardship_ref,
           case source when 'call_transcript' then 'text_call' else 'text_note' end as text_hardship_source,
           hardship_evidence_quote as text_hardship_quote,
           ts as text_hardship_ts
    from text_win
    where hardship_flag
    qualify row_number() over (
        partition by golden_customer_id order by (hardship_evidence_quote is not null) desc, ts desc, source_id
    ) = 1
),
text_ptp as (  -- latest promise (amount and/or date) mentioned in a note or call
    select golden_customer_id,
           ptp_amount as text_ptp_amount,
           try_cast(ptp_date as date) as text_ptp_date,
           source_id as text_ptp_ref
    from text_win
    where ptp_amount is not null or ptp_date is not null
    qualify row_number() over (partition by golden_customer_id order by ts desc, source_id) = 1
),
ids as (
    select golden_customer_id from case_agg union select golden_customer_id from ptp_agg union select golden_customer_id from contact_agg
    union select golden_customer_id from text_agg
)
select ids.golden_customer_id,
    cs.open_case_count, cs.r_cease as case_r_cease, cs.r_insolvency as case_r_insolvency, cs.r_deceased as case_r_deceased,
    cs.r_rep as case_r_rep, cs.r_dispute as case_r_dispute, cs.hardship_open_case, cs.hardship_plan_active, cs.hardship_plan_end,
    oc.case_id as open_case_id, oc.primary_account_id as open_case_primary_account_id, oc.province_code as case_province_code,
    oc.language_of_service, oc.contact_cap_7d, oc.current_ptp_amount, oc.current_ptp_due_date, oc.last_rpc_ts as case_last_rpc_ts,
    oc.last_contact_channel as case_last_contact_channel, oc.hardship_source as case_hardship_source, oc.source_extract_ts as case_extract_ts,
    pa.broken_ptp_90d,
    co.last_rpc_ts, co.last_contact_channel, co.contacts_last_7d, co.hardship_mentioned_90d, co.hardship_note_id, co.contact_extract_ts,
    coalesce(ta.text_hardship_notes_90d, 0) as text_hardship_notes_90d,
    coalesce(ta.text_hardship_calls_90d, 0) as text_hardship_calls_90d,
    coalesce(ta.text_hardship_notes_90d, 0) + coalesce(ta.text_hardship_calls_90d, 0) > 0 as text_hardship_90d,
    th.text_hardship_ref, th.text_hardship_source, th.text_hardship_quote, th.text_hardship_ts,
    coalesce(ta.text_cease_mentions_90d, 0) as text_cease_mentions_90d,
    coalesce(ta.text_cease_mentions_90d, 0) > 0 as text_cease_90d,
    ta.text_cease_ref,
    coalesce(ta.text_dispute_mentions_90d, 0) as text_dispute_mentions_90d,
    tp.text_ptp_amount, tp.text_ptp_date, tp.text_ptp_ref
from ids
left join case_agg cs using (golden_customer_id)
left join open_case oc using (golden_customer_id)
left join ptp_agg pa using (golden_customer_id)
left join contact_agg co using (golden_customer_id)
left join text_agg ta using (golden_customer_id)
left join text_hardship th using (golden_customer_id)
left join text_ptp tp using (golden_customer_id)
