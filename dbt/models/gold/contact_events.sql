-- Unified contact history (silver: de-duplicated, channel = coalesce(channel_v2, channel)) with the golden id.
-- Link: crm_customer_id -> crosswalk; fallback: the contact's case -> case_360.golden_customer_id.
-- Protected attributes / proxies of contact_history are excluded.
-- DQ corrections (register: dq/extended_checks.py) are added as new columns; the source columns are kept unchanged:
--   * contact_ts_local_corrected / contact_hour_local_corrected: local time recomputed from contact_ts_utc in the
--     customer's own zone (customer_time_zone). tz_bug_flag = the source local time differs (it was computed in
--     America/Toronto, the bank's head-office zone).
--   * outcome_code_corrected: RPC-NP with a promise made (ptp_made_flag, ptp_id present) -> PTP; PTP with no promise
--     on an answered call -> RPC-NP. outcome_inconsistent_flag / outcome_inconsistency also flag, without changing
--     the code: LM (left message) on an answered call, and RTP where the linked note / transcript states a concrete
--     hardship (likely HARD).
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
),

-- Layer 3 text facts of the note / transcript attached to the contact (contact_history.note_id / transcript_id)
txt as (
    select source, source_id, bool_or(hardship_flag) as text_hardship
    from {{ source('features', 'text_insights') }}
    group by 1, 2
),

base as (
    select
        coalesce(km.golden_customer_id, cs.golden_customer_id) as golden_customer_id,
        case
            when km.golden_customer_id is not null then 'crm_customer_id'
            when cs.golden_customer_id is not null then 'case'
        end as golden_link_method,
        h.*,
        case when h.customer_time_zone is not null
             then (h.contact_ts_utc at time zone 'UTC' at time zone h.customer_time_zone)::timestamp
             else h.contact_ts_local end as contact_ts_local_corrected,
        coalesce(tn.text_hardship, false) or coalesce(tt.text_hardship, false) as linked_text_hardship
    from h
    left join km on km.crm_customer_id = h.crm_customer_id
    left join cs on cs.case_id = h.case_id
    left join txt tn on tn.source = 'agent_note' and tn.source_id = h.note_id
    left join txt tt on tt.source = 'call_transcript' and tt.source_id = h.transcript_id
)

select
    * exclude (linked_text_hardship),
    hour(contact_ts_local_corrected) as contact_hour_local_corrected,
    coalesce(contact_ts_local is distinct from contact_ts_local_corrected, false) as tz_bug_flag,
    case
        when outcome_code = 'RPC-NP' and ptp_made_flag then 'PTP'
        when outcome_code = 'PTP' and not coalesce(ptp_made_flag, false) and dial_result = 'answered' then 'RPC-NP'
        else outcome_code
    end as outcome_code_corrected,
    case
        when outcome_code = 'RPC-NP' and ptp_made_flag then 'rpc_np_with_promise'
        when outcome_code = 'PTP' and not coalesce(ptp_made_flag, false) and dial_result = 'answered' then 'ptp_without_promise'
        when outcome_code = 'LM' and dial_result = 'answered' then 'left_message_but_answered'
        when outcome_code = 'RTP' and linked_text_hardship then 'refused_but_text_states_hardship'
    end as outcome_inconsistency,
    outcome_inconsistency is not null as outcome_inconsistent_flag
from base
