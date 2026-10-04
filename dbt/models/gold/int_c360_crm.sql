-- CRM survivorship part of c360_customer: survivor record, verified email, most-restrictive consents.
-- DQ repairs (dbt/macros/dq_repairs.sql; register: dq/extended_checks.py): a valid email beats an invalid one,
-- the postal code falls back to the O/0-repaired raw value, and city takes the most frequent spelling per key.
{{ config(materialized='table') }}
{%- set as_of = c360_snapshot_date() %}
with xw as (
    select * from {{ source('identity', 'identity_crosswalk') }}
),
crm as (
    select
        xw.golden_customer_id,
        c.crm_customer_id, c.is_deleted, c.last_profile_update_ts, c.record_created_ts, c.extract_ts,
        c.first_name, c.middle_name, c.last_name, c.date_of_birth, c.primary_phone_e164, c.primary_phone_type,
        c.email, c.email_verified_flag, c.email_bounce_flag, c.postal_code, c.postal_code_raw, c.province_code, c.city,
        c.time_zone,
        c.permitted_call_start_local, c.permitted_call_end_local, c.sunday_contact_permitted, c.preferred_language,
        c.preferred_channel, c.preferred_contact_window_start, c.preferred_contact_window_end,
        c.consent_call, c.consent_call_mobile, c.consent_autodialer, c.consent_sms, c.consent_email, c.consent_push,
        c.app_push_enabled, c.consent_letter, c.voicemail_permitted, c.contact_at_work_permitted,
        c.third_party_authorised_flag, c.power_of_attorney_flag, c.cease_communication_flag,
        c.internal_do_not_call_flag, c.bankruptcy_flag, c.consumer_proposal_flag, c.deceased_flag,
        c.credit_counselling_agency_flag, c.legal_representative_flag, c.fraud_victim_flag
    from xw
    join {{ ref('customers') }} c on xw.system = 'crm' and c.crm_customer_id = xw.source_key
),
survivor as (
    select * from crm
    qualify row_number() over (
        partition by golden_customer_id
        order by coalesce(is_deleted, false), last_profile_update_ts desc nulls last, crm_customer_id
    ) = 1
),
email_pick as (
    select golden_customer_id, email, email_bounce_flag, crm_customer_id, extract_ts
    from crm
    where email is not null
    qualify row_number() over (
        partition by golden_customer_id
        order by {{ email_valid('email') }} desc, coalesce(email_verified_flag, false) desc, coalesce(is_deleted, false),
                 last_profile_update_ts desc nulls last, crm_customer_id
    ) = 1
),
-- city spelling variants (Montreal / Montréal, St Johns / St. John's): the most frequent spelling per key wins
city_canon as (
    select k, arg_max(city, n) as city
    from (select city, {{ city_key('city') }} as k, count(*) as n
          from {{ ref('customers') }} where city is not null group by all)
    group by k
),
crm_agg as (
    select
        golden_customer_id,
        bool_and(coalesce(consent_call, false)) as consent_call,
        bool_and(coalesce(consent_call_mobile, false)) as consent_call_mobile,
        bool_and(coalesce(consent_autodialer, false)) as consent_autodialer,
        bool_and(coalesce(consent_sms, false)) as consent_sms,
        bool_and(coalesce(consent_email, false)) as consent_email,
        bool_and(coalesce(consent_push, false) and coalesce(app_push_enabled, false)) as consent_push,
        bool_and(coalesce(consent_letter, false)) as consent_letter,
        bool_and(coalesce(voicemail_permitted, false)) as voicemail_permitted,
        bool_and(coalesce(contact_at_work_permitted, false)) as contact_at_work_permitted,
        bool_or(coalesce(third_party_authorised_flag, false) or coalesce(power_of_attorney_flag, false)) as third_party_authorised_flag,
        bool_or(coalesce(cease_communication_flag, false)) as r_cease,
        bool_or(coalesce(internal_do_not_call_flag, false)) as r_dnc,
        bool_or(coalesce(bankruptcy_flag, false) or coalesce(consumer_proposal_flag, false)) as r_insolvency,
        bool_or(coalesce(deceased_flag, false)) as r_deceased,
        bool_or(coalesce(credit_counselling_agency_flag, false) or coalesce(legal_representative_flag, false)) as r_rep,
        bool_or(coalesce(fraud_victim_flag, false)) as r_fraud,
        count(*) as n_crm_records
    from crm
    group by 1
)
select s.golden_customer_id, s.crm_customer_id as survivor_crm_customer_id, s.extract_ts as crm_extract_ts,
    s.first_name, s.middle_name, s.last_name, s.date_of_birth, s.primary_phone_e164, s.primary_phone_type,
    coalesce(s.postal_code, {{ postal_repair('s.postal_code_raw') }}) as postal_code,
    s.postal_code is null and {{ postal_repair('s.postal_code_raw') }} is not null as postal_from_repaired_raw,
    s.province_code as province_code_src, {{ province_iso('s.province_code') }} as province_code,
    cc.city, s.city as city_src, s.time_zone, s.permitted_call_start_local, s.permitted_call_end_local, s.sunday_contact_permitted,
    s.preferred_language, s.preferred_channel, s.preferred_contact_window_start, s.preferred_contact_window_end,
    ep.email, ep.email_bounce_flag, ep.crm_customer_id as email_crm_customer_id, ep.extract_ts as email_extract_ts,
    ca.* exclude (golden_customer_id)
from survivor s
left join email_pick ep using (golden_customer_id)
left join city_canon cc on cc.k = {{ city_key('s.city') }}
left join crm_agg ca using (golden_customer_id)
