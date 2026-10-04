-- gold.c360_customer: one row per golden_customer_id at as_of_date 2026-09-28.
-- Contract: contracts/c360_customer.yaml (DC-COLL-360). Column names/types follow the contract's schema section.
-- Survivorship:
--   * PII (name, DOB, phone, postal, address-level fields): the survivor CRM record = not soft-deleted, most
--     recently updated (last_profile_update_ts). Email: most recent *verified* email across the CRM records.
--     Golden ids without a CRM record fall back to the identity anchor record (standardised party record).
--   * Phone: while min_match_confidence < auto-link threshold, the open case's delinquent account's own system wins.
--   * Consents / protections: MOST RESTRICTIVE across all linked CRM records (AND of consents, null = false);
--     contact_restrictions = union of every restriction flag on any linked record; any cease / deceased forces
--     every contact consent to false.
--   * Money / DPD: accounts present at the snapshot (snapshot_date = as_of_date), summed / maxed per person.
-- DQ repairs (register: dq/extended_checks.py; macros: dbt/macros/dq_repairs.sql): legacy province codes -> ISO,
-- email lower-cased and an invalid email nulled (email_invalid_flag; the guardrail's has_email is then false, so it
-- is never used for contact), city in its most frequent spelling, postal code O/0 swaps repaired.
-- Never carries protected attributes or proxies (age, gender, FSA, vulnerability, accessibility, ...): Q8.

{%- set proper_case_full_name -%}
{#- Display casing: every word that is entirely upper case (2+ letters; single-letter initials are left alone) is
    capitalised per hyphen part and apostrophe part (O'Brien, St-Laurent, D'Angelo); Mc + capital (McDonald); Mac +
    capital only when a consonant follows and 3+ letters after it (MacKenzie, MacDonald; not Mack, Macias, Machado).
    Words already in mixed case are never touched. -#}
array_to_string(list_transform(string_split(trim(full_name_raw), ' '), w ->
    case when w = upper(w) and regexp_matches(w, '[A-Z]{2}') then
        array_to_string(list_transform(string_split(lower(w), '-'), h ->
            array_to_string(list_transform(string_split(h, ''''), p ->
                case when regexp_matches(p, '^mc[a-z]{2,}$') then 'Mc' || upper(substr(p, 3, 1)) || substr(p, 4)
                     when regexp_matches(p, '^mac[bcdfgjklmnpqrstvwxz][a-z]{3,}$') then 'Mac' || upper(substr(p, 4, 1)) || substr(p, 5)
                     else upper(substr(p, 1, 1)) || substr(p, 2) end), '''')), '-')
    else w end), ' ')
{%- endset -%}

{{ config(location=gold_location('c360_customer'), pre_hook='SET threads=1',
          post_hook="SET threads={{ env_var('L1_DUCKDB_THREADS', '3') }}") }}  {# wide list/map rows: 1 thread stays under the memory cap #}

{%- set as_of = c360_snapshot_date() %}
{%- set thr = var('auto_link_threshold') %}

with gs as (
    select * from {{ source('identity', 'golden_summary') }}
),

pr as (
    select record_id, source_tables, given_name, family_name, dob, phone_e164, phone_valid, email, postal_code
    from {{ source('identity', 'party_records') }}
),

act as (
    select * from {{ ref('int_c360_activity') }}
),

-- delinquent account's own system (used for the phone while the cluster confidence is below the auto-link threshold)
delinquent_contact as (
    select act.golden_customer_id, ax.system, ax.source_key, p.phone_e164
    from act
    join gs on gs.golden_customer_id = act.golden_customer_id and gs.min_match_confidence < {{ thr }}
    join {{ source('identity', 'account_crosswalk') }} ax on ax.account_id = act.open_case_primary_account_id
    join pr p on p.record_id = ax.system || ':' || ax.source_key
    where p.phone_e164 is not null and coalesce(p.phone_valid, true)
),

-- identity anchor record: PII fallback for golden ids with no CRM record
anchor as (
    select gs.golden_customer_id, p.*
    from gs join pr p on p.record_id = gs.anchor_record_id
    where coalesce(gs.n_crm, 0) = 0
),

assembled as (
    select
        b.golden_customer_id,
        {{ as_of }} as as_of_date,
        b.source_keys,
        coalesce(b.crm_customer_ids, []::varchar[]) as crm_customer_ids,
        b.survivor_crm_customer_id,
        b.source_system_count::integer as source_system_count,
        round(b.min_match_confidence, 3)::decimal(4, 3) as min_match_confidence,
        case
            when b.n_records = 1 then 'singleton'
            when coalesce(b.n_open_steward_items, 0) > 0 then 'pending_review'
            when b.any_splink then 'auto_linked'
            else 'exact_linked'
        end as match_status,

        -- PII: survivor CRM record, else the identity anchor record
        coalesce(
            nullif(trim(concat_ws(' ', trim(b.first_name), trim(b.middle_name), trim(b.last_name))), ''),
            nullif(trim(concat_ws(' ', an.given_name, an.family_name)), '')
        ) as full_name_raw,
        coalesce(b.date_of_birth, an.dob) as dob_raw,
        case
            when b.min_match_confidence < {{ thr }} and dc.phone_e164 is not null then dc.phone_e164
            else coalesce(b.primary_phone_e164, an.phone_e164)
        end as phone_raw,
        coalesce(b.min_match_confidence < {{ thr }} and dc.phone_e164 is not null, false) as phone_from_delinquent_system,
        b.primary_phone_type,
        coalesce(b.email, an.email) as email_src,
        b.email_bounce_flag,
        coalesce(b.postal_code, an.postal_code) as postal_raw,
        coalesce(b.province_code, {{ province_iso('act.case_province_code') }}) as province_code,
        b.province_code_src,
        b.city,
        b.city_src,
        coalesce(b.postal_from_repaired_raw, false) as postal_from_repaired_raw,
        b.time_zone,
        b.permitted_call_start_local,
        b.permitted_call_end_local,
        b.sunday_contact_permitted,
        coalesce(b.preferred_language, act.language_of_service) as preferred_language,
        b.preferred_channel,
        b.preferred_contact_window_start,
        b.preferred_contact_window_end,

        -- restrictions: union of every flag on any linked record
        coalesce(b.r_cease, false) or coalesce(act.case_r_cease, false) as r_cease,
        coalesce(b.r_dnc, false) as r_dnc,
        coalesce(b.r_insolvency, false) or coalesce(act.case_r_insolvency, false) or coalesce(bu.r_insolvency, false) as r_insolvency,
        coalesce(b.r_deceased, false) or coalesce(act.case_r_deceased, false) or coalesce(bu.r_deceased, false) as r_deceased,
        coalesce(b.r_rep, false) or coalesce(act.case_r_rep, false) as r_rep,
        coalesce(act.case_r_dispute, false) as r_dispute,
        coalesce(b.r_fraud, false) as r_fraud,

        -- consents: most restrictive across linked CRM records (no CRM record -> false)
        coalesce(b.consent_call, false) as consent_call_src,
        coalesce(b.consent_call_mobile, false) as consent_call_mobile_src,
        coalesce(b.consent_autodialer, false) as consent_autodialer_src,
        coalesce(b.consent_sms, false) as consent_sms_src,
        coalesce(b.consent_email, false) as consent_email_src,
        coalesce(b.consent_push, false) as consent_push_src,
        coalesce(b.consent_letter, false) as consent_letter_src,
        coalesce(b.voicemail_permitted, false) as voicemail_permitted_src,
        coalesce(b.contact_at_work_permitted, false) as contact_at_work_permitted_src,
        coalesce(b.third_party_authorised_flag, false) as third_party_authorised_flag,

        act.contact_cap_7d,
        coalesce(act.contacts_last_7d, 0)::integer as contacts_last_7d,
        coalesce(aa.products_held, []::varchar[]) as products_held,
        coalesce(aa.account_count, 0)::integer as account_count,
        coalesce(aa.total_exposure_cad, 0)::decimal(14, 2) as total_exposure_cad,
        coalesce(aa.total_overdue_cad, 0)::decimal(14, 2) as total_overdue_cad,
        case when aa.worst_dpd is null then null else greatest(aa.worst_dpd, 0) end::integer as worst_dpd,
        aa.any_bucket_mismatch,
        act.open_case_id,
        coalesce(act.open_case_count, 0)::integer as open_case_count,
        act.current_ptp_amount::decimal(10, 2) as open_ptp_amount,
        act.current_ptp_due_date as open_ptp_due_date,
        coalesce(act.broken_ptp_90d, 0)::integer as broken_ptp_90d,
        greatest(act.last_rpc_ts, act.case_last_rpc_ts) as last_rpc_ts,
        coalesce(act.last_contact_channel, act.case_last_contact_channel) as last_contact_channel,
        aa.payroll_delay_days::integer as payroll_delay_days,
        aa.nsf_count_mtd::integer as nsf_count_mtd,
        bu.risk_score as bureau_risk_score_raw,
        bu.risk_score_model as bureau_risk_score_model,
        bu.pull_date as bureau_pull_date,
        bu.bureau_score_delta_6m,

        -- hardship (most protective: any source, including Layer 3 text in the last 90 days)
        coalesce(act.hardship_open_case, false) or coalesce(aa.hardship_program, false)
            or coalesce(act.hardship_mentioned_90d, false) or coalesce(act.text_hardship_90d, false) as hardship_flag,
        -- precedence: open case > programme / agent-coded contact > text (lowest; only when it is the sole source)
        case
            when coalesce(act.hardship_open_case, false) then coalesce(act.case_hardship_source, 'agent_coded')
            when coalesce(aa.hardship_program, false) or coalesce(act.hardship_mentioned_90d, false) then 'agent_coded'
            when coalesce(act.text_hardship_90d, false) then act.text_hardship_source
        end as hardship_source,
        -- evidence: the latest flagged note / transcript (it carries the quote); else the latest agent-coded contact note
        coalesce(act.text_hardship_ref,
                 case when coalesce(act.hardship_mentioned_90d, false) then act.hardship_note_id end) as hardship_evidence_ref,
        act.text_hardship_quote as hardship_evidence_quote,
        coalesce(aa.hardship_program, false) or coalesce(act.hardship_plan_active, false) as hardship_program_active,
        -- review date: plan end, else (text-only flags) the evidence date + 90 days
        coalesce(least(act.hardship_plan_end, aa.hardship_end_date), (act.text_hardship_ts::date + interval 90 day)::date)
            as hardship_review_date,
        -- text cease request: a REVIEW flag only (never forces no_contact / consents; a human confirms it)
        coalesce(act.text_cease_90d, false) as text_cease_90d,

        -- lineage inputs
        b.crm_extract_ts,
        an.record_id as anchor_record_id,
        an.source_tables as anchor_tables,
        b.email_crm_customer_id,
        b.email_extract_ts,
        dc.system as dc_system,
        dc.source_key as dc_source_key,
        aa.worst_dpd_table,
        aa.worst_dpd_account_id,
        aa.worst_dpd_extract_ts,
        act.case_extract_ts,
        bu.bank_subject_ref,
        bu.file_received_ts,
        act.contact_extract_ts,
        b.national_id_conflict,
        b.n_records
    from {{ ref('int_c360_base') }} b
    left join anchor an on an.golden_customer_id = b.golden_customer_id
    left join act on act.golden_customer_id = b.golden_customer_id
    left join {{ ref('int_c360_accounts') }} aa on aa.golden_customer_id = b.golden_customer_id
    left join {{ ref('int_c360_bureau') }} bu on bu.golden_customer_id = b.golden_customer_id
    left join delinquent_contact dc on dc.golden_customer_id = b.golden_customer_id
),

validated as (
    select
        *,
        -- Q6 validity: invalid values are nulled and logged in dq_issues
        phone_raw is not null and not regexp_full_match(phone_raw, '\+1[0-9]{10}') as q6_phone,
        postal_raw is not null and not regexp_full_match(postal_raw, '[A-Z][0-9][A-Z] [0-9][A-Z][0-9]') as q6_postal,
        dob_raw is not null and date_diff('year', dob_raw, {{ as_of }}) not between 18 and 110 as q6_dob,
        email_src is not null and not {{ email_valid('email_src') }} as email_invalid,
        -- Q7 bureau range
        bureau_risk_score_raw is not null and bureau_risk_score_raw not between 300 and 900 as q7_bureau,
        r_cease or r_deceased as no_contact
    from assembled
)

select
    golden_customer_id,
    as_of_date,
    source_keys,
    crm_customer_ids,
    survivor_crm_customer_id,
    source_system_count,
    min_match_confidence,
    match_status,
    -- Display casing: all-upper-case words in the name (first names keyed in caps, identity fallback records with no CRM
    -- record) are proper-cased. The raw value stays in the source named by field_lineage.
    {{ proper_case_full_name }} as full_name,
    case when q6_dob then null else dob_raw end as date_of_birth,
    case when q6_phone then null else phone_raw end as primary_phone_e164,
    primary_phone_type,
    {{ email_clean('email_src') }} as email,
    email_invalid as email_invalid_flag,
    email_bounce_flag,
    case when q6_postal then null else postal_raw end as postal_code,
    province_code,
    city,
    time_zone,
    permitted_call_start_local,
    permitted_call_end_local,
    sunday_contact_permitted,
    preferred_language,
    preferred_channel,
    preferred_contact_window_start,
    preferred_contact_window_end,
    consent_call_src and not no_contact as consent_call,
    consent_call_mobile_src and not no_contact as consent_call_mobile,
    consent_autodialer_src and not no_contact as consent_autodialer,
    consent_sms_src and not no_contact as consent_sms,
    consent_email_src and not no_contact as consent_email,
    consent_push_src and not no_contact as consent_push,
    consent_letter_src and not no_contact as consent_letter,
    voicemail_permitted_src and not no_contact as voicemail_permitted,
    contact_at_work_permitted_src and not no_contact as contact_at_work_permitted,
    third_party_authorised_flag,
    list_filter([
        case when r_cease then 'cease' end,
        case when r_dnc then 'internal_do_not_call' end,
        case when r_insolvency then 'insolvency_stay' end,
        case when r_deceased then 'deceased' end,
        case when r_rep then 'representative_only' end,
        case when r_dispute then 'dispute_hold' end,
        case when r_fraud then 'fraud_review' end,
        -- review flag only: a note / call mentions a cease request that is not recorded as a cease. Not blocking.
        case when text_cease_90d and not r_cease then 'cease_requested_text' end
    ], x -> x is not null) as contact_restrictions,
    contact_cap_7d,
    contacts_last_7d,
    products_held,
    account_count,
    total_exposure_cad,
    total_overdue_cad,
    worst_dpd,
    {{ c360_dpd_bucket('worst_dpd') }} as worst_dpd_bucket,
    open_case_id,
    open_case_count,
    open_ptp_amount,
    open_ptp_due_date,
    broken_ptp_90d,
    last_rpc_ts,
    last_contact_channel,
    payroll_delay_days,
    nsf_count_mtd,
    case when q7_bureau then null else bureau_risk_score_raw end::integer as bureau_risk_score,
    bureau_risk_score_model,
    bureau_pull_date,
    bureau_score_delta_6m,
    hardship_flag,
    hardship_source,
    hardship_evidence_ref,
    hardship_evidence_quote,
    hardship_program_active,
    hardship_review_date,
    map_from_entries(list_filter([
        struct_pack(k := 'full_name', v := struct_pack(
            source_table := case when survivor_crm_customer_id is not null then 'customers' else anchor_tables end,
            source_column := case when survivor_crm_customer_id is not null then 'first_name|middle_name|last_name' else 'name_raw' end,
            source_key := coalesce(survivor_crm_customer_id, anchor_record_id),
            source_extract_ts := crm_extract_ts)),
        struct_pack(k := 'date_of_birth', v := struct_pack(
            source_table := case when survivor_crm_customer_id is not null then 'customers' else anchor_tables end,
            source_column := case when survivor_crm_customer_id is not null then 'date_of_birth' else 'dob_raw' end,
            source_key := coalesce(survivor_crm_customer_id, anchor_record_id),
            source_extract_ts := crm_extract_ts)),
        struct_pack(k := 'primary_phone_e164', v := struct_pack(
            source_table := case when phone_from_delinquent_system then dc_system || ' (delinquent account system)'
                                 when survivor_crm_customer_id is not null then 'customers' else anchor_tables end,
            source_column := case when phone_from_delinquent_system then 'phone_raw' else 'primary_phone_e164' end,
            source_key := case when phone_from_delinquent_system then dc_source_key
                               else coalesce(survivor_crm_customer_id, anchor_record_id) end,
            source_extract_ts := crm_extract_ts)),
        struct_pack(k := 'email', v := struct_pack(
            source_table := 'customers', source_column := 'email', source_key := email_crm_customer_id,
            source_extract_ts := email_extract_ts)),
        struct_pack(k := 'city', v := struct_pack(
            source_table := 'customers', source_column := 'city (most frequent spelling of the same name)',
            source_key := case when city is not null then survivor_crm_customer_id end, source_extract_ts := crm_extract_ts)),
        struct_pack(k := 'consents', v := struct_pack(
            source_table := 'customers', source_column := 'consent_* (most restrictive across linked CRM records)',
            source_key := array_to_string(crm_customer_ids, ','), source_extract_ts := crm_extract_ts)),
        struct_pack(k := 'worst_dpd', v := struct_pack(
            source_table := worst_dpd_table, source_column := 'dpd', source_key := worst_dpd_account_id,
            source_extract_ts := worst_dpd_extract_ts)),
        struct_pack(k := 'open_case_id', v := struct_pack(
            source_table := 'collections_cases', source_column := 'case_id', source_key := open_case_id,
            source_extract_ts := case_extract_ts)),
        struct_pack(k := 'last_rpc_ts', v := struct_pack(
            source_table := 'contact_history', source_column := 'contact_ts_local (rpc_flag)', source_key := open_case_id,
            source_extract_ts := contact_extract_ts)),
        struct_pack(k := 'bureau_risk_score', v := struct_pack(
            source_table := 'external', source_column := 'risk_score', source_key := bank_subject_ref,
            source_extract_ts := file_received_ts))
    ], x -> x.v.source_key is not null)) as field_lineage,
    case
        when q6_phone or q6_postal or q6_dob or q7_bureau or email_invalid or match_status = 'pending_review'
             or coalesce(national_id_conflict, false) or coalesce(any_bucket_mismatch, false)
            then 'warn'
        else 'pass'
    end as dq_status,
    list_filter([
        case when coalesce(any_bucket_mismatch, false) then 'Q3_recomputed' end,
        case when q6_phone then 'Q6_phone' end,
        case when q6_postal then 'Q6_postal' end,
        case when q6_dob then 'Q6_dob' end,
        case when q7_bureau then 'Q7_bureau_range' end,
        case when email_invalid then 'email_invalid' end,
        case when province_code_src is not null and province_code_src <> province_code then 'province_legacy_code_mapped' end,
        case when postal_from_repaired_raw then 'postal_O0_repaired' end,
        case when city_src is not null and city_src <> city then 'city_spelling_canonicalised' end,
        case when match_status = 'pending_review' then 'identity_pending_review' end,
        case when coalesce(national_id_conflict, false) then 'identity_national_id_conflict' end,
        case when survivor_crm_customer_id is null then 'no_crm_record' end,
        case when phone_from_delinquent_system then 'phone_from_delinquent_system' end
    ], x -> x is not null) as dq_issues,
    current_timestamp::timestamp as built_ts
from validated
