-- One row per collections case with the customer's golden id and the key case state.
-- Customer link: case coll_customer_ref -> crosswalk (crm/collections); fallback: primary account -> account_crosswalk.
-- Charge-off date (register: dq/extended_checks.py): when chargeoff_flag is set but chargeoff_date is missing,
-- chargeoff_date_imputed = the first month-end at which account_monthly_snapshot marks the primary account
-- write_off_flag, only when an earlier non-written-off month-end exists (the transition is observed; every known
-- charge-off date falls in that window). Written off before the snapshot history starts -> left null.
-- Protected attributes / proxies of collections_cases (vulnerable_customer_flag, hardship_reason, escalation_reason) are excluded.
{{ config(location=gold_location('case_360')) }}

with cases as (
    select * from {{ ref('collections_cases') }}
),

km as (
    select * from {{ ref('int_crm_key_map') }}
),

acct as (
    select account_id, golden_customer_id from {{ source('identity', 'account_crosswalk') }}
),

-- write-off transition per account from the monthly snapshots (only accounts of charged-off cases with no date)
wo_first as (
    select s.account_id, min(s.month_end_date) as first_wo_month_end
    from {{ ref('account_monthly_snapshot') }} s
    join cases c on c.primary_account_id = s.account_id and c.chargeoff_flag and c.chargeoff_date is null
    where s.write_off_flag
    group by 1
),

wo as (
    select w.account_id, w.first_wo_month_end, max(s.month_end_date) as last_pre_wo_month_end
    from wo_first w
    join {{ ref('account_monthly_snapshot') }} s
      on s.account_id = w.account_id and s.month_end_date < w.first_wo_month_end and not coalesce(s.write_off_flag, false)
    group by 1, 2
),

gs as (
    select golden_customer_id, min_match_confidence, n_open_steward_items
    from {{ source('identity', 'golden_summary') }}
)

select
    c.case_id,
    coalesce(km.golden_customer_id, a.golden_customer_id) as golden_customer_id,
    case
        when km.golden_customer_id is not null then 'coll_customer_ref'
        when a.golden_customer_id is not null then 'primary_account'
    end as golden_link_method,
    round(gs.min_match_confidence, 3)::decimal(4, 3) as min_match_confidence,
    coalesce(gs.n_open_steward_items, 0) > 0 as identity_pending_review,
    {{ c360_snapshot_date() }} as as_of_date,
    c.coll_customer_ref,
    c.case_open_date,
    c.case_open_reason,
    c.case_status,
    c.case_status_date,
    c.is_open,
    c.primary_account_id,
    c.primary_product,
    c.account_ids,
    c.accounts_in_case_count,
    c.entry_dpd,
    c.current_dpd,
    c.max_dpd_episode,
    c.current_bucket,
    c.current_bucket_recomputed,
    c.bucket_mismatch_flag,
    c.prior_bucket,
    c.total_overdue,
    c.total_exposure,
    c.queue,
    c.assigned_team,
    c.assigned_agent_id,
    c.assignment_date,
    c.language_of_service,
    c.strategy_code,
    c.test_cell,
    c.assignment_method,
    c.current_treatment,
    c.next_scheduled_action,
    c.next_action_ts,
    c.contact_attempts_total,
    c.rpc_count,
    c.last_contact_ts,
    c.last_rpc_ts,
    c.last_contact_channel,
    c.promises_total,
    c.promises_kept,
    c.promises_broken,
    c.promises_open,
    c.current_ptp_id,
    c.current_ptp_amount,
    c.current_ptp_due_date,
    c.payments_since_open_amount,
    c.hardship_flag,
    c.hardship_source,
    c.hardship_program_offered,
    c.hardship_program_accepted,
    c.hardship_plan_type,
    c.hardship_plan_start,
    c.hardship_plan_end,
    c.payment_plan_flag,
    c.settlement_offered_flag,
    c.dispute_flag,
    c.dispute_status,
    c.complaint_flag,
    c.cease_contact_flag,
    c.third_party_rep_flag,
    c.insolvency_hold_flag,
    c.deceased_hold_flag,
    c.legal_referral_flag,
    c.chargeoff_flag,
    c.chargeoff_date,
    coalesce(c.chargeoff_flag, false) and c.chargeoff_date is null as chargeoff_date_missing_flag,
    case when c.chargeoff_flag and c.chargeoff_date is null then wo.first_wo_month_end end as chargeoff_date_imputed,
    case when c.chargeoff_flag and c.chargeoff_date is null and wo.first_wo_month_end is not null
         then 'account_monthly_snapshot: first month_end_date with write_off_flag for primary_account_id ' ||
              c.primary_account_id || ' (charge-off between ' || wo.last_pre_wo_month_end::varchar || ' and ' ||
              wo.first_wo_month_end::varchar || ')'
    end as chargeoff_date_imputed_lineage,
    c.province_code,
    c.contact_rule_set,
    c.contact_cap_7d,
    c.contacts_last_7d,
    c.days_in_collections,
    c.human_override_flag,
    c.nba_recommendation_last,
    c.outcome,
    c.outcome_date,
    c.cure_flag,
    c.days_to_cure,
    c.dq_flags,
    c.extract_ts as source_extract_ts,
    c._record_hash
from cases c
left join km on km.crm_customer_id = c.coll_customer_ref
left join acct a on a.account_id = c.primary_account_id
left join wo on wo.account_id = c.primary_account_id
left join gs on gs.golden_customer_id = coalesce(km.golden_customer_id, a.golden_customer_id)
