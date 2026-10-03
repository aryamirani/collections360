-- bureau part of c360_customer: latest pull (external) + 6-month score change (bureau_history)
{{ config(materialized='table') }}
{%- set as_of = c360_snapshot_date() %}
with xw as (
    select * from {{ source('identity', 'identity_crosswalk') }}
),
bureau as (
    select
        xw.golden_customer_id, e.bank_subject_ref, e.risk_score, e.risk_score_model, e.pull_date, e.file_received_ts,
        coalesce(e.bankruptcy_on_file_flag, false) or coalesce(e.consumer_proposal_on_file_flag, false) as r_insolvency,
        coalesce(e.deceased_indicator, false) as r_deceased
    from {{ ref('external') }} e
    join xw on xw.system = 'core' and xw.source_key = lpad(e.bank_subject_ref, 10, '0')
    qualify row_number() over (
        partition by xw.golden_customer_id order by e.pull_date desc, (e.risk_score is not null) desc, e.bank_subject_ref
    ) = 1
),
bureau_hist as (
    select
        xw.golden_customer_id,
        list(b.risk_score order by b.pull_date desc) as scores
    from {{ ref('bureau_history') }} b
    join xw on xw.system = 'core' and xw.source_key = lpad(b.bank_subject_ref, 10, '0')
    where b.risk_score is not null
    group by 1
)
select coalesce(b.golden_customer_id, h.golden_customer_id) as golden_customer_id, b.* exclude (golden_customer_id),
    case when len(h.scores) >= 2 then h.scores[1] - h.scores[2] end::integer as bureau_score_delta_6m
from bureau b full join bureau_hist h using (golden_customer_id)
