{{ config(severity='error') }}
-- Q4: (a) a cease restriction never coexists with a contact consent; (b) joining back to the sources, every
-- cease / deceased flag on any linked CRM record or case appears in contact_restrictions.
with c as (select * from {{ ref('c360_customer') }}),
xw as (select * from {{ source('identity', 'identity_crosswalk') }} where system = 'crm'),
src_flags as (
    select xw.golden_customer_id,
           bool_or(coalesce(cu.cease_communication_flag, false)) as cease,
           bool_or(coalesce(cu.deceased_flag, false)) as deceased
    from xw join {{ ref('customers') }} cu on cu.crm_customer_id = xw.source_key
    group by 1
),
case_flags as (
    select golden_customer_id, bool_or(coalesce(cease_contact_flag, false)) as cease
    from {{ ref('case_360') }} where golden_customer_id is not null group by 1
)
select c.golden_customer_id, 'consent_with_cease' as failure
from c
where list_contains(contact_restrictions, 'cease')
  and (consent_call or consent_sms or consent_email or consent_push or consent_letter or consent_autodialer or consent_call_mobile)
union all
select s.golden_customer_id, 'crm_flag_missing'
from src_flags s join c using (golden_customer_id)
where (s.cease and not list_contains(c.contact_restrictions, 'cease'))
   or (s.deceased and not list_contains(c.contact_restrictions, 'deceased'))
union all
select f.golden_customer_id, 'case_cease_missing'
from case_flags f join c using (golden_customer_id)
where f.cease and not list_contains(c.contact_restrictions, 'cease')
