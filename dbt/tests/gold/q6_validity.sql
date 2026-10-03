-- Q6: E.164 phone, A1A 1A1 postal code, age 18-110, confidence in [0,1], amounts >= 0 (contract SQL).
select golden_customer_id
from {{ ref('c360_customer') }}
where (primary_phone_e164 is not null and not regexp_full_match(primary_phone_e164, '\+1[0-9]{10}'))
   or (postal_code is not null and not regexp_full_match(postal_code, '[A-Z][0-9][A-Z] [0-9][A-Z][0-9]'))
   or (date_of_birth is not null and date_diff('year', date_of_birth, as_of_date) not between 18 and 110)
   or min_match_confidence not between 0 and 1
   or total_exposure_cad < 0
   or total_overdue_cad < 0
