-- Q5: as_of_date within 24 hours of the latest source extract_ts.
with ext as (
    select greatest(
        (select max(extract_ts) from {{ ref('customers') }}),
        (select max(extract_ts) from {{ ref('collections_cases') }}),
        (select max(extract_ts) from {{ ref('contact_history') }})
    ) as latest_extract_ts
)
select distinct c.as_of_date, ext.latest_extract_ts
from {{ ref('c360_customer') }} c, ext
where abs(date_diff('hour', c.as_of_date::timestamp, ext.latest_extract_ts)) > 24
