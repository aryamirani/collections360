{# Type-casting helpers used by the generated staging models. Bronze CSV columns are all VARCHAR. #}

{% macro c360_int(col) -%}
try_cast({{ col }} AS BIGINT)
{%- endmacro %}

{% macro c360_dbl(col) -%}
try_cast({{ col }} AS DOUBLE)
{%- endmacro %}

{% macro c360_bool(col) -%}
CASE lower(trim(CAST({{ col }} AS VARCHAR)))
    WHEN 'true' THEN true WHEN 't' THEN true WHEN '1' THEN true WHEN 'y' THEN true WHEN 'yes' THEN true
    WHEN 'false' THEN false WHEN 'f' THEN false WHEN '0' THEN false WHEN 'n' THEN false WHEN 'no' THEN false
END
{%- endmacro %}

{# Dates: every format observed in the release. DD/MM is tried before MM/DD; values that only parse
   as MM/DD (day > 12) fall through to the US format. #}
{% macro c360_date(col) -%}
CAST(coalesce(
    try_strptime({{ col }}, '%Y-%m-%d'),
    try_strptime({{ col }}, '%d/%m/%Y'),
    try_strptime({{ col }}, '%m/%d/%Y'),
    try_strptime({{ col }}, '%Y%m%d'),
    try_strptime({{ col }}, '%Y/%m/%d'),
    try_strptime({{ col }}, '%b %d %Y'),
    try_strptime({{ col }}, '%Y-%m-%d %H:%M:%S')
) AS DATE)
{%- endmacro %}

{# Name of the format a date string was written in (for drift reporting). #}
{% macro c360_date_format(col) -%}
CASE
    WHEN {{ col }} IS NULL THEN NULL
    WHEN try_strptime({{ col }}, '%Y-%m-%d') IS NOT NULL THEN 'YYYY-MM-DD'
    WHEN try_strptime({{ col }}, '%d/%m/%Y') IS NOT NULL THEN 'DD/MM/YYYY'
    WHEN try_strptime({{ col }}, '%m/%d/%Y') IS NOT NULL THEN 'MM/DD/YYYY'
    WHEN try_strptime({{ col }}, '%Y%m%d') IS NOT NULL THEN 'YYYYMMDD'
    ELSE 'unparsed'
END
{%- endmacro %}

{% macro c360_ts(col) -%}
coalesce(
    try_strptime({{ col }}, '%Y-%m-%d %H:%M:%S'),
    try_strptime({{ col }}, '%Y-%m-%dT%H:%M:%S'),
    try_strptime({{ col }}, '%Y-%m-%d %H:%M'),
    try_strptime({{ col }}, '%Y-%m-%d')
)
{%- endmacro %}

{# Delinquency bucket from days past due. Write-off happens at 181 DPD, so 180+ means DPD >= 181. #}
{% macro c360_dpd_bucket(dpd) -%}
CASE
    WHEN {{ dpd }} IS NULL THEN NULL
    WHEN {{ dpd }} <= 0 THEN 'current'
    WHEN {{ dpd }} <= 30 THEN '1-30'
    WHEN {{ dpd }} <= 60 THEN '31-60'
    WHEN {{ dpd }} <= 90 THEN '61-90'
    WHEN {{ dpd }} <= 120 THEN '91-120'
    WHEN {{ dpd }} <= 150 THEN '121-150'
    WHEN {{ dpd }} <= 180 THEN '151-180'
    ELSE '180+'
END
{%- endmacro %}

{# JSON array text: bare values such as C-571580 are wrapped as ["C-571580"]. #}
{% macro c360_json_array(col) -%}
CASE
    WHEN {{ col }} IS NULL THEN NULL
    WHEN json_valid({{ col }}) AND left(trim({{ col }}), 1) = '[' THEN {{ col }}
    ELSE CAST(to_json(list_transform(string_split(replace(replace(replace({{ col }}, '[', ''), ']', ''), '"', ''), ','), x -> trim(x))) AS VARCHAR)
END
{%- endmacro %}

{% macro c360_snapshot_date() -%}
DATE '{{ var("snapshot_date") }}'
{%- endmacro %}
