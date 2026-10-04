{#- Gold-layer repairs for source data-quality issues (register entries: dq/extended_checks.py).
    Each macro is a pure expression; the raw value stays in silver. -#}

{#- Province / territory: legacy and spelled-out codes -> ISO 3166-2:CA. Unknown values pass through upper-cased,
    and the contract rule Q11 counts anything outside the ISO set. -#}
{% macro province_iso(col) -%}
{%- set k = "upper(regexp_replace(strip_accents(trim(" ~ col ~ ")), '[^A-Za-z]', '', 'g'))" -%}
case
    when {{ col }} is null then null
    when {{ k }} in ('ONT', 'ONTARIO') then 'ON'
    when {{ k }} in ('BC', 'BRITISHCOLUMBIA') then 'BC'
    when {{ k }} in ('ALTA', 'ALBERTA') then 'AB'
    when {{ k }} in ('QUEBEC', 'PQ', 'QUE') then 'QC'
    when {{ k }} in ('MAN', 'MANITOBA') then 'MB'
    when {{ k }} in ('SASK', 'SASKATCHEWAN') then 'SK'
    when {{ k }} in ('NS', 'NOVASCOTIA') then 'NS'
    when {{ k }} in ('NB', 'NEWBRUNSWICK') then 'NB'
    when {{ k }} in ('NFLD', 'NF', 'NEWFOUNDLAND', 'NEWFOUNDLANDANDLABRADOR') then 'NL'
    when {{ k }} in ('PEI', 'PRINCEEDWARDISLAND') then 'PE'
    when {{ k }} in ('NWT', 'NORTHWESTTERRITORIES') then 'NT'
    when {{ k }} in ('YUKON') then 'YT'
    when {{ k }} in ('NUNAVUT') then 'NU'
    else upper(trim({{ col }}))
end
{%- endmacro %}

{#- Postal code: upper-case, drop separators, then swap letter O <-> digit 0 by position in the A1A 1A1 pattern
    (letters at 1, 3, 5; digits at 2, 4, 6). Returns `A1A 1A1`, or null if it still does not fit. -#}
{% macro postal_repair(col) -%}
{%- set p = "regexp_replace(upper(" ~ col ~ "), '[^A-Z0-9]', '', 'g')" -%}
{%- set r -%}
replace(substr({{ p }}, 1, 1), '0', 'O') || replace(substr({{ p }}, 2, 1), 'O', '0') ||
replace(substr({{ p }}, 3, 1), '0', 'O') || replace(substr({{ p }}, 4, 1), 'O', '0') ||
replace(substr({{ p }}, 5, 1), '0', 'O') || replace(substr({{ p }}, 6, 1), 'O', '0')
{%- endset -%}
(case when length({{ p }}) = 6 and regexp_full_match({{ r }}, '[A-Z][0-9][A-Z][0-9][A-Z][0-9]')
      then left({{ r }}, 3) || ' ' || right({{ r }}, 3) end)
{%- endmacro %}

{#- Email: trimmed and lower-cased; invalid (no '@', or not local@domain.tld) -> null. -#}
{% macro email_valid(col) -%}
coalesce(regexp_full_match(lower(trim({{ col }})), '[^@\s]+@[^@\s]+\.[^@\s]+'), false)
{%- endmacro %}

{% macro email_clean(col) -%}
case when {{ email_valid(col) }} then lower(trim({{ col }})) end
{%- endmacro %}

{#- City spelling key: accents, punctuation and spaces removed, lower case (Montreal = Montréal, St Johns = St. John's). -#}
{% macro city_key(col) -%}
lower(regexp_replace(strip_accents({{ col }}), '[^A-Za-z]', '', 'g'))
{%- endmacro %}
