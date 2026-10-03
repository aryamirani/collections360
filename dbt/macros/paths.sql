{% macro silver_location(name) -%}
{{ var('silver_root') }}/{{ name }}.parquet
{%- endmacro %}

{% macro quarantine_location(name) -%}
{{ var('quarantine_root') }}/{{ name }}.parquet
{%- endmacro %}

{# Bronze source with an optional row limit for development runs (var sample_rows > 0). #}
{% macro bronze(name) -%}
{%- if var('sample_rows') | int > 0 -%}
(SELECT * FROM {{ source('bronze', name) }} LIMIT {{ var('sample_rows') | int }})
{%- else -%}
{{ source('bronze', name) }}
{%- endif -%}
{%- endmacro %}

{% macro gold_location(name) -%}
{{ var('gold_root') }}/{{ name }}.parquet
{%- endmacro %}
