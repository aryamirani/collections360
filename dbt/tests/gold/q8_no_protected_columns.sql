{{ config(severity='error') }}
-- depends_on: {{ ref('c360_customer') }}
-- depends_on: {{ ref('case_360') }}
-- depends_on: {{ ref('contact_events') }}
-- Q8: no gold column is tagged Protected attribute or proxy in governance/column_tags.yaml (by name).
{%- set prot = protected_columns() %}
{%- set names = [] %}
{%- for t, cols in prot.items() %}{% for c in cols %}{% do names.append(c) %}{% endfor %}{% endfor %}
{%- set found = [] %}
{%- if execute %}
  {%- for rel in [ref('c360_customer'), ref('case_360'), ref('contact_events')] %}
    {%- for col in adapter.get_columns_in_relation(rel) %}
      {%- if col.name in names %}{% do found.append(rel.identifier ~ '.' ~ col.name) %}{% endif %}
    {%- endfor %}
  {%- endfor %}
{%- endif %}
select col from (values {% for f in found %}('{{ f }}'), {% endfor %}(null)) as t(col) where col is not null
