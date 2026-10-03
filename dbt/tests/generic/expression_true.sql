{# Rows for which `expression` is false (nulls count as passing). #}
{% test expression_true(model, expression) %}
select * from {{ model }} where not coalesce(({{ expression }}), true)
{% endtest %}
