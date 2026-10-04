"""Turn query results into the concise, machine-scorable answer text.

Tables become a small CSV (header + rows, as in labels/benchmark_dev_answers.csv).
Floats are rounded (2 decimals by default, more for values below 1) so the text stays
short without moving any number outside the benchmark tolerances.
"""

from __future__ import annotations

import csv
import datetime as dt
import decimal
import io
import math
import re
from typing import Any

# result columns that hold a group size (not a metric)
COUNT_COL = re.compile(r"^(n|count|cnt|num_\w+|\w*_count|cases|open_cases|promises|accounts|attempts|calls|contacts|"
                       r"customers|rpcs|payments|disputes|complaints|offers|agents|records|rows|assignments|"
                       r"outbound_calls)$", re.IGNORECASE)


def fmt_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        if abs(v) < 1:
            r = round(v, 4)
        else:
            r = round(v, 2)
        s = f"{r:.4f}".rstrip("0").rstrip(".") if abs(v) < 1 else f"{r:.2f}".rstrip("0").rstrip(".")
        return s
    if isinstance(v, (dt.datetime,)):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, (dt.date,)):
        return v.isoformat()
    return str(v)


def rows_to_csv(columns: list[str], rows: list[list[Any]] | list[tuple], max_rows: int | None = None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for i, r in enumerate(rows):
        if max_rows is not None and i >= max_rows:
            break
        w.writerow([fmt_value(v) for v in r])
    return buf.getvalue().strip()


def jsonable(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.datetime, dt.date)):
        return fmt_value(v)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v
