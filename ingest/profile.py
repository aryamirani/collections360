"""Profile every bronze table -> data/dq/profile.parquet (one row per table x column).

    uv run python -m ingest.profile                 # all tables
    uv run python -m ingest.profile --tables customers

Per table : row_count, rows_expected (README), exact duplicate rows (same _record_hash),
            primary-key duplicates / nulls (keys from the data dictionary).
Per column: null count / %, approx distinct, null-like tokens ('None', 'N/A', 'null', ...),
            untrimmed whitespace, min/max length, min/max value,
            cast failures against the declared type (CSV columns are VARCHAR in bronze),
            the value "shapes" of failing values (9 = digit, a = letter) -> date-format mix,
            null-rate drift: last 7 days before the snapshot vs the 90 days before that.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta

import pandas as pd

from ingest.common import DQ_DIR, SNAPSHOT_DATE, bronze_source, connect, load_schema, qident, sql_str
from ingest.keys import EVENT_DATE_COL, PRIMARY_KEYS

NULLISH = ("NULL", "NONE", "N/A", "NA", "NAN", "-", "?", "UNKNOWN", "#N/A", "NIL")

# Formats tried when the profiler (and silver) parse dates/timestamps.
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%Y%m%d", "%Y/%m/%d", "%d-%m-%Y", "%m/%d/%Y", "%d-%b-%Y", "%b %d %Y"]
TS_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d"]


def try_expr(col: str, decl: str) -> str | None:
    """SQL expression that is NULL when a non-null VARCHAR value does not parse as the declared type."""
    c = qident(col)
    if decl == "int":
        return f"try_cast({c} AS BIGINT)"
    if decl.startswith("decimal"):
        return f"try_cast({c} AS DOUBLE)"
    if decl == "boolean":
        return f"CASE WHEN lower({c}) IN ('true','false') THEN 1 END"
    if decl == "date":
        return f"try_strptime({c}, '%Y-%m-%d')"
    if decl == "timestamp":
        return f"try_strptime({c}, '%Y-%m-%d %H:%M:%S')"
    if decl in ("json",) or decl.startswith("array"):
        return f"CASE WHEN json_valid({c}) THEN 1 END"
    return None


def event_date_sql(col: str, btype: str) -> str:
    c = qident(col)
    if btype.upper().startswith("VARCHAR"):
        fmts = ", ".join(f"try_strptime({c}, '{f}')" for f in TS_FORMATS + DATE_FORMATS)
        return f"CAST(coalesce({fmts}) AS DATE)"
    return f"CAST({c} AS DATE)"


def profile_table(con, table: str, meta: dict) -> list[dict]:
    src = bronze_source(table)
    btypes = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    decl = {c["name"]: c["type"] for c in meta["columns"]}
    cols = [c["name"] for c in meta["columns"]]

    # ---- table level
    pk = PRIMARY_KEYS.get(table, [])
    pk_tuple = "(" + ", ".join(qident(k) for k in pk) + ")" if pk else "NULL"
    pk_null = " OR ".join(f"{qident(k)} IS NULL" for k in pk) or "false"
    n, n_hash, n_pk, n_pk_null = con.execute(
        f"SELECT count(*), count(DISTINCT _record_hash), count(DISTINCT {pk_tuple}), "
        f"count(*) FILTER (WHERE {pk_null}) FROM {src}"
    ).fetchone()
    pk_dup_groups_rows = 0
    if pk and n_pk < n:
        pk_dup_groups_rows = con.execute(
            f"SELECT coalesce(sum(c), 0) FROM (SELECT count(*) c FROM {src} GROUP BY {', '.join(qident(k) for k in pk)} "
            "HAVING count(*) > 1)"
        ).fetchone()[0]
    table_info = {
        "table": table,
        "row_count": int(n),
        "rows_expected": int(meta.get("rows") or 0),
        "exact_dup_rows": int(n - n_hash),  # rows beyond the first copy
        "pk_cols": ",".join(pk),
        "pk_distinct": int(n_pk),
        "pk_dup_extra_rows": int(n - n_pk - (1 if n_pk_null else 0)) if pk else None,
        "pk_rows_in_dup_groups": int(pk_dup_groups_rows),
        "pk_null_rows": int(n_pk_null),
    }

    # ---- column level, one aggregate query
    aggs, keys = [], []
    for c in cols:
        q = qident(c)
        bt = btypes.get(c, "VARCHAR").upper()
        aggs += [f"count(*) - count({q})", f"approx_count_distinct({q})"]
        keys += [(c, "null_count"), (c, "distinct_approx")]
        if bt.startswith("VARCHAR"):
            nl = ", ".join(sql_str(x) for x in NULLISH)
            aggs += [
                f"count(*) FILTER (WHERE upper(trim({q})) IN ({nl}))",
                f"count(*) FILTER (WHERE {q} <> trim({q}))",
                f"min(length({q}))",
                f"max(length({q}))",
            ]
            keys += [(c, "nullish_token_count"), (c, "untrimmed_count"), (c, "min_len"), (c, "max_len")]
            te = try_expr(c, decl.get(c, "string"))
            if te:
                aggs.append(f"count(*) FILTER (WHERE {q} IS NOT NULL AND {te} IS NULL)")
                keys.append((c, "cast_fail_count"))
        d = decl.get(c, "string")
        if bt.startswith("VARCHAR") and (d == "int" or d.startswith("decimal")):
            v = f"try_cast({q} AS DOUBLE)"  # numeric min/max, not lexical
        elif bt.startswith("VARCHAR") and d in ("date", "timestamp"):
            v = "coalesce(" + ", ".join(f"try_strptime({q}, '{f}')" for f in TS_FORMATS + DATE_FORMATS) + ")"
        elif bt.startswith(("BIGINT", "DOUBLE", "DATE", "TIMESTAMP", "INTEGER")) or d not in ("string", "enum"):
            v = q
        else:
            v = None
        if v:
            aggs += [f"CAST(min({v}) AS VARCHAR)", f"CAST(max({v}) AS VARCHAR)"]
            keys += [(c, "min_value"), (c, "max_value")]
    vals = con.execute(f"SELECT {', '.join(aggs)} FROM {src}").fetchone()
    per_col: dict[str, dict] = {c: {} for c in cols}
    for (c, k), v in zip(keys, vals):
        per_col[c][k] = v

    # ---- value shapes for columns that fail their declared type (date-format mix etc.)
    for c in cols:
        if (per_col[c].get("cast_fail_count") or 0) > 0:
            q = qident(c)
            shp = con.execute(
                f"SELECT regexp_replace(regexp_replace({q}, '[0-9]', '9', 'g'), '[A-Za-z]', 'a', 'g') AS shape, "
                f"count(*) AS n, any_value({q}) AS example FROM {src} WHERE {q} IS NOT NULL "
                "GROUP BY 1 ORDER BY 2 DESC LIMIT 8"
            ).fetchall()
            per_col[c]["value_shapes"] = json.dumps([{"shape": s, "n": int(k), "example": e} for s, k, e in shp])

    # ---- null-rate drift around the snapshot (schema drift shows up as a column going empty)
    ev = EVENT_DATE_COL.get(table)
    if ev and ev in btypes:
        d_end = SNAPSHOT_DATE
        a0 = d_end - timedelta(days=6)
        b0 = a0 - timedelta(days=90)
        ed = event_date_sql(ev, btypes[ev])
        win = (f"CASE WHEN {ed} BETWEEN DATE '{a0}' AND DATE '{d_end}' THEN 'A' "
               f"WHEN {ed} >= DATE '{b0}' AND {ed} < DATE '{a0}' THEN 'B' END")
        dag, dkeys = ["count(*) FILTER (WHERE w='A')", "count(*) FILTER (WHERE w='B')"], [None, None]
        for c in cols:
            dag += [f"count({qident(c)}) FILTER (WHERE w='A')", f"count({qident(c)}) FILTER (WHERE w='B')"]
            dkeys += [(c, "A"), (c, "B")]
        dv = con.execute(f"SELECT {', '.join(dag)} FROM (SELECT *, {win} AS w FROM {src})").fetchone()
        na, nb = dv[0], dv[1]
        if na >= 100 and nb >= 100:
            for i in range(2, len(dv), 2):
                c = dkeys[i][0]
                ra, rb = 1 - dv[i] / na, 1 - dv[i + 1] / nb
                per_col[c]["null_pct_last7d"] = round(100 * ra, 2)
                per_col[c]["null_pct_prev90d"] = round(100 * rb, 2)
                if abs(ra - rb) >= 0.3:
                    per_col[c]["drift_flag"] = True
                    per_col[c]["drift_note"] = (
                        f"null rate {100 * rb:.1f}% ({b0}..{a0 - timedelta(days=1)}) -> {100 * ra:.1f}% ({a0}..{d_end})"
                    )

    rows = []
    for i, c in enumerate(cols):
        r = dict(table_info)
        r.update(
            {
                "column": c,
                "ordinal": i + 1,
                "declared_type": decl.get(c),
                "bronze_type": btypes.get(c),
                "null_pct": round(100 * (per_col[c].get("null_count") or 0) / n, 3) if n else None,
            }
        )
        r.update(per_col[c])
        rows.append(r)
    return rows


COLUMNS = [
    "table", "row_count", "rows_expected", "exact_dup_rows", "pk_cols", "pk_distinct", "pk_dup_extra_rows",
    "pk_rows_in_dup_groups", "pk_null_rows", "column", "ordinal", "declared_type", "bronze_type", "null_count",
    "null_pct", "distinct_approx", "nullish_token_count", "untrimmed_count", "min_len", "max_len",
    "cast_fail_count", "value_shapes", "min_value", "max_value", "null_pct_last7d", "null_pct_prev90d",
    "drift_flag", "drift_note",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", nargs="*")
    args = ap.parse_args(argv)
    schema = load_schema()
    tables = args.tables or list(schema.keys())
    con = connect()
    out = DQ_DIR / "profile.parquet"
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for t in tables:
        t0 = time.time()
        rows = profile_table(con, t, schema[t])
        all_rows += rows
        r0 = rows[0]
        print(
            f"{t:28s} rows={r0['row_count']:>10,d} exact_dups={r0['exact_dup_rows']:>7,d} "
            f"pk_dups={r0['pk_dup_extra_rows'] or 0:>7,d} cast_fail_cols={sum(1 for r in rows if (r.get('cast_fail_count') or 0) > 0):>3d} "
            f"drift_cols={sum(1 for r in rows if r.get('drift_flag')):>2d}  {time.time() - t0:5.1f}s",
            flush=True,
        )
    df = pd.DataFrame(all_rows).reindex(columns=COLUMNS)
    df["drift_flag"] = df["drift_flag"].fillna(False).astype(bool)
    if out.exists() and args.tables:
        old = pd.read_parquet(out)
        df = pd.concat([old[~old["table"].isin(tables)], df], ignore_index=True)
    df.to_parquet(out, index=False)
    print(f"profile written: {out} ({len(df)} column rows)")


if __name__ == "__main__":
    main()
