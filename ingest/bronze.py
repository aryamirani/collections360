"""Bronze landing: raw source -> Parquet under data/bronze/<table>/, untouched except for metadata.

    uv run python -m ingest.bronze                      # all 31 tables
    uv run python -m ingest.bronze --tables agents offers
    uv run python -m ingest.bronze --limit 50000        # sample run (first N rows per CSV / per year file)

Rules
- CSV columns are ALL read as VARCHAR: ids keep leading zeros, `NA` stays the "no answer" outcome code,
  notes keep literal `N/A` / `na`. Only an empty field becomes null (README file conventions).
- Parquet sources (year-partitioned) are landed per year with their native types: data/bronze/<t>/year=YYYY/.
- Added metadata (prefixed `_` because sources already carry batch_id / extract_ts / record_hash):
    _ingest_batch_id  id of this bronze run
    _record_hash      md5 of the raw row (all columns, nulls encoded) -> exact-duplicate detection
    _extract_ts       when this run landed the row (load audit time, not business "today")
    _source_file      raw file the row came from (relative to the release root)
- A manifest row per table goes to data/bronze/_manifest.parquet (rows, bytes, seconds).
"""

from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime

import duckdb
import pandas as pd

from ingest.common import (
    BRONZE,
    GOLD,
    QUARANTINE,
    RAW,
    SILVER,
    TMP,
    connect,
    load_schema,
    qident,
    raw_source,
    sql_str,
)


def _hash_expr(columns: list[str], cast: bool) -> str:
    # chr(31) = unit separator between fields, chr(0) marks null so ('a', null) != (null, 'a').
    parts = []
    for c in columns:
        v = f"CAST({qident(c)} AS VARCHAR)" if cast else qident(c)
        parts.append(f"coalesce({v}, chr(0))")
    return "md5(concat_ws(chr(31), " + ", ".join(parts) + "))"


def land_table(con, table: str, meta: dict, batch_id: str, extract_ts: str, limit: int | None) -> dict:
    t0 = time.time()
    cols = [c["name"] for c in meta["columns"]]
    out_dir = BRONZE / table
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    lim = f" LIMIT {int(limit)}" if limit else ""
    meta_sql = (
        f"{sql_str(batch_id)} AS _ingest_batch_id, "
        f"{{hash}} AS _record_hash, "
        f"TIMESTAMP {sql_str(extract_ts)} AS _extract_ts, "
        f"{{src}} AS _source_file"
    )
    rows = 0
    if meta["format"] == "csv":
        src_rel = meta["path"]
        # Select the columns explicitly (in source order) so a header change fails loudly here.
        sel = ", ".join(qident(c) for c in cols)
        out = out_dir / "part-0.parquet"
        for parallel in (True, False):
            q = (
                f"SELECT {sel}, "
                + meta_sql.format(hash=_hash_expr(cols, cast=False), src=sql_str(src_rel))
                + f" FROM {raw_source(table, parallel=parallel)}{lim}"
            )
            try:
                con.execute(
                    f"COPY ({q}) TO {sql_str(out.as_posix())} "
                    "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)"
                )
                break
            except duckdb.NotImplementedException:
                # Quoted multi-line fields (e.g. agent notes) defeat the parallel reader.
                print(f"  {table}: parallel CSV reader refused the file, retrying single-threaded", flush=True)
        rows = con.execute(f"SELECT count(*) FROM read_parquet({sql_str(out.as_posix())})").fetchone()[0]
    else:
        base = RAW / meta["path"]
        for ydir in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("year=")):
            glob = (ydir / "*.parquet").as_posix()
            src_rel = f"{meta['path'].rstrip('/')}/{ydir.name}/"
            sel = ", ".join(qident(c) for c in cols)
            q = (
                f"SELECT {sel}, "
                + meta_sql.format(hash=_hash_expr(cols, cast=True), src=sql_str(src_rel))
                + f" FROM read_parquet({sql_str(glob)}, hive_partitioning=false){lim}"
            )
            (out_dir / ydir.name).mkdir()
            out = out_dir / ydir.name / "part-0.parquet"
            con.execute(
                f"COPY ({q}) TO {sql_str(out.as_posix())} "
                "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)"
            )
            rows += con.execute(f"SELECT count(*) FROM read_parquet({sql_str(out.as_posix())})").fetchone()[0]
    nbytes = sum(p.stat().st_size for p in out_dir.rglob("*.parquet"))
    secs = round(time.time() - t0, 1)
    return {
        "table": table,
        "format": meta["format"],
        "source_path": meta["path"],
        "rows_landed": int(rows),
        "rows_expected_readme": int(meta.get("rows") or 0),
        "columns": len(cols),
        "bronze_bytes": int(nbytes),
        "seconds": secs,
        "ingest_batch_id": batch_id,
        "extract_ts": extract_ts,
        "sample_limit": limit,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="*", help="subset of tables (default: all 31)")
    ap.add_argument("--limit", type=int, default=None, help="sample: max rows per CSV / per year file")
    args = ap.parse_args(argv)

    schema = load_schema()
    tables = args.tables or list(schema.keys())
    now = datetime.now()
    batch_id = f"BRZ_{now:%Y%m%d_%H%M%S}"
    extract_ts = f"{now:%Y-%m-%d %H:%M:%S}"
    # dbt-duckdb's COPY does not create parent folders, so the silver/quarantine roots are made here.
    for d in (BRONZE, SILVER, QUARANTINE, GOLD, TMP / "dbt"):
        d.mkdir(parents=True, exist_ok=True)

    con = connect()
    results = []
    # Small tables first so problems surface quickly.
    order = sorted(tables, key=lambda t: schema[t].get("rows") or 0)
    for t in order:
        r = land_table(con, t, schema[t], batch_id, extract_ts, args.limit)
        results.append(r)
        print(f"{t:28s} {r['rows_landed']:>11,d} rows  {r['bronze_bytes'] / 1e6:8.1f} MB  {r['seconds']:6.1f}s", flush=True)

    man_path = BRONZE / "_manifest.parquet"
    new = pd.DataFrame(results)
    if man_path.exists() and args.tables:
        old = pd.read_parquet(man_path)
        new = pd.concat([old[~old["table"].isin(new["table"])], new], ignore_index=True)
    new.to_parquet(man_path, index=False)
    print(f"bronze done: {len(results)} tables, batch {batch_id}")


if __name__ == "__main__":
    main()
