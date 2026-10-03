"""Drift and anomaly monitor for the key silver tables ("row counts, nulls, distributions").

    uv run python -m dq.drift                       # all tables -> data/dq/drift.parquet + docs/drift_report.md
    uv run python -m dq.drift --tables contact_history,transactions --no-report

What it checks (current period vs a reference period; defaults are Sep 2026 vs Jun-Aug 2026, snapshot 2026-09-28):

  row_count        rows per day, current vs reference.
  null_rate        share of NULLs per column, current vs reference (+ the day the shift started).
  psi              Population Stability Index per categorical / numeric column (deciles of the reference).
  schema           columns that appear or disappear between the periods (e.g. channel -> channel_v2, REL-0926).
  anomaly_day /    daily count and rate metrics against a trend- and weekday-aware baseline (same weekday of the
  anomaly_episode  previous 4 weeks) with robust z-scores, merged into episodes and matched to ops_events
                   (INC-0914, INC-0923, REL-0926, ...) and to stat holidays.

Table-specific periods: account_monthly_snapshot compares the latest snapshot (quarter-end) with the previous one;
card_accounts keeps one row per account, so it compares origination vintages (last 3 months vs the 3 before).
PSI thresholds are the usual ones: < 0.10 stable, 0.10-0.25 watch, >= 0.25 alert.

Outputs: data/dq/drift.parquet (one row per check, long format), docs/drift_report.md. No dependencies beyond
duckdb / pandas / numpy; PSI and the anomaly statistics are implemented here.
"""

# ruff: noqa: ISC004  (report prose is built from implicit string concatenation inside lists)
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from ingest.common import DQ_DIR, REPO, SILVER, SNAPSHOT_DATE, TMP, sql_str

OUT_PARQUET = DQ_DIR / "drift.parquet"
OUT_REPORT = REPO / "docs" / "drift_report.md"

PSI_WATCH, PSI_ALERT = 0.10, 0.25
NULL_WATCH, NULL_ALERT = 0.01, 0.05          # absolute change in null share
ROWS_WATCH, ROWS_ALERT = 0.20, 0.50          # relative change in rows per day
Z_MIN, REL_MIN = 4.0, 0.25                   # anomaly: |robust z| and relative deviation from the expected value
EVENT_LAG_DAYS = 14                          # an incident can show up to this long after it ended
ACUTE_DAYS = 3                               # events at most this long may be matched on time alone
SEASON_WEEKS = (1, 2, 3, 4)                  # baseline = median of the same weekday over the previous 4 weeks

# Static calendar for annotating anomalies (Canadian statutory holidays in the monitored range).
HOLIDAYS = {
    date(2026, 1, 1): "New Year's Day", date(2026, 2, 16): "Family Day", date(2026, 4, 3): "Good Friday",
    date(2026, 5, 18): "Victoria Day", date(2026, 7, 1): "Canada Day", date(2026, 9, 7): "Labour Day",
}

COLUMNS = ["run_date", "check_type", "table_name", "column_name", "metric", "window", "ref_start", "ref_end",
           "cur_start", "cur_end", "ref_value", "cur_value", "abs_change", "rel_change", "score", "status",
           "first_day", "last_day", "explained_by", "explanation_scope", "note"]


# ------------------------------------------------------------------------------------------------ statistics


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index between two aligned count (or proportion) vectors.

    PSI = sum((a_i - e_i) * ln(a_i / e_i)) over bins, on proportions with a floor of `eps` so empty bins do not blow
    up. 0 for identical distributions, symmetric, always >= 0. NaN if either side is empty.
    """
    e, a = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if e.shape != a.shape:
        raise ValueError("expected and actual must have the same bins")
    if e.sum() <= 0 or a.sum() <= 0:
        return float("nan")
    e = np.maximum(e / e.sum(), eps)
    a = np.maximum(a / a.sum(), eps)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "ok"
    return "alert" if v >= PSI_ALERT else "watch" if v >= PSI_WATCH else "ok"


def mad_sigma(x) -> float:
    """Robust standard deviation: 1.4826 * median absolute deviation."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def two_prop_z(k1: float, n1: float, k2: float, n2: float) -> float:
    """z statistic for the difference of two proportions (pooled variance)."""
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float((k2 / n2 - k1 / n1) / se) if se > 0 else 0.0


def count_anomalies(s: pd.Series, ref: tuple, cur: tuple, z_min: float = Z_MIN, rel_min: float = REL_MIN) -> pd.DataFrame:
    """Daily count vs a seasonal-naive forecast (median of the same weekday over the previous 4 weeks).

    The log-ratio between actual and forecast is centred and scaled with its robust spread over the reference
    period, so a steady growth trend and the weekly cycle are not flagged. Returns one row per current day:
    x, expected, rel (actual / expected - 1), z, flag.
    """
    s = s.astype(float)
    base = pd.concat([s.shift(7 * k) for k in SEASON_WEEKS], axis=1).median(axis=1)
    r = np.log((s + 1) / (base + 1))
    rr = r[ref[0]:ref[1]].dropna()
    centre = float(rr.median()) if len(rr) else 0.0
    scale = max(mad_sigma(rr), 0.05) if len(rr) else 0.05
    z = (r - centre) / scale
    expected = (base + 1) * math.exp(centre) - 1
    out = pd.DataFrame({"x": s, "expected": expected, "rel": s / expected.where(expected > 0) - 1, "z": z})[cur[0]:cur[1]]
    out["flag"] = (out["z"].abs() >= z_min) & (out["rel"].abs() >= rel_min)
    return out


def rate_anomalies(num: pd.Series, den: pd.Series, ref: tuple, cur: tuple, window: int = 1,
                   z_min: float = Z_MIN, rel_min: float = REL_MIN) -> pd.DataFrame:
    """Daily (window=1) or trailing-7-day rate against the reference rate, with a binomial z-score whose variance
    is inflated by the over-dispersion seen in the reference period (so day-of-week effects do not flag)."""
    num, den = num.astype(float), den.astype(float)
    if window > 1:
        num, den = num.rolling(window, min_periods=window).sum(), den.rolling(window, min_periods=window).sum()
    mask = (den.index >= ref[0]) & (den.index <= ref[1])
    p0 = float(num[mask].sum() / den[mask].sum()) if den[mask].sum() > 0 else float("nan")
    out = pd.DataFrame(columns=["x", "n", "ref_rate", "rel", "z", "flag"])
    if not (0 < p0 < 1):
        return out
    z0 = (num - den * p0) / np.sqrt((den * p0 * (1 - p0)).where(den > 0))
    zr = z0[mask].dropna()
    centre = float(zr.median()) if len(zr) else 0.0
    phi = max(mad_sigma(zr) ** 2, 1.0) if len(zr) else 1.0
    z = (z0 - centre) / math.sqrt(phi)
    out = pd.DataFrame({"x": num / den.where(den > 0), "n": den, "ref_rate": p0, "z": z})[cur[0]:cur[1]]
    out["rel"] = out["x"] / p0 - 1
    out["flag"] = (out["z"].abs() >= z_min) & (out["rel"].abs() >= rel_min)
    return out.dropna(subset=["z"])


def episodes(flags: pd.Series, max_gap: int = 1) -> list[tuple]:
    """Merge flagged days into (first_day, last_day) episodes; gaps of up to `max_gap` unflagged days are bridged."""
    days = sorted(flags[flags].index)
    out: list[list] = []
    for d in days:
        if out and (d - out[-1][1]).days <= max_gap + 1:
            out[-1][1] = d
        else:
            out.append([d, d])
    return [(a, b) for a, b in out]


def change_start(series: pd.Series, ref_mean: float, ref_sd: float, min_run: int = 2) -> pd.Timestamp | None:
    """First day of the first run (>= min_run days, or one reaching the end) beyond max(3 pp, 4 sd) of the reference level."""
    thr = max(0.03, 4 * (0.0 if pd.isna(ref_sd) else ref_sd))
    out = ((series - ref_mean).abs() > thr).to_numpy()
    for i in range(len(out)):
        if out[i] and out[i:i + min_run].all():
            return series.index[i]
    return None


def match_events(table: str, first: date, last: date, events: list[dict]) -> tuple[list[str], str]:
    """Candidate ops events (and stat holidays) for an anomaly spanning first..last. Returns (ids, scope).

    An event is a candidate if the anomaly starts inside its causal window [start - 1 day, end + 14 days] and the table
    is one the event lists as affected ("listed"), or the event is acute (<= 3 days, "time_only"). Acute events win
    over long-running ones, listed over time-only, and then the closest one (days between the event's end and the
    anomaly's first day); ties are all kept.
    """
    cands = []
    for e in events:
        if not (e["start"] - timedelta(days=1) <= first <= e["end"] + timedelta(days=EVENT_LAG_DAYS)):
            continue
        listed = table in e["tables"]
        acute = (e["end"] - e["start"]).days <= ACUTE_DAYS
        if listed or acute:
            cands.append(((not acute, not listed, max(0, (first - e["end"]).days)), e["id"], "listed" if listed else "time_only"))
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    hol = [f"holiday:{HOLIDAYS[d]}" for d in days if d in HOLIDAYS]
    if hol and len(hol) == len(days):  # a stat holiday explains it on its own
        return hol, "calendar"
    ids, scope = [], []
    if cands:
        best = min(c[0] for c in cands)
        ids = [c[1] for c in cands if c[0] == best]
        scope = [c[2] for c in cands if c[0] == best]
    if hol:
        ids += hol
        scope.append("calendar")
    return ids, ",".join(sorted(set(scope)))


# ------------------------------------------------------------------------------------------------ table specs


@dataclass
class Metric:
    """A daily metric. kind='count': rows matching `num` per day. kind='rate': rows matching `num` / rows matching `den`."""
    name: str
    kind: str
    num: str = "TRUE"
    den: str = "TRUE"
    date_expr: str | None = None   # defaults to the table's axis (e.g. dispute_date for 'disputes logged')


@dataclass
class Spec:
    table: str
    axis: str
    mode: str = "daily"                # daily | asof | vintage
    metrics: list[Metric] = field(default_factory=list)
    only: tuple | None = None          # monitor just these columns (null rate, schema, PSI); None = all
    skip_psi: tuple = ()
    skip_null: tuple = ()


# Tables that are cohorts by their axis (cases by open date, promises by creation, cards by vintage) carry outcome and
# time-since-open columns that are empty by design for young cohorts (dpd_at_day_30, cure_date, outcome, *_m06 ...).
# Comparing those across cohorts would only measure seasoning, so these tables monitor the intake attributes only.
SPECS = [
    Spec("contact_history", "contact_ts_utc", metrics=[
        Metric("contacts", "count"),
        Metric("call contacts", "count", "channel = 'call'"),
        Metric("dispute rate", "rate", "dispute_raised_flag"),
        Metric("complaint rate", "rate", "complaint_raised_flag"),
        Metric("hardship-mention rate", "rate", "hardship_mentioned_flag"),
        Metric("outbound-call RPC rate", "rate", "rpc_flag AND channel = 'call' AND direction = 'outbound'",
               "channel = 'call' AND direction = 'outbound'"),
    ]),
    Spec("collections_cases", "case_open_date", metrics=[
        Metric("cases opened", "count"),
        Metric("disputes logged", "count", "dispute_date IS NOT NULL", date_expr="dispute_date"),
        Metric("complaints logged", "count", "complaint_date IS NOT NULL", date_expr="complaint_date"),
    ], only=("case_open_reason", "primary_product", "accounts_in_case_count", "entry_dpd", "entry_overdue",
             "language_of_service", "prior_cases_12m", "test_cell")),
    Spec("promises_to_pay", "ptp_created_ts", metrics=[
        Metric("promises created", "count"),
    ], only=("product", "ptp_channel", "ptp_amount", "days_to_due_at_creation", "ptp_type", "ptp_sequence_in_case",
             "prior_broken_ptp_count", "overdue_at_creation", "ptp_to_overdue_ratio", "dpd_at_creation",
             "payment_method_promised", "grace_days", "src_system", "reminder_scheduled_flag")),
    Spec("transactions", "posting_date", metrics=[
        Metric("transactions", "count"),
        Metric("payment transactions", "count", "txn_type IN ('card_payment', 'loan_payment', 'bill_payment')"),
    ]),
    Spec("account_monthly_snapshot", "month_end_date", mode="asof"),
    Spec("card_accounts", "open_date", mode="vintage",
         only=("product_code", "card_network", "card_tier", "secured_card_flag", "credit_limit", "cash_advance_limit",
               "purchase_apr", "cash_apr", "annual_fee", "account_status", "utilisation", "current_balance", "dpd",
               "dpd_bucket", "penalty_rate_flag", "min_payment_formula_code")),
]

SKIP_NAME = re.compile(r"(^_|_id$|^id$|_ids$|_hash$|_ref$|_raw$|dq_flags|_ts$|_ts_|_date$|_at$|phone|_name$|^name_|"
                       r"description|_desc$|note|text|masked|^txn_|_number$)")


def connect() -> duckdb.DuckDBPyConnection:
    """DuckDB in memory, 2 GB / 3 threads (8 GB dev machine)."""
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=3")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={sql_str(TMP.as_posix())}")
    return con


def src(table: str) -> str:
    return f"read_parquet({sql_str((SILVER / f'{table}.parquet').as_posix())})"


def load_events(con) -> list[dict]:
    p = SILVER / "ops_events.parquet"
    if not p.exists():
        return []
    df = con.execute(f"SELECT event_id, event_type, system, start_ts, end_ts, description, affected_tables FROM {src('ops_events')}").df()
    out = []
    for r in df.itertuples():
        try:
            tabs = json.loads(r.affected_tables) if isinstance(r.affected_tables, str) else []
        except ValueError:
            tabs = []
        out.append({"id": r.event_id, "type": r.event_type, "system": r.system, "start": pd.Timestamp(r.start_ts).date(),
                    "end": pd.Timestamp(r.end_ts).date(), "tables": tabs, "description": r.description})
    return out


# ------------------------------------------------------------------------------------------------ windows


def resolve_windows(con, spec: Spec, ref: tuple, cur: tuple) -> tuple[tuple, tuple, str]:
    """(reference, current, description) as inclusive date pairs for this table."""
    if spec.mode == "daily":
        return ref, cur, "daily"
    ax = f"CAST({spec.axis} AS DATE)"
    if spec.mode == "asof":  # latest snapshot vs the previous one
        d = con.execute(f"SELECT DISTINCT {ax} FROM {src(spec.table)} ORDER BY 1 DESC LIMIT 2").fetchall()
        c, r = d[0][0], d[1][0]
        return (r, r), (c, c), f"latest snapshot {c} vs previous snapshot {r}"
    mx = con.execute(f"SELECT max({ax}) FROM {src(spec.table)}").fetchone()[0]  # vintage: last 3 months vs 3 before
    cs = (pd.Timestamp(mx).to_period("M") - 2).start_time.date()
    rs = (pd.Timestamp(mx).to_period("M") - 5).start_time.date()
    return (rs, cs - timedelta(days=1)), (cs, mx), f"origination vintages {cs}..{mx} vs {rs}..{cs - timedelta(days=1)}"


def _pred(axis: str, w: tuple, ty: str = "DATE") -> str:
    """Window predicate on the raw axis column (sargable, so Parquet row groups can be skipped)."""
    if ty.startswith("TIMESTAMP"):
        return f"({axis} >= TIMESTAMP '{w[0]} 00:00:00' AND {axis} < TIMESTAMP '{w[1] + timedelta(days=1)} 00:00:00')"
    return f"({axis} BETWEEN DATE '{w[0]}' AND DATE '{w[1]}')"


def _days(w: tuple) -> int:
    return (w[1] - w[0]).days + 1


# ------------------------------------------------------------------------------------------------ checks


class Register:
    def __init__(self, run_date: date):
        self.rows: list[dict] = []
        self.run_date = run_date

    def add(self, **kw):
        row = {c: None for c in COLUMNS}
        row.update(run_date=self.run_date, **kw)
        for k in ("ref_start", "ref_end", "cur_start", "cur_end", "first_day", "last_day"):
            if isinstance(row[k], pd.Timestamp):
                row[k] = row[k].date()
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)


def check_table_profile(con, spec: Spec, ref: tuple, cur: tuple, reg: Register, events: list[dict]) -> dict:
    """row_count, null_rate, schema and psi for one table. Returns notes used by the report."""
    t, ax = spec.table, spec.axis
    s = src(t)
    desc = con.execute(f"DESCRIBE SELECT * FROM {s}").df()
    cols = dict(zip(desc["column_name"], desc["column_type"]))
    rp, cp = _pred(ax, ref, cols[ax]), _pred(ax, cur, cols[ax])
    base = {"table_name": t, "ref_start": ref[0], "ref_end": ref[1], "cur_start": cur[0], "cur_end": cur[1]}
    # both windows are materialised once (column _w = 'r' | 'c'); every later query scans this small table
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE wt AS
            SELECT *, CASE WHEN {rp} THEN 'r' ELSE 'c' END AS _w FROM {s} WHERE {rp} OR {cp}"""
    )
    sel = ["count(*) FILTER (WHERE _w = 'r') AS rn", "count(*) FILTER (WHERE _w = 'c') AS cn"]
    for i, c in enumerate(cols):
        sel.append(f'count("{c}") FILTER (WHERE _w = \'r\') AS r{i}')
        sel.append(f'count("{c}") FILTER (WHERE _w = \'c\') AS c{i}')
    r = con.execute(f"SELECT {', '.join(sel)} FROM wt").fetchone()
    rn, cn = r[0], r[1]
    if rn == 0 or cn == 0:
        reg.add(check_type="row_count", metric="rows", window="period", status="alert", ref_value=rn, cur_value=cn,
                note="empty reference or current window", **base)
        return {"rows": (rn, cn)}

    # row_count (per day)
    rd, cd = rn / _days(ref), cn / _days(cur)
    rel = cd / rd - 1 if rd else float("nan")
    st = "alert" if abs(rel) >= ROWS_ALERT else "watch" if abs(rel) >= ROWS_WATCH else "ok"
    reg.add(check_type="row_count", metric="rows per day", window="period", ref_value=rd, cur_value=cd, abs_change=cd - rd,
            rel_change=rel, score=abs(rel), status=st, note=f"{rn:,} rows in the reference window, {cn:,} in the current one", **base)

    flagged_nulls = []
    for i, c in enumerate(cols):
        if c in spec.skip_null or (spec.only is not None and c not in spec.only):
            continue
        rnn, cnn = r[2 + 2 * i], r[3 + 2 * i]
        rnull, cnull = 1 - rnn / rn, 1 - cnn / cn
        delta = cnull - rnull
        st = "alert" if abs(delta) >= NULL_ALERT else "watch" if abs(delta) >= NULL_WATCH else "ok"
        z = two_prop_z(rn - rnn, rn, cn - cnn, cn)
        reg.add(check_type="null_rate", column_name=c, metric="null share", window="period", ref_value=rnull, cur_value=cnull,
                abs_change=delta, rel_change=(cnull / rnull - 1) if rnull > 0 else None, score=abs(z), status=st, **base)
        if st != "ok":
            flagged_nulls.append((c, rnull, cnull))
        # schema drift: a column that has values in only one of the two periods
        appeared = rnn / rn <= 0.001 and cnn / cn >= 0.01
        gone = rnn / rn >= 0.01 and cnn / cn <= 0.001
        if appeared or gone:
            first, last = con.execute(
                f'SELECT min(CAST({ax} AS DATE)), max(CAST({ax} AS DATE)) FROM {s} WHERE "{c}" IS NOT NULL').fetchone()
            day = first if appeared else last + timedelta(days=1)
            ids, scope = match_events(t, day, day, events)
            reg.add(check_type="schema", column_name=c, explained_by=",".join(ids) or None, explanation_scope=scope or None, metric="column appeared" if appeared else "column disappeared",
                    window="period", ref_value=1 - rnull, cur_value=1 - cnull, abs_change=cnull - rnull, status="alert",
                    first_day=first if appeared else None, last_day=last if gone else None,
                    note=f"first non-null value on {first}" if appeared else f"last non-null value on {last}", **base)

    # null-rate shift start day (daily axes only)
    if spec.mode == "daily":
        for c, rnull, cnull in flagged_nulls:
            d = null_shift_day(con, spec, c, ref, cur)
            if d is not None:
                for row in reg.rows[::-1]:
                    if row["table_name"] == t and row["check_type"] == "null_rate" and row["column_name"] == c:
                        row["first_day"] = d
                        ids, scope = match_events(t, d, d, events)
                        row["explained_by"], row["explanation_scope"] = ",".join(ids) or None, scope or None
                        row["note"] = f"null share starts to move on {d}"
                        break

    check_psi(con, spec, cols, ref, cur, reg, base)
    con.execute("DROP TABLE IF EXISTS wt")
    return {"rows": (rn, cn)}


def null_shift_day(con, spec: Spec, col: str, ref: tuple, cur: tuple) -> date | None:
    ax = f"CAST({spec.axis} AS DATE)"
    df = con.execute(
        f"""SELECT {ax} AS d, avg(("{col}" IS NULL)::INT) AS nr FROM {src(spec.table)}
            WHERE {ax} BETWEEN DATE '{ref[0]}' AND DATE '{cur[1]}' GROUP BY 1 ORDER BY 1"""
    ).df()
    df["d"] = pd.to_datetime(df["d"])
    s = df.set_index("d")["nr"]
    rs = s[pd.Timestamp(ref[0]):pd.Timestamp(ref[1])]
    cs = s[pd.Timestamp(cur[0]):pd.Timestamp(cur[1])]
    if len(rs) < 5 or len(cs) < 2:
        return None
    d = change_start(cs, float(rs.mean()), float(rs.std(ddof=0)))
    return d.date() if d is not None else None


def check_psi(con, spec: Spec, cols: dict, ref: tuple, cur: tuple, reg: Register, base: dict) -> None:
    rp, cp = "_w = 'r'", "_w = 'c'"
    cand = []
    for c, ty in cols.items():
        if spec.only is not None and c not in spec.only:
            continue
        if SKIP_NAME.search(c) or c in spec.skip_psi or ty.endswith("[]") or ty.startswith(("DATE", "TIMESTAMP")):
            continue
        cand.append((c, ty))
    if not cand:
        return
    card = con.execute(
        "SELECT " + ", ".join(f'approx_count_distinct("{c}")' for c, _ in cand) + " FROM wt"
    ).fetchone()
    numeric = [(c, ty) for (c, ty), k in zip(cand, card) if ty not in ("VARCHAR", "BOOLEAN") and k > 12]
    categorical = [(c, ty) for (c, ty), k in zip(cand, card) if (c, ty) not in numeric and 1 < k <= 60]

    for c, _ in categorical:
        df = con.execute(
            f"""SELECT CAST("{c}" AS VARCHAR) AS v, count(*) FILTER (WHERE {rp}) AS r, count(*) FILTER (WHERE {cp}) AS c
                FROM wt WHERE "{c}" IS NOT NULL GROUP BY 1"""
        ).df()
        if df["r"].sum() == 0 or df["c"].sum() == 0:
            continue
        v = psi(df["r"], df["c"])
        top = df.assign(d=(df["c"] / df["c"].sum() - df["r"] / df["r"].sum())).sort_values("d", key=abs, ascending=False).iloc[0]
        reg.add(check_type="psi", column_name=c, metric="PSI (categories)", window="period", score=v, status=psi_status(v),
                note=f"largest move: {top['v']} {top['r'] / df['r'].sum():.1%} -> {top['c'] / df['c'].sum():.1%}", **base)

    if numeric:
        qs = [i / 10 for i in range(1, 10)]
        qrow = con.execute(
            "SELECT " + ", ".join(f'quantile_cont("{c}", {qs}) FILTER (WHERE {rp})' for c, _ in numeric) + " FROM wt"
        ).fetchone()
        cuts = {c: sorted({round(float(x), 10) for x in (q or []) if x is not None}) for (c, _), q in zip(numeric, qrow)}
        sel = []
        for c, _ in numeric:
            sel.append(f'count("{c}") FILTER (WHERE {rp}) AS rt_{len(sel)}')
            sel.append(f'count("{c}") FILTER (WHERE {cp}) AS ct_{len(sel)}')
            sel.append(f'avg("{c}") FILTER (WHERE {rp}) AS ar_{len(sel)}')
            sel.append(f'avg("{c}") FILTER (WHERE {cp}) AS ac_{len(sel)}')
            for k, x in enumerate(cuts[c]):
                sel.append(f'count(*) FILTER (WHERE {rp} AND "{c}" <= {x!r}) AS rb_{len(sel)}')
                sel.append(f'count(*) FILTER (WHERE {cp} AND "{c}" <= {x!r}) AS cb_{len(sel)}')
        res = con.execute(f"SELECT {', '.join(sel)} FROM wt").fetchone()
        pos = 0
        for c, _ in numeric:
            rt, ct, ma, mb = res[pos], res[pos + 1], res[pos + 2], res[pos + 3]
            pos += 4
            k = len(cuts[c])
            rcum = [res[pos + 2 * j] for j in range(k)] + [rt]
            ccum = [res[pos + 2 * j + 1] for j in range(k)] + [ct]
            pos += 2 * k
            if k == 0 or rt == 0 or ct == 0:
                continue
            rbin, cbin = np.diff([0] + rcum), np.diff([0] + ccum)
            v = psi(rbin, cbin)
            reg.add(check_type="psi", column_name=c, metric="PSI (deciles)", window="period", score=v, status=psi_status(v),
                    ref_value=ma, cur_value=mb, abs_change=(mb - ma) if ma is not None and mb is not None else None,
                    rel_change=(mb / ma - 1) if ma and mb is not None else None,
                    note=f"mean {_fmt(ma)} -> {_fmt(mb)}" if ma is not None and mb is not None else None, **base)


def daily_frame(con, spec: Spec, start: date, end: date) -> dict[str, pd.DataFrame]:
    """name -> DataFrame(d, num, den) for every daily metric of the table."""
    out: dict[str, pd.DataFrame] = {}
    groups: dict[str, list[Metric]] = {}
    for m in spec.metrics:
        groups.setdefault(m.date_expr or spec.axis, []).append(m)
    for dexpr, ms in groups.items():
        ax = f"CAST({dexpr} AS DATE)"
        sel = []
        for i, m in enumerate(ms):
            sel.append(f"count(*) FILTER (WHERE {m.num}) AS n{i}")
            sel.append(f"count(*) FILTER (WHERE {m.den}) AS d{i}")
        df = con.execute(
            f"SELECT {ax} AS d, {', '.join(sel)} FROM {src(spec.table)} "
            f"WHERE {ax} BETWEEN DATE '{start}' AND DATE '{end}' GROUP BY 1 ORDER BY 1"
        ).df()
        df["d"] = pd.to_datetime(df["d"])
        df = df.set_index("d").reindex(pd.date_range(start, end, freq="D")).fillna(0)
        for i, m in enumerate(ms):
            out[m.name] = pd.DataFrame({"num": df[f"n{i}"], "den": df[f"d{i}"]})
    return out


def partial_last_day(s: pd.Series, last: pd.Timestamp) -> bool:
    """True if the snapshot day holds less than half the usual volume (the extract is cut mid-day)."""
    base = pd.concat([s.shift(7 * k) for k in SEASON_WEEKS], axis=1).median(axis=1)
    return bool(base.get(last, 0) > 0 and s.get(last, 0) < 0.5 * base[last])


def check_daily(con, spec: Spec, ref: tuple, cur: tuple, events: list[dict], reg: Register) -> dict:
    """Daily count / rate anomalies, merged into episodes and matched to ops events. Returns notes for the report."""
    t = spec.table
    start = ref[0] - timedelta(days=7 * max(SEASON_WEEKS))
    series = daily_frame(con, spec, start, cur[1])
    partial: dict[str, date] = {}
    rw = (pd.Timestamp(ref[0]), pd.Timestamp(ref[1]))
    for m in spec.metrics:
        df = series[m.name]
        last = pd.Timestamp(cur[1])
        # a partial snapshot day (e.g. 614 contacts at 06:56 on 2026-09-28) would read as a collapse: drop it
        if partial_last_day(df["num"] if m.kind == "count" else df["den"], last):
            partial[m.name] = last.date()
            last = last - pd.Timedelta(days=1)
        cw = (pd.Timestamp(cur[0]), last)
        base_kw = {"table_name": t, "ref_start": ref[0], "ref_end": ref[1], "cur_start": cur[0], "cur_end": last}
        runs = []
        if m.kind == "count":
            runs.append(("1d", count_anomalies(df["num"], rw, cw)))
        else:
            runs.append(("1d", rate_anomalies(df["num"], df["den"], rw, cw, 1)))
            runs.append(("7d", rate_anomalies(df["num"], df["den"], rw, cw, 7)))
        for window, a in runs:
            if a.empty:
                continue
            exp_col = "expected" if "expected" in a else "ref_rate"
            cal_days: set = set()
            for first, last_d in episodes(a["flag"]):
                ep = a.loc[first:last_d]
                ep = ep[ep["flag"]]
                direction = "up" if ep["rel"].mean() > 0 else "down"
                ids, scope = match_events(t, first.date(), last_d.date(), events)
                status = "watch" if scope == "calendar" else "alert"  # explained by a stat holiday only
                if status == "watch":
                    cal_days.update(ep.index)
                reg.add(check_type="anomaly_episode", metric=m.name, window=window, ref_value=float(ep[exp_col].mean()),
                        cur_value=float(ep["x"].mean()), rel_change=float(ep["rel"].mean()), score=float(ep["z"].abs().max()),
                        status=status, first_day=first, last_day=last_d, explained_by=",".join(ids) or None,
                        explanation_scope=scope or None,
                        note=f"{direction}, {len(ep)} flagged day(s), peak |z| {ep['z'].abs().max():.1f}, "
                             f"mean {ep['rel'].mean():+.0%} vs expected", **base_kw)
            for d in a.index[a["flag"]]:
                row = a.loc[d]
                reg.add(check_type="anomaly_day", metric=m.name, window=window, ref_value=float(row[exp_col]),
                        cur_value=float(row["x"]), abs_change=float(row["x"] - row[exp_col]), rel_change=float(row["rel"]),
                        score=float(abs(row["z"])), status="watch" if d in cal_days else "alert", first_day=d, last_day=d,
                        **base_kw)
    return {"partial_day": partial}


# ------------------------------------------------------------------------------------------------ run


def run(tables: list[str] | None = None, cur_end: date = SNAPSHOT_DATE, report: bool = True, verbose: bool = True,
        out_parquet=OUT_PARQUET, out_report=OUT_REPORT) -> pd.DataFrame:
    con = connect()
    cur = (cur_end.replace(day=1), cur_end)
    ref_end = cur[0] - timedelta(days=1)
    ref = ((pd.Timestamp(cur[0]) - pd.DateOffset(months=3)).date(), ref_end)
    events = load_events(con)
    reg = Register(cur_end)
    meta: dict = {"tables": {}, "events": events, "daily_ref": ref, "daily_cur": cur}
    for spec in SPECS:
        if tables and spec.table not in tables:
            continue
        r, c, desc = resolve_windows(con, spec, ref, cur)
        if verbose:
            print(f"[drift] {spec.table}: {desc} ref={r[0]}..{r[1]} cur={c[0]}..{c[1]}", flush=True)
        info = check_table_profile(con, spec, r, c, reg, events)
        info.update(window_desc=desc, ref=r, cur=c, mode=spec.mode)
        if spec.mode == "daily" and spec.metrics:
            info.update(check_daily(con, spec, r, c, events, reg))
        meta["tables"][spec.table] = info
    df = reg.frame()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    if report:
        out_report.write_text(render(df, meta))
    if verbose:
        flagged = df[df["status"] != "ok"]
        print(f"[drift] {len(df)} checks, {len(flagged)} flagged -> {out_parquet}" + (f", {out_report}" if report else ""), flush=True)
    con.close()
    return df


# ------------------------------------------------------------------------------------------------ report


def _fmt(v, kind: str = "num") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if kind == "pct":
        return f"{v:.1%}"
    if kind == "rel":
        return f"{v:+.0%}"
    if kind == "d":
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:,.3g}" if abs(v) < 1000 else f"{v:,.0f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "\\|").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


def _short(items: list[str], n: int) -> str:
    return "; ".join(items[:n]) + (f" (+{len(items) - n} more)" if len(items) > n else "")


def _day(v) -> str:
    return "" if v is None or pd.isna(v) else str(v)


def event_coverage(df: pd.DataFrame, events: list[dict]) -> pd.DataFrame:
    """One row per ops event: which monitor signals fall in its causal window (schema drift first, then episodes by |z|)."""
    rows = []
    sig = df[df["check_type"].isin(["schema", "anomaly_episode"])].sort_values(["check_type", "score"], ascending=[False, False])
    for e in events:
        hits = []
        for r in sig.itertuples():
            if not (isinstance(r.explained_by, str) and e["id"] in r.explained_by.split(",")):
                continue
            if r.check_type == "schema":
                hits.append(f"{r.table_name}.{r.column_name} {r.metric} ({r.first_day if not pd.isna(r.first_day) else r.last_day})")
            else:
                hits.append(f"{r.table_name}: {r.metric} ({r.window}) {r.first_day}..{r.last_day} {r.rel_change:+.0%}")
        rows.append({"event": e["id"], "type": e["type"], "when": f"{e['start']}..{e['end']}", "what": e["description"],
                     "detected": "yes" if hits else "no",
                     "signals": _short(list(dict.fromkeys(hits)), 4) or "not visible in the monitored tables"})
    return pd.DataFrame(rows)


def grouped_nulls(nr: pd.DataFrame) -> pd.DataFrame:
    """Columns that move together (same reference / current null share, same start day) are listed once."""
    d = nr.assign(_r=nr["ref_value"].round(3), _c=nr["cur_value"].round(3), _f=nr["first_day"].map(_day),
                  _e=nr["explained_by"].map(lambda v: v if isinstance(v, str) else ""))
    rows = []
    for (t, r, c, f, ev), g in d.groupby(["table_name", "_r", "_c", "_f", "_e"], sort=False):
        g = g.sort_values("column_name")
        rows.append({"table": t, "columns": _short(list(g["column_name"]), 6) if len(g) > 1 else g["column_name"].iloc[0],
                     "n": len(g), "reference": f"{r:.1%}", "current": f"{c:.1%}", "_chg": c - r,
                     "change (pp)": f"{(c - r) * 100:+.1f}", "status": "alert" if (g["status"] == "alert").any() else "watch",
                     "shift starts": f, "candidate events": ev})
    out = pd.DataFrame(rows)
    return out.sort_values("_chg", key=abs, ascending=False).drop(columns="_chg") if len(out) else out


def render(df: pd.DataFrame, meta: dict) -> str:
    cur, ref = meta["daily_cur"], meta["daily_ref"]
    flagged = df[df["status"] != "ok"]
    n_alert = int((df["status"] == "alert").sum())
    out = ["# Drift and anomaly report", "",
           f"Generated by `uv run python -m dq.drift` from the silver Parquet. Snapshot **{cur[1]}** (the business date, never the wall clock). "
           f"Daily tables compare **{cur[0]}..{cur[1]}** with **{ref[0]}..{ref[1]}**; `account_monthly_snapshot` compares the latest quarter-end "
           "with the previous one, and `card_accounts` (one row per account) compares origination vintages, last 3 months vs the 3 before. "
           "`collections_cases`, `promises_to_pay` and `card_accounts` are cohort tables, so only their intake attributes are monitored "
           "(outcome and time-since-open columns are empty by design for young cohorts). "
           "Register: `data/dq/drift.parquet`, one row per check.", "",
           f"**{len(df):,} checks, {len(flagged):,} flagged ({n_alert} alerts).** "
           "Thresholds: PSI watch 0.10 / alert 0.25; null share change watch 1 pp / alert 5 pp; rows per day watch 20% / alert 50%; "
           f"anomaly = robust |z| >= {Z_MIN:g} and a deviation of at least {REL_MIN:.0%} from the expected value.", ""]

    ep_all = df[df["check_type"] == "anomaly_episode"]
    cal = ep_all["explanation_scope"].fillna("") == "calendar"
    none = ep_all["explained_by"].isna()
    sch_all = df[df["check_type"] == "schema"]
    ps_all = df[df["check_type"] == "psi"]
    out += ["Summary:", "",
            f"- {len(ep_all)} anomaly episodes: {int((~cal & ~none).sum())} with a candidate ops event, {int(cal.sum())} on stat holidays, "
            f"{int(none.sum())} with no candidate event.",
            f"- {len(sch_all)} columns appeared or disappeared between the periods: "
            + (", ".join(f"`{r.table_name}.{r.column_name}`" for r in sch_all.itertuples()) or "none") + ".",
            f"- {int((ps_all['status'] == 'alert').sum())} PSI alerts and {int((ps_all['status'] == 'watch').sum())} watches in {len(ps_all)} columns; "
            f"{int(((df['check_type'] == 'null_rate') & (df['status'] != 'ok')).sum())} columns with a null-share shift of 1 pp or more.", ""]
    out += ["## 1. Known events", "",
            "Each operational event from `ops_events` and the signals the monitor raised in its window: schema drift in a table "
            f"the event lists, and anomaly episodes that start between the event's start - 1 day and its end + {EVENT_LAG_DAYS} days "
            "(see section 2 for how an episode is matched to an event).", "",
            md_table(event_coverage(df, meta["events"])), ""]

    out += ["## 2. Anomaly episodes (daily metrics)", "",
            "Daily counts are compared with the median of the same weekday over the previous 4 weeks, so growth and the weekly cycle are not flagged. "
            "Rates use a binomial z-score whose variance is inflated by the reference period's over-dispersion. `7d` is a trailing 7-day window. "
            "Flagged days are merged into episodes. `candidate events` are the ops events whose causal window contains the episode's first day "
            "(acute incidents before long-running ones, tables the event lists before others, then the closest in time; `listed` = the event names this "
            "table, `time_only` = matched on timing alone), plus stat holidays (`calendar`, shown as `watch`). Only a candidate, not a diagnosis.", ""]
    ep = df[df["check_type"] == "anomaly_episode"].sort_values(["table_name", "first_day", "metric"])
    if len(ep):
        out.append(md_table(pd.DataFrame({
            "table": ep["table_name"], "metric": ep["metric"], "win": ep["window"],
            "first": ep["first_day"].astype(str), "last": ep["last_day"].astype(str),
            "expected": ep["ref_value"].map(_fmt), "actual (mean)": ep["cur_value"].map(_fmt),
            "change": ep["rel_change"].map(lambda v: _fmt(v, "rel")), "peak |z|": ep["score"].map(lambda v: f"{v:.1f}"),
            "candidate events": ep["explained_by"].fillna("**none**"), "scope": ep["explanation_scope"].fillna(""),
        })))
    else:
        out.append("No anomaly episodes.")
    out.append("")
    part: dict = {}
    for t, i in meta["tables"].items():
        for m, d in (i.get("partial_day") or {}).items():
            part.setdefault((t, d), []).append(m)
    if part:
        out += ["The snapshot day was left out of the daily checks where it holds less than half the usual volume (the extract is cut mid-day): "
                + ", ".join(f"`{t}` {d} ({len(ms)} metric{'s' if len(ms) > 1 else ''})" for (t, d), ms in part.items()) + ".", ""]

    out += ["## 3. Row counts and schema drift", "",
            md_table(pd.DataFrame([
                {"table": r.table_name, "reference per day": _fmt(r.ref_value), "current per day": _fmt(r.cur_value),
                 "change": _fmt(r.rel_change, "rel"), "status": r.status, "note": r.note or ""}
                for r in df[df["check_type"] == "row_count"].itertuples()])), "",
            "Columns that appear or disappear between the periods:", ""]
    sch = df[df["check_type"] == "schema"]
    out.append(md_table(pd.DataFrame({
        "table": sch["table_name"], "column": sch["column_name"], "what": sch["metric"],
        "reference non-null": sch["ref_value"].map(lambda v: _fmt(v, "pct")), "current non-null": sch["cur_value"].map(lambda v: _fmt(v, "pct")),
        "note": sch["note"]})) if len(sch) else "None.")
    out.append("")

    nr = df[(df["check_type"] == "null_rate") & (df["status"] != "ok")]
    out += ["## 4. Null-rate shifts", "",
            "Columns whose null share moved by at least 1 pp; columns that move together (for example the `sms_*` fields, which are empty "
            "for every non-SMS contact) are listed once. `shift starts` is the first day of a run beyond 3 pp (or 4 sd) of the reference level.", ""]
    out.append(md_table(grouped_nulls(nr)) if len(nr) else "None.")
    out.append("")

    ps = df[df["check_type"] == "psi"].sort_values("score", ascending=False)
    out += ["## 5. Distribution drift (PSI)", "",
            f"{int((ps['status'] == 'alert').sum())} alerts and {int((ps['status'] == 'watch').sum())} watches out of {len(ps)} columns. "
            "Top 25 by PSI:", ""]
    top = ps.head(25)
    out.append(md_table(pd.DataFrame({
        "table": top["table_name"], "column": top["column_name"], "PSI": top["score"].map(lambda v: f"{v:.3f}"),
        "status": top["status"], "detail": top["note"].fillna("")})) if len(top) else "None.")
    out += ["", "## 6. Reading the results", "",
            "- Contact volume has grown steadily since March (weekly totals are roughly 10 times higher), so the row-count alert on `contact_history` "
            "is a capacity signal, not a data fault. The daily checks use a trend-aware baseline for that reason.",
            "- Episodes with no candidate event, and the weekend peaks on the last days before the snapshot (26-27 Sep), are the ones to look at first: "
            "no ops event explains them, so they are either real activity or a feed problem.",
            "- A drift alert is a prompt to investigate, not a verdict. Nothing here changes a decision automatically.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", default=None, help="comma-separated subset of tables")
    ap.add_argument("--no-report", action="store_true", help="skip docs/drift_report.md")
    ap.add_argument("--snapshot", default=SNAPSHOT_DATE.isoformat(), help="current period end (default: the business date)")
    a = ap.parse_args()
    run([t for t in a.tables.split(",")] if a.tables else None, date.fromisoformat(a.snapshot), not a.no_report)


if __name__ == "__main__":
    main()
