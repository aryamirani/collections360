"""Contact timing learned from the data (not hard-coded): right-party-contact (RPC) rate of outbound calls by the
customer's TRUE local hour, weekdays vs weekends, over the 180 days before as_of (point in time).

The true local hour is gold `contact_events.contact_ts_local_corrected` (contact_ts_utc in customer_time_zone, one
definition shared with Layer 3): `contact_ts_local` is in the bank-HQ zone in ~1% of rows (a known source bug), so
it is never used here. LM coded on an answered call is ambiguous (outcome_inconsistency) and left out of the rates.

    rates = rpc_by_hour()                                  # {"weekday": {17: (0.645, 64335), ...}, "weekend": {...}}
    best_slot(rates, day, "09:00", "21:00")                # ("17:00", "19:00", 0.648)

Cached per as_of in data/decisions/rpc_by_hour_<as_of>.parquet (Layer 4's own data dir, gitignored). Returns {}
when contact_events is not built (CI); callers then fall back to the customer's preferred window.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from api.schemas import AS_OF_DATE
from decisioning.context import data_dir, paths

LOOKBACK_DAYS = 180
MIN_N = 500  # ignore hours with too few calls (e.g. the odd 05:00 or 22:00 attempt)


def _cache_path(as_of: date):
    return data_dir() / "decisions" / f"rpc_by_hour_{as_of.isoformat()}.parquet"


def _q(p) -> str:
    return "'" + p.as_posix().replace("'", "''") + "'"


@lru_cache(maxsize=4)
def rpc_by_hour(as_of: date = AS_OF_DATE) -> dict[str, dict[int, tuple[float, int]]]:
    import duckdb

    cache = _cache_path(as_of)
    src = paths()["contact_events"]
    if not cache.exists() and not src.exists():
        return {}
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=4; SET enable_progress_bar=false; SET TimeZone='UTC'")
    try:
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            con.execute(f"""
                COPY (
                  WITH x AS (
                    SELECT contact_ts_local_corrected AS ts_local, rpc_flag
                    FROM read_parquet({_q(src)})
                    WHERE direction = 'outbound' AND channel = 'call' AND customer_time_zone IS NOT NULL
                      AND outcome_inconsistency IS DISTINCT FROM 'left_message_but_answered'
                      AND contact_ts_utc < ?::DATE AND contact_ts_utc >= ?::DATE - INTERVAL {LOOKBACK_DAYS} DAY)
                  SELECT CASE WHEN dayofweek(ts_local) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type,
                         hour(ts_local) AS hour, avg(rpc_flag::INT) AS rpc_rate, count(*) AS n
                  FROM x GROUP BY ALL
                ) TO {_q(cache)} (FORMAT PARQUET)""", [as_of, as_of])
        rows = con.execute(f"SELECT day_type, hour, rpc_rate, n FROM read_parquet({_q(cache)})").fetchall()
    finally:
        con.close()
    out: dict[str, dict[int, tuple[float, int]]] = {"weekday": {}, "weekend": {}}
    for day_type, hour, rate, n in rows:
        if n >= MIN_N and rate is not None:
            out.setdefault(day_type, {})[int(hour)] = (float(rate), int(n))
    return out


def day_type(d: date) -> str:
    return "weekend" if d.weekday() >= 5 else "weekday"


def _hours(start: str, end: str) -> list[int]:
    """Whole hours h with [h:00, h+1:00) inside [start, end)."""
    sh, sm = (int(x) for x in start.split(":"))
    eh = int(end.split(":")[0])
    first = sh if sm == 0 else sh + 1
    return list(range(first, eh))


def window_rate(rates: dict, d: date, start: str, end: str) -> float | None:
    table = rates.get(day_type(d)) or {}
    pts = [table[h] for h in _hours(start, end) if h in table]
    if not pts:
        return None
    return sum(r * n for r, n in pts) / sum(n for _, n in pts)


def best_slot(rates: dict, d: date, start: str, end: str, width_h: int = 2) -> tuple[str, str, float] | None:
    """Contiguous `width_h`-hour block inside [start, end) with the highest RPC rate."""
    table = rates.get(day_type(d)) or {}
    hours = _hours(start, end)
    best = None
    for i in range(len(hours) - width_h + 1):
        block = hours[i:i + width_h]
        if block[-1] - block[0] != width_h - 1 or any(h not in table for h in block):
            continue
        r = sum(table[h][0] * table[h][1] for h in block) / sum(table[h][1] for h in block)
        if best is None or r > best[2]:
            best = (f"{block[0]:02d}:00", f"{block[-1] + 1:02d}:00", r)
    return best


def worst_slot(rates: dict, d: date, start: str = "07:00", end: str = "21:00", width_h: int = 2):
    table = rates.get(day_type(d)) or {}
    hours = _hours(start, end)
    worst = None
    for i in range(len(hours) - width_h + 1):
        block = hours[i:i + width_h]
        if any(h not in table for h in block):
            continue
        r = sum(table[h][0] * table[h][1] for h in block) / sum(table[h][1] for h in block)
        if worst is None or r < worst[2]:
            worst = (f"{block[0]:02d}:00", f"{block[-1] + 1:02d}:00", r)
    return worst
