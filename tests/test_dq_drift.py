"""Drift monitor (dq/drift.py): PSI, daily anomaly statistics, event matching, and the known events on the real data.

The statistics tests run on synthetic series (no data needed). The last test runs the monitor on silver contact_history
and skips when the Parquet is absent.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from dq import drift
from ingest.common import SILVER

# ---------------------------------------------------------------------------------------------------- PSI


def test_psi_identical_distributions_is_zero():
    assert drift.psi([10, 20, 30], [10, 20, 30]) == pytest.approx(0.0, abs=1e-12)
    assert drift.psi([1, 2, 3], [100, 200, 300]) == pytest.approx(0.0, abs=1e-12)  # counts are normalised


def test_psi_known_value():
    # (0.7 - 0.5) ln(0.7 / 0.5) + (0.3 - 0.5) ln(0.3 / 0.5)
    expected = 0.2 * math.log(1.4) + (-0.2) * math.log(0.6)
    assert drift.psi([0.5, 0.5], [0.7, 0.3]) == pytest.approx(expected, rel=1e-9)
    assert drift.psi([50, 50], [70, 30]) == pytest.approx(expected, rel=1e-9)


def test_psi_is_symmetric_and_non_negative():
    a, b = [5, 30, 40, 25], [20, 20, 20, 40]
    assert drift.psi(a, b) == pytest.approx(drift.psi(b, a))
    assert drift.psi(a, b) > 0


def test_psi_empty_bin_is_finite_and_large():
    v = drift.psi([50, 50, 0], [50, 0, 50])
    assert math.isfinite(v) and v > 1.0  # a category that vanished / appeared is a big shift


def test_psi_empty_side_is_nan_and_shape_mismatch_raises():
    assert math.isnan(drift.psi([0, 0], [1, 1]))
    with pytest.raises(ValueError):
        drift.psi([1, 2], [1, 2, 3])


def test_psi_thresholds():
    assert drift.psi_status(0.05) == "ok"
    assert drift.psi_status(0.10) == "watch"
    assert drift.psi_status(0.2499) == "watch"
    assert drift.psi_status(0.25) == "alert"
    assert drift.psi_status(float("nan")) == "ok"


# ---------------------------------------------------------------------------------------------------- daily statistics

DAYS = pd.date_range("2026-04-01", "2026-09-27", freq="D")
REF = (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-08-31"))
CUR = (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-27"))
WEEK = np.array([1.0, 1.0, 1.1, 1.1, 1.8, 0.9, 0.4])  # Mon..Sun: Friday peak, quiet Sunday


def volume(seed: int = 0, growth: float = 0.004) -> pd.Series:
    """Weekly cycle + steady growth + 3% noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(DAYS))
    base = 5000 * np.exp(growth * t) * WEEK[DAYS.dayofweek]
    return pd.Series(base * rng.normal(1.0, 0.03, len(DAYS)), index=DAYS)


def test_count_anomalies_ignore_weekly_cycle_and_growth():
    a = drift.count_anomalies(volume(), REF, CUR)
    assert not a["flag"].any()


def test_count_anomalies_flag_a_drop_and_a_spike():
    s = volume()
    s["2026-09-10"] *= 0.4   # outage
    s["2026-09-20"] *= 2.5   # surge
    a = drift.count_anomalies(s, REF, CUR)
    assert list(a.index[a["flag"]]) == [pd.Timestamp("2026-09-10"), pd.Timestamp("2026-09-20")]
    assert a.loc["2026-09-10", "rel"] < -0.4 and a.loc["2026-09-20", "rel"] > 1.0


def test_count_anomalies_need_a_real_deviation_not_just_a_high_z():
    s = volume(seed=3)
    s["2026-09-12"] *= 0.9   # -10% is below the 25% effect-size floor even if z is large
    a = drift.count_anomalies(s, REF, CUR)
    assert not a.loc["2026-09-12", "flag"]


def test_rate_anomalies_flag_a_spike_and_ignore_noise():
    rng = np.random.default_rng(1)
    den = pd.Series(rng.integers(8000, 12000, len(DAYS)).astype(float), index=DAYS)
    num = pd.Series(rng.binomial(den.astype(int), 0.005).astype(float), index=DAYS)
    clean = drift.rate_anomalies(num, den, REF, CUR)
    assert not clean["flag"].any()
    num2 = num.copy()
    num2["2026-09-15":"2026-09-27"] = rng.binomial(den["2026-09-15":"2026-09-27"].astype(int), 0.0085)
    daily = drift.rate_anomalies(num2, den, REF, CUR)
    weekly = drift.rate_anomalies(num2, den, REF, CUR, window=7)
    assert daily["flag"].sum() >= 10 and weekly["flag"].sum() >= 7
    assert (weekly.loc[weekly["flag"], "rel"] > 0.25).all()


def test_rate_anomalies_overdispersed_reference_does_not_flag_normal_days():
    # a rate that swings 30% by weekday in the reference must not alert on a similar swing in the current period
    rng = np.random.default_rng(2)
    den = pd.Series(10000.0, index=DAYS)
    p = pd.Series(0.05 * (1 + 0.3 * np.sin(2 * np.pi * DAYS.dayofweek / 7)), index=DAYS)
    num = pd.Series(rng.binomial(10000, p.to_numpy()).astype(float), index=DAYS)
    assert not drift.rate_anomalies(num, den, REF, CUR)["flag"].any()


def test_episodes_merge_adjacent_and_bridge_one_day_gaps():
    idx = pd.date_range("2026-09-01", periods=12)
    f = pd.Series(False, index=idx)
    f.iloc[[1, 2, 4, 9]] = True   # 2..3 flagged, a one-day gap, then 5; a separate day 10
    eps = drift.episodes(f)
    assert eps == [(idx[1], idx[4]), (idx[9], idx[9])]
    assert drift.episodes(f, max_gap=0) == [(idx[1], idx[2]), (idx[4], idx[4]), (idx[9], idx[9])]


def test_change_start_finds_first_sustained_day():
    idx = pd.date_range("2026-09-01", periods=10)
    s = pd.Series([0.0] * 6 + [0.5, 0.6, 0.6, 0.5], index=idx)
    assert drift.change_start(s, 0.0, 0.0) == idx[6]
    one_day_blip = pd.Series([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], index=idx[:6])
    assert drift.change_start(one_day_blip, 0.0, 0.0) is None
    assert drift.change_start(pd.Series([0.0, 0.0, 0.0, 0.5], index=idx[:4]), 0.0, 0.0) == idx[3]  # run reaching the end


# ---------------------------------------------------------------------------------------------------- event matching

EVENTS = [
    {"id": "INC-0914", "start": date(2026, 9, 14), "end": date(2026, 9, 14), "tables": ["contact_history", "collections_cases"]},
    {"id": "INC-0923", "start": date(2026, 9, 23), "end": date(2026, 9, 24), "tables": ["contact_history"]},
    {"id": "REL-0926", "start": date(2026, 9, 26), "end": date(2026, 9, 26), "tables": ["contact_history"]},
    {"id": "ECO-0715", "start": date(2026, 7, 15), "end": date(2026, 9, 28), "tables": ["collections_cases"]},
]


def test_match_picks_the_closest_acute_event():
    assert drift.match_events("contact_history", date(2026, 9, 23), date(2026, 9, 24), EVENTS) == (["INC-0923"], "listed")
    assert drift.match_events("contact_history", date(2026, 9, 26), date(2026, 9, 27), EVENTS) == (["REL-0926"], "listed")
    assert drift.match_events("contact_history", date(2026, 9, 20), date(2026, 9, 20), EVENTS) == (["INC-0914"], "listed")


def test_match_is_causal_an_event_cannot_explain_an_earlier_anomaly():
    ids, _ = drift.match_events("contact_history", date(2026, 9, 20), date(2026, 9, 27), EVENTS)
    assert ids == ["INC-0914"]  # INC-0923 / REL-0926 start after the episode does


def test_match_unlisted_table_needs_an_acute_event_and_long_events_come_last():
    assert drift.match_events("transactions", date(2026, 9, 15), date(2026, 9, 15), EVENTS) == (["INC-0914"], "time_only")
    assert drift.match_events("transactions", date(2026, 8, 1), date(2026, 8, 1), EVENTS) == ([], "")
    assert drift.match_events("collections_cases", date(2026, 8, 1), date(2026, 8, 1), EVENTS) == (["ECO-0715"], "listed")


def test_match_beyond_the_lag_window_finds_nothing_acute():
    assert drift.match_events("contact_history", date(2026, 10, 20), date(2026, 10, 20), EVENTS[:3]) == ([], "")


def test_stat_holiday_explains_on_its_own():
    assert drift.match_events("contact_history", date(2026, 9, 7), date(2026, 9, 7), EVENTS) == (["holiday:Labour Day"], "calendar")


# ---------------------------------------------------------------------------------------------------- real data


@pytest.mark.skipif(not (SILVER / "contact_history.parquet").exists(), reason="silver contact_history not built")
def test_known_events_are_flagged_on_contact_history(tmp_path):
    df = drift.run(["contact_history"], report=False, verbose=False, out_parquet=tmp_path / "drift.parquet")
    assert (tmp_path / "drift.parquet").exists() and set(drift.COLUMNS) <= set(df.columns)
    ep = df[df["check_type"] == "anomaly_episode"]

    def hit(event, metric=None, direction=None):
        rows = ep[ep["explained_by"].fillna("").str.split(",").map(lambda ids: event in ids)]
        if metric:
            rows = rows[rows["metric"] == metric]
        if direction == "down":
            rows = rows[rows["rel_change"] < 0]
        if direction == "up":
            rows = rows[rows["rel_change"] > 0]
        return rows

    # INC-0923: outbound dialer degraded, call volume down about half on 23-24 Sep
    calls = hit("INC-0923", "call contacts", "down")
    assert len(calls) == 1 and calls.iloc[0]["first_day"] == date(2026, 9, 23) and calls.iloc[0]["rel_change"] < -0.4
    # INC-0914: disputes (and complaints) rise after the app outage
    assert len(hit("INC-0914", "dispute rate", "up")) >= 1
    # REL-0926: channel_v2 appears on 26 Sep (schema drift) and channel_src starts to go null the same day
    sch = df[(df["check_type"] == "schema") & (df["column_name"] == "channel_v2")]
    assert len(sch) == 1 and sch.iloc[0]["first_day"] == date(2026, 9, 26) and "REL-0926" in sch.iloc[0]["explained_by"]
    nulls = df[(df["check_type"] == "null_rate") & (df["column_name"] == "channel_src")]
    assert len(nulls) == 1 and nulls.iloc[0]["first_day"] == date(2026, 9, 26)
    # Labour Day is a calendar effect, not an incident
    lab = ep[(ep["first_day"] == date(2026, 9, 7)) & (ep["metric"] == "contacts")]
    assert len(lab) == 1 and lab.iloc[0]["explained_by"] == "holiday:Labour Day" and lab.iloc[0]["status"] == "watch"
    # the cut-off snapshot day must not read as a collapse
    assert not ((df["check_type"] == "anomaly_day") & (df["last_day"] == date(2026, 9, 28))).any()
