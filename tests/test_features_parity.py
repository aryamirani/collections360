"""Layer 3 parity: one definition for training and live scoring.

* online == offline: a sample of open cases is recomputed through the offline path (`features.offline.compute_for`,
  as_of = 2026-09-28) and must equal what the online store (`data/features/online.sqlite`) serves.
* training set reproducible: a sample of training rows is recomputed at their own as_of (case open) and must equal
  the stored training set.
* online lookups are fast (< 50 ms).

Skipped when the built feature store / Layer 1 data is absent (CI has no data).
"""

from __future__ import annotations

import math
import time

import pytest

from features import config

if not (config.data_available() and config.ONLINE_DB.exists() and config.TRAINING_SET.exists()):
    pytest.skip("feature store not built (run `make features`)", allow_module_level=True)

from features import definitions as d  # noqa: E402
from features.offline import compute_for, load_training_set  # noqa: E402
from features.online import get_online_features, online_case_ids, online_meta  # noqa: E402

N_SAMPLE = 200


def _same(a, b) -> bool:
    a_null = a is None or (isinstance(a, float) and math.isnan(a))
    b_null = b is None or (isinstance(b, float) and math.isnan(b))
    if a_null or b_null:
        return a_null and b_null
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def _sample(ids: list[str], n: int) -> list[str]:
    step = max(1, len(ids) // n)
    return ids[::step][:n]


def test_online_equals_offline_recompute():
    ids = _sample(online_case_ids(), N_SAMPLE)
    off = compute_for(ids, as_of=config.SNAPSHOT_DATE).set_index("case_id")
    assert len(off) == len(ids)
    mismatches = []
    for cid in ids:
        on = get_online_features(cid)
        assert on and on["as_of_date"] == config.SNAPSHOT_DATE.isoformat()
        for name in d.feature_names():
            if not _same(on[name], off.at[cid, name]):
                mismatches.append((cid, name, on[name], off.at[cid, name]))
    assert not mismatches, f"{len(mismatches)} online/offline mismatches, e.g. {mismatches[:5]}"


def test_training_rows_reproduce_at_their_own_as_of():
    df = load_training_set(columns=["case_id", "as_of_date"] + d.feature_names())
    sample = df.iloc[:: max(1, len(df) // 100)].head(100).set_index("case_id")
    again = compute_for(sample.index.tolist(), as_of=None).set_index("case_id")
    bad = [(cid, n) for cid in sample.index for n in d.feature_names()
           if not _same(sample.at[cid, n], again.at[cid, n])]
    assert not bad, f"{len(bad)} training-set mismatches, e.g. {bad[:5]}"


def test_online_lookup_latency_and_snapshot_id():
    ids = _sample(online_case_ids(), 500)
    get_online_features(ids[0])  # open the connection
    t0 = time.perf_counter()
    for cid in ids:
        get_online_features(cid)
    per_call_ms = (time.perf_counter() - t0) * 1000 / len(ids)
    assert per_call_ms < 50, per_call_ms
    meta = online_meta()
    assert meta["as_of_date"] == config.SNAPSHOT_DATE.isoformat()
    assert get_online_features(ids[0])["feature_snapshot_id"] == meta["feature_snapshot_id"]
    assert get_online_features("CS-DOES-NOT-EXIST") == {}
