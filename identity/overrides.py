"""Steward decisions -> identity overrides ("steward decisions become labels").

The app / API (api/services.py::record_steward_decision) appends data-steward decisions to
data/identity/steward_decisions.parquet. Every clustering run (identity.cluster, or the fast path
`python -m identity.apply_steward`) applies them on top of the automatic clusters, touching only the components a
decision acts on (golden ids of every other cluster stay exactly as they were):

  same_person       -> forced link, rule `steward_confirmed` (p = 1.0), never cut. If it merges two CRM records with
                       different national ids, the weakest probabilistic edges between them are cut (queued as
                       national_id_conflict); if only forced / exact links hold them, the conflict is left in place,
                       flagged in golden_summary and counted in `steward_pairs_conflicting`.
  different_people  -> must-not-link: the direct edge is dropped, and while the two records are still joined through
                       other edges the weakest non-forced edge on the shortest path is cut. If only steward-confirmed
                       links join them the two decisions contradict each other: the approvals win and the pair gets
                       outcome `conflict`.
  unsure            -> no effect; the pair stays in the steward queue with status `unsure`.

Decided pairs (same_person / different_people) leave the steward queue. Decisions are matched by the pair of
record ids (not by steward_item_id), so they survive queue rebuilds. A sample run reads
data/identity/_sample_<N>/steward_decisions.parquet if present, else the full-data file (rows whose records are not in
the sample get outcome `out_of_scope`). Env ID_STEWARD_DECISIONS points to another file.

steward_labels.parquet (<out>/) is the derived label table for evaluation: one row per decided pair with a 0/1 label,
the reviewer, the model probability and reason at queue time, and what the decision did (`outcome`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from identity.config import out_dir, q

DECISION_FILE = "steward_decisions.parquet"
LABEL_FILE = "steward_labels.parquet"
VALID = ("same_person", "different_people", "unsure")
SCHEMA = {
    "steward_item_id": "object", "decision": "object", "reviewer": "object", "note": "object",
    "record_id_l": "object", "record_id_r": "object", "golden_l": "object", "golden_r": "object",
    "match_probability": "float64", "reason": "object", "decided_at_utc": "datetime64[ns, UTC]",
}


def decisions_path(sample: int | None = None) -> Path | None:
    """Env ID_STEWARD_DECISIONS (a parquet path) wins, else <sample dir>, else data/identity/."""
    env = os.environ.get("ID_STEWARD_DECISIONS")
    if env:
        return Path(env) if Path(env).exists() else None
    for d in ([out_dir(sample)] if sample else []) + [out_dir()]:
        if (d / DECISION_FILE).exists():
            return d / DECISION_FILE
    return None


def load_decisions(sample: int | None = None, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Latest valid decision per record pair, with `pair_a` <= `pair_b` (sorted record ids). Empty frame if none.

    `df` replaces the decisions file (tests). Invalid decisions and self-pairs are ignored.
    """
    if df is None:
        p = decisions_path(sample)
        df = pd.read_parquet(p) if p else pd.DataFrame()
    df = df.copy()
    for c, dt in SCHEMA.items():
        if c not in df.columns:
            df[c] = pd.Series(dtype=dt)
    df = df[list(SCHEMA)].copy()
    df["decided_at_utc"] = pd.to_datetime(df["decided_at_utc"], utc=True)
    df = df[df["decision"].isin(VALID) & df["record_id_l"].notna() & df["record_id_r"].notna()
            & (df["record_id_l"] != df["record_id_r"])]
    swap = df["record_id_l"] > df["record_id_r"]
    df["pair_a"] = np.where(swap, df["record_id_r"], df["record_id_l"])
    df["pair_b"] = np.where(swap, df["record_id_l"], df["record_id_r"])
    df = df.sort_values("decided_at_utc", kind="stable").drop_duplicates(["pair_a", "pair_b"], keep="last")
    return df.reset_index(drop=True)


def register(con, sample: int | None = None, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Create the DuckDB table `steward_dec` (needs table `rec` from cluster.load_graph).

    One row per decided pair; idx_a < idx_b are the record indexes in `rec` (NULL when a record is outside this run).
    `df` (already normalised by load_decisions) overrides the file, for tests.
    """
    df = load_decisions(sample) if df is None else df
    con.register("sd_raw", df)
    con.execute(
        """CREATE OR REPLACE TABLE steward_dec AS
           SELECT d.steward_item_id::VARCHAR AS steward_item_id, d.decision::VARCHAR AS decision,
                  d.reviewer::VARCHAR AS reviewer, d.note::VARCHAR AS note,
                  d.record_id_l::VARCHAR AS record_id_l, d.record_id_r::VARCHAR AS record_id_r,
                  d.golden_l::VARCHAR AS golden_l, d.golden_r::VARCHAR AS golden_r,
                  d.match_probability::DOUBLE AS match_probability, d.reason::VARCHAR AS reason,
                  d.decided_at_utc::TIMESTAMPTZ AS decided_at_utc,
                  d.pair_a::VARCHAR AS pair_a, d.pair_b::VARCHAR AS pair_b,
                  CASE WHEN l.idx IS NULL OR r.idx IS NULL THEN NULL ELSE least(l.idx, r.idx) END::BIGINT AS idx_a,
                  CASE WHEN l.idx IS NULL OR r.idx IS NULL THEN NULL ELSE greatest(l.idx, r.idx) END::BIGINT AS idx_b
           FROM sd_raw d LEFT JOIN rec l ON l.record_id = d.pair_a LEFT JOIN rec r ON r.record_id = d.pair_b"""
    )
    con.unregister("sd_raw")
    return df


def cannot_pairs(con) -> np.ndarray:
    """(k, 2) int array of must-not-link record index pairs (idx_a < idx_b)."""
    a = con.execute(
        "SELECT idx_a, idx_b FROM steward_dec WHERE decision = 'different_people' AND idx_a IS NOT NULL ORDER BY 1, 2"
    ).fetchnumpy()
    return np.column_stack([a["idx_a"], a["idx_b"]]).astype("int64") if len(a["idx_a"]) else np.empty((0, 2), "int64")


def weakest_edge_on_path(src: np.ndarray, dst: np.ndarray, prob: np.ndarray, protected: np.ndarray,
                         keep: np.ndarray, lab: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    """Node pair (u, v) of the weakest unprotected edge on the shortest kept path a -> b (None if all are protected).

    `lab` are the current component labels (only the component of `a` is searched, so this stays cheap on the
    full 3M-record graph). Weakest = lowest match probability; exact links count as 1.0. `protected` edges
    (steward-confirmed links, and for national-id conflicts also the exact links) are never cut.
    """
    from collections import deque

    idx = np.flatnonzero(keep & (lab[src] == lab[a]))
    adj: dict[int, list[tuple[int, int]]] = {}
    for k in idx:
        u, v = int(src[k]), int(dst[k])
        adj.setdefault(u, []).append((v, int(k)))
        adj.setdefault(v, []).append((u, int(k)))
    prev: dict[int, tuple[int, int]] = {a: (-1, -1)}
    dq = deque([a])
    while dq and b not in prev:
        u = dq.popleft()
        for v, k in adj.get(u, ()):
            if v not in prev:
                prev[v] = (u, k)
                dq.append(v)
    if b not in prev:
        return None
    best, node = None, b
    while node != a:
        u, k = prev[node]
        if not protected[k] and (best is None or prob[k] < prob[best[2]]):
            best = (u, node, k)
        node = u
    return None if best is None else (best[0], best[1])


def write_labels(con, out: Path, applied_at: str) -> dict:
    """steward_labels.parquet from `steward_dec` and the final crosswalk table `xw`; returns summary counts."""
    con.execute(
        f"""COPY (
            SELECT d.steward_item_id, d.record_id_l, d.record_id_r, d.decision,
                   CASE d.decision WHEN 'same_person' THEN 1 WHEN 'different_people' THEN 0 END AS label,
                   d.reviewer, d.note, d.reason, d.match_probability, d.decided_at_utc,
                   gl.golden_customer_id AS golden_l, gr.golden_customer_id AS golden_r,
                   CASE WHEN d.idx_a IS NULL THEN 'out_of_scope'
                        WHEN d.decision = 'unsure' THEN 'deferred'
                        WHEN d.decision = 'same_person' THEN CASE WHEN gl.golden_customer_id = gr.golden_customer_id THEN 'linked' ELSE 'conflict' END
                        ELSE CASE WHEN gl.golden_customer_id <> gr.golden_customer_id THEN 'separated' ELSE 'conflict' END
                   END AS outcome,
                   TIMESTAMPTZ '{applied_at}' AS applied_at
            FROM steward_dec d
            LEFT JOIN xw gl ON gl.record_id = d.record_id_l LEFT JOIN xw gr ON gr.record_id = d.record_id_r
            ORDER BY d.decided_at_utc, d.steward_item_id) TO {q(out / LABEL_FILE)} (FORMAT parquet)"""
    )
    return summary(out)


def summary(out: Path) -> dict:
    """Counts for eval.json from <out>/steward_labels.parquet."""
    p = out / LABEL_FILE
    if not p.exists():
        return {"n_decisions": 0}
    df = pd.read_parquet(p)
    by_reason: dict[str, dict[str, int]] = {}
    for (reason, dec), n in df.groupby([df["reason"].fillna("unknown"), "decision"]).size().items():
        by_reason.setdefault(reason, {})[dec] = int(n)
    return {
        "n_decisions": len(df),
        "by_decision": {k: int(v) for k, v in df["decision"].value_counts().items()},
        "outcomes": {k: int(v) for k, v in df["outcome"].value_counts().items()},
        "by_reason": by_reason,
        "labels_file": str(p.name),
    }
