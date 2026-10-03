"""Step 4: clusters, golden ids, steward queue, crosswalk.

Edges = exact links (decision 'link', p = 1.0) + Splink pairs with p >= auto_link that pass the guards.
  Guards (config.yaml): given-name conflict (gamma_given = 0), DOB conflict (different / same year only),
  known relationship (joint holder / co-borrower pair).
Connected components -> clusters. A cluster holding two CRM records with different national_id_hash is split:
its probabilistic edges are dropped (to the steward queue, reason national_id_conflict) and components recomputed.
golden_customer_id = 'GC-' + md5(anchor record_id)[:12], anchor = oldest record (first_seen_date, then CRM first),
so the id is stable while the anchor stays in the cluster.

Outputs (<out>/): identity_crosswalk, golden_summary, steward_queue, link_log, account_crosswalk (.parquet)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from identity.config import connect, out_dir, q, settings
from identity.splink_model import LEVELS

SYS_RANK = {"crm": 0, "core": 1, "cards": 2, "lending": 3, "collections": 4}


def components(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    if len(src) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def load_graph(con, sample: int | None):
    """Registers tables: rec (record_id -> idx), edges_all (every candidate edge with its gating decision)."""
    base, out = out_dir(), out_dir(sample)
    filt = (
        f"WHERE record_id IN (SELECT record_id FROM read_parquet({q(out / 'sample_records.parquet')}))" if sample else ""
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE rec AS
            SELECT (row_number() OVER (ORDER BY record_id)) - 1 AS idx, * FROM read_parquet({q(base / 'party_records.parquet')}) {filt}"""
    )
    g = settings()["guards"]
    given_guard = "gamma_given = 0" if g["given_name_conflict"] else "false"
    dob_guard = "gamma_dob IN (0, 1)" if g["dob_conflict"] else "false"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE edges_all AS
        WITH rel AS (SELECT record_id_l a, record_id_r b FROM read_parquet({q(base / 'relationships.parquet')})),
        sp AS (
            SELECT m.record_id_l, m.record_id_r, m.match_probability AS prob, 'splink' AS rule, {', '.join(f'gamma_{c}' for c in LEVELS)},
                   CASE WHEN {given_guard} THEN 'guard:given_name_conflict'
                        WHEN {dob_guard} THEN 'guard:dob_conflict'
                        WHEN EXISTS (SELECT 1 FROM rel WHERE (a = m.record_id_l AND b = m.record_id_r)
                                                          OR (a = m.record_id_r AND b = m.record_id_l))
                             THEN 'guard:known_relationship' END AS guard
            FROM read_parquet({q(out / 'match_pairs.parquet')}) m
        ),
        ex AS (
            SELECT record_id_l, record_id_r, 1.0 AS prob, rule, decision, evidence
            FROM read_parquet({q(base / 'exact_links.parquet')})
        )
        SELECT l.idx AS i, r.idx AS j, sp.record_id_l, sp.record_id_r, sp.prob, sp.rule, sp.guard,
               NULL::VARCHAR AS exact_decision, NULL::VARCHAR AS evidence, {', '.join(f'sp.gamma_{c}' for c in LEVELS)}
        FROM sp JOIN rec l ON l.record_id = sp.record_id_l JOIN rec r ON r.record_id = sp.record_id_r
        UNION ALL BY NAME
        SELECT l.idx AS i, r.idx AS j, ex.record_id_l, ex.record_id_r, ex.prob, ex.rule, NULL AS guard,
               ex.decision AS exact_decision, ex.evidence
        FROM ex JOIN rec l ON l.record_id = ex.record_id_l JOIN rec r ON r.record_id = ex.record_id_r
        """
    )
    n = con.execute("SELECT count(*) FROM rec").fetchone()[0]
    nid = con.execute("SELECT idx, national_id_hash FROM rec WHERE system = 'crm' AND national_id_hash IS NOT NULL").df()
    return n, nid


def cluster_at(con, n: int, nid: pd.DataFrame, threshold: float, exclude_rules: tuple = ()) -> tuple[np.ndarray, pd.DataFrame]:
    """Cluster labels at an auto-link threshold. Returns (labels, removed-edge frame for nid conflicts)."""
    excl = "" if not exclude_rules else "AND rule NOT IN (" + ", ".join(f"'{r}'" for r in exclude_rules) + ")"
    e = con.execute(
        f"""SELECT i, j, rule = 'splink' AS prob_edge FROM edges_all
            WHERE ((rule = 'splink' AND prob >= {threshold} AND guard IS NULL) OR exact_decision = 'link') {excl}"""
    ).df()
    src, dst, is_prob = e["i"].to_numpy(), e["j"].to_numpy(), e["prob_edge"].to_numpy()
    keep = np.ones(len(e), dtype=bool)
    removed = []
    for _ in range(5):
        lab = components(n, src[keep], dst[keep])
        if nid.empty:
            break
        t = pd.DataFrame({"c": lab[nid["idx"].to_numpy()], "h": nid["national_id_hash"].to_numpy()})
        bad = t.groupby("c")["h"].nunique()
        bad = set(bad[bad > 1].index)
        if not bad:
            break
        drop = keep & is_prob & np.isin(lab[src], list(bad))
        if not drop.any():
            break  # conflict held together by exact links only: left in place, flagged in golden_summary
        removed.append(e.loc[drop, ["i", "j"]])
        keep &= ~drop
    rem = pd.concat(removed) if removed else pd.DataFrame(columns=["i", "j"])
    return lab, rem


def _what_differs_sql() -> str:
    """Deterministic 'what differs' text from the comparison levels and the raw values."""
    parts = []
    disp = {
        "family": ("l.family_name", "r.family_name"),
        "given": ("coalesce(l.given_name, l.given_initial || '.')", "coalesce(r.given_name, r.given_initial || '.')"),
        "dob": ("CAST(l.dob AS VARCHAR)", "CAST(r.dob AS VARCHAR)"),
        "phone": ("coalesce(l.phone_e164, l.phone_raw)", "coalesce(r.phone_e164, r.phone_raw)"),
        "postal": ("l.postal_code", "r.postal_code"),
        "street": ("l.street_number || ' ' || l.street_key", "r.street_number || ' ' || r.street_key"),
        "email": ("l.email", "r.email"),
        "employer": ("l.employer_norm", "r.employer_norm"),
    }
    for comp, levels in LEVELS.items():
        if comp not in disp:
            continue
        top = max(levels)
        case = " ".join(f"WHEN {g} THEN '{lab}'" for g, lab in levels.items())
        a, b = disp[comp]
        parts.append(
            f"CASE WHEN e.gamma_{comp} BETWEEN 0 AND {top - 1} THEN '{comp}: ' || (CASE e.gamma_{comp} {case} END) "
            f"|| ' (' || coalesce({a}, '?') || ' vs ' || coalesce({b}, '?') || ')' END"
        )
    missing = " || ', ' || ".join(
        f"CASE WHEN e.gamma_{c} = -1 THEN '{c}' ELSE '' END" for c in ["dob", "phone", "postal"]
    )
    return (
        f"coalesce(nullif(concat_ws('; ', {', '.join(parts)}), ''), 'all compared fields agree')"
        f" || CASE WHEN trim(regexp_replace({missing}, '(, )+', ', ', 'g'), ', ') <> '' THEN '; not comparable: ' || "
        f"trim(regexp_replace({missing}, '(, )+', ', ', 'g'), ', ') ELSE '' END"
    )


def run(sample: int | None = None, verbose: bool = True) -> dict:
    t0 = time.time()
    cfg = settings()["thresholds"]
    auto, smin = cfg["auto_link"], cfg["steward_min"]
    out = out_dir(sample)
    linked_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    con = connect()
    n, nid = load_graph(con, sample)
    lab, removed = cluster_at(con, n, nid, auto)
    con.register("lab_df", pd.DataFrame({"idx": np.arange(n), "cid": lab}))
    con.register("removed_df", removed.astype("int64"))
    con.execute("CREATE OR REPLACE TABLE rec2 AS SELECT r.*, l.cid FROM rec r JOIN lab_df l USING (idx)")

    # Anchor + golden id
    con.execute(
        f"""
        CREATE OR REPLACE TABLE anchor AS
        SELECT cid, arg_min(record_id, (coalesce(first_seen_date, DATE '9999-12-31'),
               CASE system {' '.join(f"WHEN '{s}' THEN {r}" for s, r in SYS_RANK.items())} END, record_id)) AS anchor_record_id
        FROM rec2 GROUP BY cid
        """
    )
    con.execute(
        "CREATE OR REPLACE TABLE gid AS SELECT cid, anchor_record_id, "
        "'GC-' || upper(substr(md5(anchor_record_id), 1, 12)) AS golden_customer_id FROM anchor"
    )

    # Edge decisions (link log)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE link_log AS
        SELECT e.*, g1.golden_customer_id AS golden_l, g2.golden_customer_id AS golden_r,
            CASE
              WHEN rd.i IS NOT NULL THEN 'steward:national_id_conflict'
              WHEN e.rule = 'splink' AND e.prob >= {auto} AND e.guard IS NULL THEN 'auto_link'
              WHEN e.rule <> 'splink' AND e.exact_decision = 'link' THEN 'auto_link'
              WHEN e.rule = 'splink' AND e.prob >= {auto} AND e.guard = 'guard:given_name_conflict'
                   AND l.given_initial <> r.given_initial THEN 'no_link:possible_relative'
              WHEN e.rule = 'splink' AND e.prob >= {auto} THEN 'steward:' || replace(e.guard, 'guard:', '')
              WHEN e.rule = 'splink' AND e.prob >= {smin} THEN 'steward:review_band'
              WHEN e.exact_decision = 'steward' THEN 'steward:unverified_' || e.rule
              ELSE 'no_link' END AS decision,
            TIMESTAMPTZ '{linked_at}' AS linked_at
        FROM edges_all e
        JOIN rec2 l ON l.idx = e.i JOIN rec2 r ON r.idx = e.j
        JOIN gid g1 ON g1.cid = l.cid JOIN gid g2 ON g2.cid = r.cid
        LEFT JOIN (SELECT DISTINCT i, j FROM removed_df) rd ON rd.i = e.i AND rd.j = e.j
        """
    )

    # Per-record best incoming evidence inside its cluster
    con.execute(
        """
        CREATE OR REPLACE TABLE best_edge AS
        WITH inc AS (
            SELECT record_id_l AS record_id, prob, rule FROM link_log WHERE decision = 'auto_link'
            UNION ALL SELECT record_id_r, prob, rule FROM link_log WHERE decision = 'auto_link'
        )
        SELECT record_id, max(prob) AS match_prob,
               arg_max(rule, (prob, CASE WHEN rule = 'splink' THEN 0 ELSE 1 END)) AS rule
        FROM inc GROUP BY record_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE xw AS
        SELECT g.golden_customer_id, r.system, r.source_key, r.record_id,
               CASE WHEN be.record_id IS NULL THEN 1.0 ELSE be.match_prob END AS match_prob,
               CASE WHEN be.record_id IS NOT NULL THEN be.rule
                    WHEN r.record_id = g.anchor_record_id THEN 'singleton' END AS rule,
               r.record_id = g.anchor_record_id AS is_anchor,
               TIMESTAMPTZ '{linked_at}' AS linked_at
        FROM rec2 r JOIN gid g USING (cid) LEFT JOIN best_edge be USING (record_id)
        """
    )
    con.execute(f"COPY xw TO {q(out / 'identity_crosswalk.parquet')} (FORMAT parquet)")

    # Steward queue: one row per pair, not already in the same golden cluster
    wd = _what_differs_sql()
    con.execute(
        f"""
        CREATE OR REPLACE TABLE sq AS
        WITH c AS (
            SELECT *, row_number() OVER (PARTITION BY least(record_id_l, record_id_r), greatest(record_id_l, record_id_r)
                                         ORDER BY prob DESC, rule) AS rn
            FROM link_log WHERE decision LIKE 'steward:%' AND golden_l <> golden_r
        )
        SELECT 'SQ-' || upper(substr(md5(e.record_id_l || '|' || e.record_id_r), 1, 10)) AS steward_item_id,
               e.record_id_l, e.record_id_r, l.system AS system_l, r.system AS system_r,
               e.golden_l, e.golden_r, round(e.prob, 6) AS match_probability, e.rule,
               replace(e.decision, 'steward:', '') AS reason, e.evidence,
               {', '.join(f"e.gamma_{c} AS level_{c}" for c in LEVELS)},
               {', '.join(f"CASE e.gamma_{c} WHEN -1 THEN 'not comparable' " + ' '.join(f"WHEN {g} THEN '{lab}'" for g, lab in lv.items()) + f" END AS level_{c}_label" for c, lv in LEVELS.items())},
               CASE WHEN e.rule = 'splink' THEN {wd} ELSE e.evidence END AS what_differs,
               l.name_raw AS name_l, r.name_raw AS name_r, l.dob AS dob_l, r.dob AS dob_r,
               coalesce(l.phone_e164, l.phone_raw) AS phone_l, coalesce(r.phone_e164, r.phone_raw) AS phone_r,
               l.postal_code AS postal_l, r.postal_code AS postal_r,
               'open' AS status, NULL::VARCHAR AS steward_decision, NULL::VARCHAR AS llm_note, e.linked_at AS queued_at
        FROM c e JOIN rec2 l ON l.record_id = e.record_id_l JOIN rec2 r ON r.record_id = e.record_id_r
        WHERE e.rn = 1
        """
    )
    con.execute(f"COPY (SELECT * FROM sq ORDER BY match_probability DESC) TO {q(out / 'steward_queue.parquet')} (FORMAT parquet)")
    # Relatives: same surname + DOB/phone/address but a different given name (different initial). Never merged;
    # kept as a relationship (useful for third-party-disclosure checks in collections).
    con.execute(
        f"""COPY (SELECT record_id_l, record_id_r, golden_l, golden_r, round(prob, 6) AS match_probability,
                         'possible_relative' AS relationship
                  FROM link_log WHERE decision = 'no_link:possible_relative' AND golden_l <> golden_r)
            TO {q(out / 'possible_relatives.parquet')} (FORMAT parquet)"""
    )
    con.execute(
        f"""COPY (SELECT record_id_l, record_id_r, golden_l, golden_r, prob AS match_probability, rule, guard,
                         exact_decision, evidence, decision, linked_at FROM link_log)
            TO {q(out / 'link_log.parquet')} (FORMAT parquet)"""
    )

    # Golden summary
    con.execute(
        f"""
        CREATE OR REPLACE TABLE gs AS
        WITH s AS (
            SELECT x.golden_customer_id, count(*) AS n_records, count(DISTINCT x.system) AS n_systems,
                   list(DISTINCT x.system ORDER BY x.system) AS systems,
                   {', '.join(f"count(*) FILTER (WHERE x.system = '{s}') AS n_{s}" for s in SYS_RANK)},
                   list(x.source_key ORDER BY r.first_seen_date NULLS LAST, x.source_key) FILTER (WHERE x.system = 'crm') AS crm_customer_ids,
                   min(x.match_prob) AS min_match_confidence,
                   count(DISTINCT r.national_id_hash) FILTER (WHERE x.system = 'crm') > 1 AS national_id_conflict
            FROM xw x JOIN rec2 r USING (record_id) GROUP BY 1
        ), st AS (
            SELECT g, count(*) AS n_open_steward_items FROM (
                SELECT golden_l g FROM sq UNION ALL SELECT golden_r FROM sq) GROUP BY 1
        )
        SELECT s.*, s.crm_customer_ids[1] AS primary_crm_customer_id, gid.anchor_record_id,
               coalesce(st.n_open_steward_items, 0) AS n_open_steward_items
        FROM s JOIN gid USING (golden_customer_id) LEFT JOIN st ON st.g = s.golden_customer_id
        """
    )
    con.execute(f"COPY gs TO {q(out / 'golden_summary.parquet')} (FORMAT parquet)")
    con.execute(
        f"""COPY (SELECT a.account_id, a.system, a.source_key, x.golden_customer_id
                  FROM read_parquet({q(out_dir() / 'account_index.parquet')}) a
                  JOIN xw x ON x.system = a.system AND x.source_key = a.source_key)
            TO {q(out / 'account_crosswalk.parquet')} (FORMAT parquet)"""
    )
    stats = {
        "records": n,
        "golden_ids": con.execute("SELECT count(*) FROM gs").fetchone()[0],
        "by_n_systems": dict(con.execute("SELECT n_systems, count(*) FROM gs GROUP BY 1 ORDER BY 1").fetchall()),
        "steward_queue": con.execute("SELECT count(*) FROM sq").fetchone()[0],
        "steward_by_reason": dict(con.execute("SELECT reason, count(*) FROM sq GROUP BY 1 ORDER BY 2 DESC").fetchall()),
        "possible_relative_pairs": con.execute(
            "SELECT count(*) FROM link_log WHERE decision = 'no_link:possible_relative'").fetchone()[0],
        "nid_conflict_clusters": con.execute("SELECT count(*) FROM gs WHERE national_id_conflict").fetchone()[0],
        "edges_removed_nid_conflict": len(removed),
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"  cluster: {stats}", flush=True)
    con.close()
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    run(ap.parse_args().sample)
