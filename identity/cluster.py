"""Step 4: clusters, golden ids, steward queue, crosswalk.

Edges = exact links (decision 'link', p = 1.0) + Splink pairs with p >= auto_link that pass the guards.
  Guards (config.yaml): given-name conflict (gamma_given = 0), DOB conflict (different / same year only),
  known relationship (joint holder / co-borrower pair).
Connected components -> clusters. A cluster holding two CRM records with different national_id_hash is split:
its probabilistic edges are dropped (to the steward queue, reason national_id_conflict) and components recomputed.
golden_customer_id = 'GC-' + md5(anchor record_id)[:12], anchor = oldest record (first_seen_date, then CRM first),
so the id is stable while the anchor stays in the cluster.

Steward decisions (identity/overrides.py) are applied here: approved pairs become forced `steward_confirmed` links,
rejected pairs are must-not-link constraints (the cluster is split along its weakest edge), decided pairs leave the
steward queue and everything is also written to steward_labels.parquet.

Outputs (<out>/): identity_crosswalk, golden_summary, steward_queue, link_log, account_crosswalk, steward_labels,
golden_id_changes (.parquet; records whose golden id differs from the previous crosswalk)
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from identity import overrides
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
    overrides.register(con, sample)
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
        UNION ALL BY NAME
        SELECT d.idx_a AS i, d.idx_b AS j, d.pair_a AS record_id_l, d.pair_b AS record_id_r, 1.0::DOUBLE AS prob,
               'steward_confirmed' AS rule, NULL AS guard, 'link' AS exact_decision,
               'steward ' || coalesce(d.reviewer, 'unknown') || ' confirmed same person (' || strftime(d.decided_at_utc, '%Y-%m-%d') || ')' AS evidence
        FROM steward_dec d WHERE d.decision = 'same_person' AND d.idx_a IS NOT NULL
        """
    )
    n = con.execute("SELECT count(*) FROM rec").fetchone()[0]
    nid = con.execute("SELECT idx, national_id_hash FROM rec WHERE system = 'crm' AND national_id_hash IS NOT NULL").df()
    return n, nid


def cluster_at(con, n: int, nid: pd.DataFrame, threshold: float, exclude_rules: tuple = (),
               info: dict | None = None, use_steward: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """Cluster labels at an auto-link threshold. Returns (labels, removed-edge frame for nid conflicts).

    Phase 1 is the automatic pipeline and never looks at steward decisions (so with no decisions the result is the
    published one): connected components, then every probabilistic edge of a component holding two CRM records with
    different national ids is dropped. Steward decisions (table `steward_dec`) are layered on top, touching only the
    components they act on:
      * approved pairs are added as forced `steward_confirmed` edges (never cut). If the merged component now holds
        two different national ids, only the weakest probabilistic edges between those CRM records are cut (they go to
        the steward queue as national_id_conflict); if forced / exact links alone hold them together, it is left in
        place and flagged in golden_summary.
      * rejected pairs are must-not-link: while the pair is still connected, the weakest non-forced edge on the
        shortest path between them is cut (exact links included).
    If `info` is a dict it receives `steward_cut` (frame of edges cut to honour a rejection) and `steward_conflicts`
    (pairs that only forced links connect, or conflicting national ids that only forced / exact links connect).
    `use_steward=False` ignores decisions altogether (used by evaluate.py).
    """
    excl = "" if not exclude_rules else "AND rule NOT IN (" + ", ".join(f"'{r}'" for r in exclude_rules) + ")"
    stw = "" if use_steward else "AND rule <> 'steward_confirmed'"
    e = con.execute(
        f"""SELECT i, j, rule = 'splink' AS prob_edge, prob, rule = 'steward_confirmed' AS forced FROM edges_all
            WHERE ((rule = 'splink' AND prob >= {threshold} AND guard IS NULL) OR exact_decision = 'link') {excl} {stw}"""
    ).df()
    src, dst, is_prob = e["i"].to_numpy(), e["j"].to_numpy(), e["prob_edge"].to_numpy()
    prob, forced = e["prob"].to_numpy(), e["forced"].to_numpy()
    cannot = overrides.cannot_pairs(con) if use_steward else np.empty((0, 2), "int64")
    removed, cut, conflicts, stuck = [], [], [], set()

    # ---- phase 1: automatic clusters (forced edges not yet added) ----
    keep = ~forced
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
        keep = keep & ~drop

    # ---- phase 2: steward decisions ----
    if forced.any() or len(cannot):
        keep = keep | forced
        nid_protected = forced | ~is_prob  # national-id conflicts may only be resolved by cutting probabilistic edges

        def cut_weakest(a: int, b: int, protected: np.ndarray, bucket: list) -> None:
            nonlocal keep
            uv = overrides.weakest_edge_on_path(src, dst, prob, protected, keep, lab, a, b)
            if uv is None:  # only protected links join them: the approvals / exact evidence win
                stuck.add((a, b))
                conflicts.append((a, b))
                return
            m = keep & (((src == uv[0]) & (dst == uv[1])) | ((src == uv[1]) & (dst == uv[0])))
            bucket.append(e.loc[m, ["i", "j"]])
            keep = keep & ~m
            seen.add(lab[a])

        for _ in range(500):
            lab = components(n, src[keep], dst[keep])
            todo: list[tuple[int, int, np.ndarray, list]] = []
            if not nid.empty and forced.any():  # components a steward-confirmed link has merged
                t = pd.DataFrame({"c": lab[nid["idx"].to_numpy()], "h": nid["national_id_hash"].to_numpy(),
                                  "idx": nid["idx"].to_numpy()})
                fc = np.unique(lab[src[keep & forced]])
                for c, g in t[t["c"].isin(fc)].groupby("c"):
                    reps = g.drop_duplicates("h")["idx"].tolist()
                    todo += [(reps[0], r, nid_protected, removed) for r in reps[1:] if (reps[0], r) not in stuck]
            if len(cannot):
                for a, b in cannot[lab[cannot[:, 0]] == lab[cannot[:, 1]]].tolist():
                    if (a, b) not in stuck:
                        todo.append((a, b, forced, cut))
            if not todo:
                break
            seen: set = set()  # one cut per component per pass; labels are recomputed before the next one
            for a, b, protected, bucket in todo:
                if lab[a] not in seen:
                    cut_weakest(a, b, protected, bucket)
        lab = components(n, src[keep], dst[keep])
    if info is not None:
        info["steward_cut"] = pd.concat(cut) if cut else pd.DataFrame({"i": [], "j": []}, dtype="int64")
        info["steward_conflicts"] = conflicts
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


def run(sample: int | None = None, verbose: bool = True, out: Path | None = None) -> dict:
    """Cluster and write the outputs. Inputs always come from data/identity[/_sample_N]; `out` redirects the outputs
    (used to test steward decisions without touching the published files)."""
    t0 = time.time()
    cfg = settings()["thresholds"]
    auto, smin = cfg["auto_link"], cfg["steward_min"]
    home = out_dir(sample)
    out = Path(out) if out else home
    out.mkdir(parents=True, exist_ok=True)
    linked_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    con = connect()
    n, nid = load_graph(con, sample)
    prev = next((p for p in (out / "identity_crosswalk.parquet", home / "identity_crosswalk.parquet") if p.exists()), None)
    if prev is not None:  # previous golden ids, read before the outputs are overwritten
        con.execute(f"CREATE OR REPLACE TABLE prev_xw AS SELECT record_id, golden_customer_id FROM read_parquet({q(prev)})")
    info: dict = {}
    lab, removed = cluster_at(con, n, nid, auto, info=info)
    con.register("lab_df", pd.DataFrame({"idx": np.arange(n), "cid": lab}))
    con.register("removed_df", removed.astype("int64"))
    con.register("cut_df", info["steward_cut"].astype("int64"))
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
              WHEN sd.decision = 'different_people' THEN 'no_link:steward_rejected'
              WHEN rd.i IS NOT NULL THEN 'steward:national_id_conflict'
              WHEN cd.i IS NOT NULL THEN 'no_link:steward_split'
              WHEN e.rule = 'splink' AND e.prob >= {auto} AND e.guard IS NULL THEN 'auto_link'
              WHEN e.rule <> 'splink' AND e.exact_decision = 'link' THEN 'auto_link'
              WHEN sd.decision = 'same_person' THEN 'steward_resolved:same_person'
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
        LEFT JOIN (SELECT DISTINCT i, j FROM cut_df) cd ON cd.i = e.i AND cd.j = e.j
        LEFT JOIN steward_dec sd ON sd.pair_a = least(e.record_id_l, e.record_id_r)
                                AND sd.pair_b = greatest(e.record_id_l, e.record_id_r)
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
               arg_max(rule, (prob, CASE rule WHEN 'splink' THEN 0 WHEN 'steward_confirmed' THEN 2 ELSE 1 END, rule)) AS rule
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
    n_changed = 0
    if prev is not None:  # id lineage: which records moved to a different golden id since the previous crosswalk
        con.execute(
            f"""COPY (SELECT x.record_id, x.system, x.source_key, p.golden_customer_id AS old_golden_customer_id,
                             x.golden_customer_id AS new_golden_customer_id, TIMESTAMPTZ '{linked_at}' AS changed_at
                      FROM xw x JOIN prev_xw p USING (record_id) WHERE p.golden_customer_id <> x.golden_customer_id
                      ORDER BY 4, 1) TO {q(out / 'golden_id_changes.parquet')} (FORMAT parquet)"""
        )
        n_changed = con.execute(f"SELECT count(*) FROM read_parquet({q(out / 'golden_id_changes.parquet')})").fetchone()[0]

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
               CASE WHEN sd.decision = 'unsure' THEN 'unsure' ELSE 'open' END AS status,
               sd.decision AS steward_decision, NULL::VARCHAR AS llm_note, e.linked_at AS queued_at
        FROM c e JOIN rec2 l ON l.record_id = e.record_id_l JOIN rec2 r ON r.record_id = e.record_id_r
        LEFT JOIN steward_dec sd ON sd.pair_a = least(e.record_id_l, e.record_id_r)
                                AND sd.pair_b = greatest(e.record_id_l, e.record_id_r)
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
    steward = overrides.write_labels(con, out, linked_at)
    stats = {
        "records": n,
        "steward_labels": steward.get("by_decision", {}),
        "steward_outcomes": steward.get("outcomes", {}),
        "steward_pairs_conflicting": len(info["steward_conflicts"]),
        "steward_edges_cut": len(info["steward_cut"]),
        "records_with_new_golden_id": n_changed,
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
