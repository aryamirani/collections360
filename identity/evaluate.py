"""Step 5: evaluation against ground truth found in the data (never used as a matching feature).

Ground truth ("truth clusters", data/identity/truth_clusters.parquet), built by union-find over:
  * account_monthly_snapshot (account_id, crm_customer_id): each card / loan / deposit account's modal CRM id
    over its quarter-end snapshots (single snapshots carry corrupted ids, so the mode is used). This ties
    cards / lending / core refs to CRM records. Never read by standardise / exact / splink.
  * salary_credit_history (deposit_account_id, crm_customer_id): same, for deposit accounts.
  * national_id_hash shared by two CRM records. Splink never sees national_id_hash, so the Splink-only CRM-CRM
    numbers are held out; the final clusters DO use it as an exact rule, so their CRM-CRM part is circular
    (reported separately as such).
Collections records are excluded from cluster metrics: their link to CRM is the key itself.

Metrics (written to <out>/eval.json):
  splink_pairwise[t]  : pair precision / recall of the Splink scores alone (no exact links, no guards)
  clusters[t]         : pairwise P/R/F1 of the final clusters when auto-link threshold = t (all rules + guards)
  clusters_no_bridge  : same without the collections primary-account bridge rule
  by_system_pair      : P/R at the configured threshold per pair of systems
  exact_rules         : precision of each exact rule; duplicate_of_crm_id pointer precision
  cluster_stats       : golden ids, by #systems, steward queue size
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from identity import overrides
from identity.cluster import cluster_at, components, load_graph
from identity.config import connect, out_dir, q, raw, settings


def build_truth(force: bool = False) -> None:
    path = out_dir() / "truth_clusters.parquet"
    if path.exists() and not force:
        return
    con = connect()
    acct = q(out_dir() / "account_index.parquet")
    pr = q(out_dir() / "party_records.parquet")
    con.execute(
        f"""
        CREATE TABLE t_edges AS
        WITH am AS (
            SELECT account_id, mode(crm_customer_id) AS crm FROM {raw('account_monthly_snapshot')} GROUP BY 1
            UNION ALL
            SELECT deposit_account_id, mode(crm_customer_id) FROM {raw('salary_credit_history')} GROUP BY 1
        )
        SELECT DISTINCT a.system || ':' || a.source_key AS a, 'crm:' || am.crm AS b, 'account_owner' AS src
        FROM am JOIN read_parquet({acct}) a ON a.account_id = am.account_id
        WHERE 'crm:' || am.crm IN (SELECT record_id FROM read_parquet({pr}) WHERE system = 'crm')
        UNION ALL
        SELECT l.record_id, r.record_id, 'national_id_hash'
        FROM read_parquet({pr}) l JOIN read_parquet({pr}) r
          ON l.national_id_hash = r.national_id_hash AND l.record_id < r.record_id
        WHERE l.system = 'crm' AND r.system = 'crm'
        """
    )
    nodes = con.execute("SELECT DISTINCT x FROM (SELECT a x FROM t_edges UNION ALL SELECT b FROM t_edges)").df()["x"]
    idx = {k: i for i, k in enumerate(nodes)}
    e = con.execute("SELECT a, b FROM t_edges").df()
    lab = components(len(nodes), e["a"].map(idx).to_numpy(), e["b"].map(idx).to_numpy())
    df = pd.DataFrame({"record_id": nodes, "truth_id": lab})
    con.register("t_df", df)
    con.execute(f"COPY t_df TO {q(path)} (FORMAT parquet)")
    con.close()


def _pair_counts(pred: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    def c2(s: pd.Series) -> int:
        v = s.to_numpy(dtype=np.int64)
        return int((v * (v - 1) // 2).sum())

    df = pd.DataFrame({"p": pred, "t": truth})
    return c2(df.groupby(["p", "t"]).size()), c2(df.groupby("p").size()), c2(df.groupby("t").size())


def _prf(tp: int, pp: int, tt: int) -> dict:
    p = tp / pp if pp else 1.0
    r = tp / tt if tt else 0.0
    return {"precision": round(p, 5), "recall": round(r, 5), "f1": round(2 * p * r / (p + r), 5) if p + r else 0.0,
            "tp_pairs": tp, "pred_pairs": pp, "true_pairs": tt}


def run(sample: int | None = None, verbose: bool = True, out: Path | None = None) -> dict:
    """`out` = directory holding the crosswalk / steward outputs to evaluate (default data/identity[/_sample_N])."""
    t0 = time.time()
    build_truth()
    cfg = settings()["thresholds"]
    out = Path(out) if out else out_dir(sample)
    con = connect()
    n, nid = load_graph(con, sample)
    con.execute(f"CREATE TABLE truth AS SELECT * FROM read_parquet({q(out_dir() / 'truth_clusters.parquet')})")
    con.execute(
        "CREATE TABLE u AS SELECT r.idx, r.record_id, r.system, t.truth_id FROM rec r JOIN truth t USING (record_id) "
        "WHERE r.system <> 'collections'"
    )
    u = con.execute("SELECT idx, system, truth_id FROM u ORDER BY idx").df()
    res: dict = {"sample": sample, "universe_records": len(u),
                 "universe_by_system": u["system"].value_counts().to_dict()}

    # ---- 1. Splink scores alone (held out from every truth source) ----
    tt_total = _pair_counts(u["truth_id"].to_numpy(), u["truth_id"].to_numpy())[2]
    sp = con.execute(
        """SELECT e.prob, tl.truth_id = tr.truth_id AS same, e.guard IS NULL AS unguarded
           FROM edges_all e JOIN u tl ON tl.idx = e.i JOIN u tr ON tr.idx = e.j WHERE e.rule = 'splink'"""
    ).df()
    res["splink_pairwise"] = {}
    for t in cfg["eval_grid"]:
        s = sp[sp["prob"] >= t]
        g = s[s["unguarded"]]
        res["splink_pairwise"][str(t)] = {
            **_prf(int(s["same"].sum()), len(s), tt_total),
            "with_guards": _prf(int(g["same"].sum()), len(g), tt_total),
        }
    res["splink_blocking_recall"] = round(float(sp["same"].sum()) / tt_total, 5) if tt_total else None

    # ---- 2. Final clusters per threshold ----
    def cluster_metrics(exclude=()):
        outd = {}
        for t in cfg["eval_grid"]:
            lab, _ = cluster_at(con, n, nid, t, exclude, use_steward=False)  # metrics describe the automatic pipeline
            outd[str(t)] = _prf(*_pair_counts(lab[u["idx"].to_numpy()], u["truth_id"].to_numpy()))
        return outd

    res["clusters"] = cluster_metrics()
    res["clusters_no_bridge"] = cluster_metrics(("coll_primary_account", "coll_primary_account_orphan"))

    # ---- 3. Per system pair at the configured threshold ----
    xw = q(out / "identity_crosswalk.parquet")
    con.execute(f"CREATE TABLE pl AS SELECT u.*, x.golden_customer_id g FROM u JOIN read_parquet({xw}) x USING (record_id)")
    bsp = con.execute(
        """
        WITH pred AS (SELECT a.system s1, b.system s2, a.truth_id = b.truth_id AS same
                      FROM pl a JOIN pl b ON a.g = b.g AND a.record_id < b.record_id),
             tru AS (SELECT a.system s1, b.system s2, a.g = b.g AS found
                     FROM pl a JOIN pl b ON a.truth_id = b.truth_id AND a.record_id < b.record_id)
        SELECT least(s1, s2) || '-' || greatest(s1, s2) AS pair, 'pred' AS k, count(*) n, sum(same::INT) ok FROM pred GROUP BY 1
        UNION ALL
        SELECT least(s1, s2) || '-' || greatest(s1, s2), 'true', count(*), sum(found::INT) FROM tru GROUP BY 1
        """
    ).df()
    res["by_system_pair"] = {}
    for pair, g in bsp.groupby("pair"):
        d = {r.k: (int(r.n), int(r.ok)) for r in g.itertuples()}
        pn, pok = d.get("pred", (0, 0))
        tn, tok = d.get("true", (0, 0))
        res["by_system_pair"][pair] = {"precision": round(pok / pn, 5) if pn else None,
                                       "recall": round(tok / tn, 5) if tn else None,
                                       "pred_pairs": pn, "true_pairs": tn}

    # ---- 4. Exact rules + duplicate pointer ----
    ex = con.execute(
        """SELECT e.rule, e.exact_decision, count(*) n, sum((tl.truth_id = tr.truth_id)::INT) ok
           FROM edges_all e JOIN truth tl ON tl.record_id = e.record_id_l JOIN truth tr ON tr.record_id = e.record_id_r
           WHERE e.rule NOT IN ('splink', 'steward_confirmed') GROUP BY ALL ORDER BY 1"""
    ).df()
    res["exact_rules"] = {f"{r.rule}|{r.exact_decision}": {"labelled": int(r.n), "precision": round(r.ok / r.n, 5)}
                          for r in ex.itertuples()}
    dp = con.execute(
        """SELECT count(*) n, sum((l.national_id_hash = r.national_id_hash)::INT) ok
           FROM rec l JOIN rec r ON r.system = 'crm' AND r.source_key = l.duplicate_of_crm_id
           WHERE l.system = 'crm' AND l.national_id_hash IS NOT NULL AND r.national_id_hash IS NOT NULL"""
    ).fetchone()
    res["duplicate_of_crm_id_pointer"] = {"pairs_with_both_nid": dp[0], "precision_vs_nid": round(dp[1] / dp[0], 5) if dp[0] else None}

    # ---- 5. Cluster stats ----
    gs = q(out / "golden_summary.parquet")
    res["cluster_stats"] = {
        "auto_link_threshold": cfg["auto_link"], "steward_band": [cfg["steward_min"], cfg["auto_link"]],
        "golden_ids": con.execute(f"SELECT count(*) FROM read_parquet({gs})").fetchone()[0],
        "by_n_systems": {str(k): v for k, v in con.execute(
            f"SELECT n_systems, count(*) FROM read_parquet({gs}) GROUP BY 1 ORDER BY 1").fetchall()},
        "records": n,
        "steward_queue": con.execute(f"SELECT count(*) FROM read_parquet({q(out / 'steward_queue.parquet')})").fetchone()[0],
        "steward_by_reason": dict(con.execute(
            f"SELECT reason, count(*) FROM read_parquet({q(out / 'steward_queue.parquet')}) GROUP BY 1 ORDER BY 2 DESC").fetchall()),
        "max_cluster_records": con.execute(f"SELECT max(n_records) FROM read_parquet({gs})").fetchone()[0],
    }
    res["steward_labels"] = overrides.summary(out)
    if res["steward_labels"]["n_decisions"]:  # how often do the steward's labels agree with the held-out truth?
        vt = con.execute(
            """SELECT d.decision, count(*) n,
                      sum(((tl.truth_id = tr.truth_id)::INT = CASE d.decision WHEN 'same_person' THEN 1 ELSE 0 END)::INT) ok
               FROM steward_dec d JOIN truth tl ON tl.record_id = d.record_id_l JOIN truth tr ON tr.record_id = d.record_id_r
               WHERE d.decision <> 'unsure' GROUP BY 1"""
        ).fetchall()
        res["steward_labels"]["agreement_with_truth"] = {k: {"labelled": int(n), "agree": int(ok)} for k, n, ok in vt}
    a = res["clusters"][str(cfg["auto_link"])]
    res["gate"] = {"auto_link_precision": a["precision"], "target": 0.995, "pass": a["precision"] >= 0.995}
    res["seconds"] = round(time.time() - t0, 1)
    (out / "eval.json").write_text(json.dumps(res, indent=2, default=str))
    if verbose:
        print(json.dumps({k: res[k] for k in ["universe_records", "splink_blocking_recall", "gate"]}, default=str))
        for t in ["0.7", "0.9", "0.95", "0.99"]:
            print(f"  t={t} splink {res['splink_pairwise'][t]['precision']}/{res['splink_pairwise'][t]['recall']}"
                  f"  clusters {res['clusters'][t]['precision']}/{res['clusters'][t]['recall']}"
                  f"  no_bridge {res['clusters_no_bridge'][t]['precision']}/{res['clusters_no_bridge'][t]['recall']}")
    con.close()
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--rebuild-truth", action="store_true")
    a = ap.parse_args()
    if a.rebuild_truth:
        build_truth(force=True)
    run(a.sample)
