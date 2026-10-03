"""Steward decisions feed back into identity clustering (identity/overrides.py, cluster.cluster_at, apply_steward).

The first block runs on hand-built graphs (no data needed). The last test runs the fast path on the 50k sample and
skips when the identity outputs are absent. It writes only to a temp dir, never to data/identity/.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from identity import overrides
from identity.cluster import cluster_at

REPO = Path(__file__).resolve().parents[1]
IDENTITY = REPO / "data" / "identity"
SAMPLE = 50000
T0 = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)

DEC_COLS = ["steward_item_id", "decision", "reviewer", "note", "record_id_l", "record_id_r", "golden_l", "golden_r",
            "match_probability", "reason", "decided_at_utc"]


def rid(i: int) -> str:
    return f"crm:R{i}"


def decisions(rows: list[tuple]) -> pd.DataFrame:
    """rows: (decision, i, j[, minutes_after_t0])."""
    out = []
    for k, r in enumerate(rows):
        dec, i, j = r[:3]
        mins = r[3] if len(r) > 3 else k
        out.append({"steward_item_id": f"SQ-{k}", "decision": dec, "reviewer": "tester", "note": None,
                    "record_id_l": rid(i), "record_id_r": rid(j), "golden_l": None, "golden_r": None,
                    "match_probability": 0.9, "reason": "review_band", "decided_at_utc": T0 + timedelta(minutes=mins)})
    return pd.DataFrame(out, columns=DEC_COLS)


def graph(n: int, splink: list[tuple], exact: list[tuple] = (), decs: list[tuple] = ()):
    """Hand-built edges_all + steward_dec. splink: (i, j, p); exact: (i, j). Returns (con, n)."""
    con = duckdb.connect()
    con.execute(f"CREATE TABLE rec AS SELECT i AS idx, 'crm:R' || i AS record_id FROM range({n}) t(i)")
    rows = [(i, j, rid(i), rid(j), p, "splink", None, None) for i, j, p in splink]
    rows += [(i, j, rid(i), rid(j), 1.0, "pad_deposit", None, "link") for i, j in exact]
    df = pd.DataFrame(rows, columns=["i", "j", "record_id_l", "record_id_r", "prob", "rule", "guard", "exact_decision"])
    con.register("e_df", df)
    con.execute(
        "CREATE TABLE edges_all AS SELECT i::BIGINT AS i, j::BIGINT AS j, record_id_l::VARCHAR AS record_id_l, "
        "record_id_r::VARCHAR AS record_id_r, prob::DOUBLE AS prob, rule::VARCHAR AS rule, "
        "guard::VARCHAR AS guard, exact_decision::VARCHAR AS exact_decision FROM e_df"
    )
    d = overrides.load_decisions(df=decisions(list(decs)))
    overrides.register(con, df=d)
    con.execute(
        """INSERT INTO edges_all BY NAME
           SELECT d.idx_a AS i, d.idx_b AS j, d.pair_a AS record_id_l, d.pair_b AS record_id_r, 1.0 AS prob,
                  'steward_confirmed' AS rule, NULL AS guard, 'link' AS exact_decision
           FROM steward_dec d WHERE d.decision = 'same_person' AND d.idx_a IS NOT NULL"""
    )
    return con, n


def groups(lab: np.ndarray) -> set[frozenset]:
    out: dict[int, set] = {}
    for i, c in enumerate(lab):
        out.setdefault(int(c), set()).add(i)
    return {frozenset(v) for v in out.values()}


NO_NID = pd.DataFrame({"idx": [], "national_id_hash": []}, dtype="object")


def run(con, n, nid=NO_NID):
    info: dict = {}
    lab, rem = cluster_at(con, n, nid, 0.95, info=info)
    return lab, rem, info


# ---------------------------------------------------------------------------------------------- decision loading


def test_load_decisions_keeps_latest_per_pair_and_ignores_invalid():
    df = decisions([("same_person", 1, 2, 0), ("different_people", 2, 1, 5), ("unsure", 3, 4, 1),
                    ("maybe", 5, 6, 2), ("same_person", 7, 7, 3)])
    d = overrides.load_decisions(df=df)
    by = {(r.pair_a, r.pair_b): r.decision for r in d.itertuples()}
    assert by == {(rid(1), rid(2)): "different_people", (rid(3), rid(4)): "unsure"}  # reversed pair merged, latest wins
    assert (d["pair_a"] <= d["pair_b"]).all()


def test_load_decisions_empty_has_full_schema():
    d = overrides.load_decisions(df=pd.DataFrame())
    assert len(d) == 0 and {"pair_a", "pair_b", "decision", "decided_at_utc"} <= set(d.columns)


# ---------------------------------------------------------------------------------------------- clustering rules


def test_no_decisions_changes_nothing():
    con, n = graph(4, [(0, 1, 0.99), (1, 2, 0.97)])
    lab, _, info = run(con, n)
    assert groups(lab) == {frozenset({0, 1, 2}), frozenset({3})}
    assert len(info["steward_cut"]) == 0 and info["steward_conflicts"] == []


def test_approved_pair_becomes_forced_link():
    con, n = graph(5, [(0, 1, 0.99)], decs=[("same_person", 1, 3)])
    lab, _, _ = run(con, n)
    assert groups(lab) == {frozenset({0, 1, 3}), frozenset({2}), frozenset({4})}


def test_rejected_pair_with_direct_edge_is_split():
    con, n = graph(4, [(0, 1, 0.99), (1, 2, 0.98)], exact=[(2, 3)], decs=[("different_people", 0, 1)])
    lab, _, _ = run(con, n)
    assert groups(lab) == {frozenset({0}), frozenset({1, 2, 3})}


def test_rejected_pair_joined_indirectly_cuts_the_weakest_edge():
    # 0 - 1 - 2 - 3 ; reject (0, 3): the 0.96 edge is the weakest, so {0, 1, 2} and {3}... no: 1-2 is the weakest
    con, n = graph(4, [(0, 1, 0.99), (1, 2, 0.96), (2, 3, 0.99)], decs=[("different_people", 0, 3)])
    lab, _, info = run(con, n)
    assert groups(lab) == {frozenset({0, 1}), frozenset({2, 3})}
    assert len(info["steward_cut"]) == 1 and info["steward_conflicts"] == []


def test_rejection_never_cuts_a_confirmed_link():
    # 0 =forced= 1 - 2 ; reject (0, 2): the only cuttable edge is 1-2
    con, n = graph(3, [(1, 2, 0.99)], decs=[("same_person", 0, 1), ("different_people", 0, 2)])
    lab, _, _ = run(con, n)
    assert groups(lab) == {frozenset({0, 1}), frozenset({2})}


def test_contradicting_decisions_approvals_win_and_are_reported():
    con, n = graph(3, [], decs=[("same_person", 0, 1), ("same_person", 1, 2), ("different_people", 0, 2)])
    lab, _, info = run(con, n)
    assert groups(lab) == {frozenset({0, 1, 2})}
    assert info["steward_conflicts"] == [(0, 2)]


def test_many_rejections_in_separate_components():
    sp = [(0, 1, 0.99), (1, 2, 0.96), (10, 11, 0.99), (11, 12, 0.97)]
    con, n = graph(13, sp, decs=[("different_people", 0, 2), ("different_people", 10, 12)])
    lab, _, info = run(con, n)
    g = groups(lab)
    assert frozenset({0, 1}) in g and frozenset({2}) in g and frozenset({10, 11}) in g and frozenset({12}) in g
    assert len(info["steward_cut"]) == 2


def test_unsure_has_no_effect():
    con, n = graph(3, [(0, 1, 0.99)], decs=[("unsure", 0, 2), ("unsure", 0, 1)])
    lab, _, _ = run(con, n)
    assert groups(lab) == {frozenset({0, 1}), frozenset({2})}


def test_use_steward_false_ignores_decisions():
    con, n = graph(3, [(0, 1, 0.99)], decs=[("same_person", 1, 2), ("different_people", 0, 1)])
    lab, _ = cluster_at(con, n, NO_NID, 0.95, use_steward=False)
    assert groups(lab) == {frozenset({0, 1}), frozenset({2})}


def test_national_id_splitter_unchanged_without_decisions():
    # two CRM records with different national ids in one cluster: every probabilistic edge is dropped (original rule)
    nid = pd.DataFrame({"idx": [0, 4], "national_id_hash": ["A", "B"]})
    con, n = graph(5, [(0, 1, 0.99), (1, 2, 0.97), (2, 4, 0.96)])
    lab, rem, _ = run(con, n, nid)
    assert groups(lab) == {frozenset({i}) for i in range(5)}
    assert len(rem) == 3


def test_confirmed_link_inside_a_shattered_component_changes_only_that_link():
    # automatic result: the national-id conflict shatters the whole chain; the approval adds exactly one link on top
    nid = pd.DataFrame({"idx": [0, 4], "national_id_hash": ["A", "B"]})
    con, n = graph(5, [(0, 1, 0.99), (1, 2, 0.99), (2, 3, 0.99), (3, 4, 0.99)], decs=[("same_person", 1, 2)])
    lab, _, _ = run(con, n, nid)
    assert groups(lab) == {frozenset({0}), frozenset({1, 2}), frozenset({3}), frozenset({4})}


def test_rejection_inside_a_shattered_component_does_not_unshatter_the_rest():
    nid = pd.DataFrame({"idx": [0, 4], "national_id_hash": ["A", "B"]})
    con, n = graph(5, [(0, 1, 0.99), (1, 2, 0.99), (2, 3, 0.99), (3, 4, 0.99)], decs=[("different_people", 1, 2)])
    lab, _, _ = run(con, n, nid)
    assert groups(lab) == {frozenset({i}) for i in range(5)}


def test_approval_that_merges_two_national_ids_cuts_only_the_weakest_link():
    # {0,1,2} (CRM 0 = national id A) and {3,4} (CRM 4 = B) are clean; approving 2-3 would merge A and B
    nid = pd.DataFrame({"idx": [0, 4], "national_id_hash": ["A", "B"]})
    con, n = graph(5, [(0, 1, 0.99), (1, 2, 0.97), (3, 4, 0.99)], decs=[("same_person", 2, 3)])
    lab, rem, info = run(con, n, nid)
    assert groups(lab) == {frozenset({0, 1}), frozenset({2, 3, 4})}
    assert [(int(r.i), int(r.j)) for r in rem.itertuples()] == [(1, 2)]  # queued as national_id_conflict
    assert info["steward_conflicts"] == []


def test_national_id_conflict_held_by_confirmed_and_exact_links_is_left_and_reported():
    nid = pd.DataFrame({"idx": [0, 4], "national_id_hash": ["A", "B"]})
    con, n = graph(5, [], exact=[(0, 1), (3, 4)], decs=[("same_person", 1, 3)])
    lab, rem, info = run(con, n, nid)
    assert groups(lab) == {frozenset({0, 1, 3, 4}), frozenset({2})}
    assert info["steward_conflicts"] == [(0, 4)] and len(rem) == 0


def test_weakest_edge_helper_returns_none_when_unreachable_or_all_forced():
    src, dst = np.array([0, 2]), np.array([1, 3])
    prob, forced, keep = np.array([0.99, 0.99]), np.array([False, False]), np.array([True, True])
    lab = np.array([0, 0, 1, 1])
    assert overrides.weakest_edge_on_path(src, dst, prob, forced, keep, lab, 0, 3) is None  # different components
    assert overrides.weakest_edge_on_path(src, dst, prob, np.array([True, False]), keep, lab, 0, 1) is None
    assert overrides.weakest_edge_on_path(src, dst, prob, forced, keep, lab, 0, 1) == (0, 1)


# ---------------------------------------------------------------------------------------------- data-backed test

NEEDED = [IDENTITY / "party_records.parquet", IDENTITY / "exact_links.parquet", IDENTITY / "relationships.parquet",
          IDENTITY / f"_sample_{SAMPLE}" / "match_pairs.parquet", IDENTITY / f"_sample_{SAMPLE}" / "sample_records.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="identity sample outputs not built (make identity)")
def test_fast_path_on_sample_is_stable_and_applies_decisions(tmp_path, monkeypatch):
    from identity.apply_steward import apply

    monkeypatch.setenv("ID_DUCKDB_MEMORY", "2GB")
    monkeypatch.setenv("ID_DUCKDB_THREADS", "3")
    monkeypatch.delenv("ID_STEWARD_DECISIONS", raising=False)
    base, out = tmp_path / "base", tmp_path / "steward"
    stats0 = apply(SAMPLE, out=base, decisions=tmp_path / "none.parquet", verbose=False)  # no decisions file
    assert stats0["records_with_new_golden_id"] == 0  # no decisions: the fast path reproduces the published sample ids
    con = duckdb.connect()
    sq = con.execute(f"SELECT * FROM read_parquet('{base}/steward_queue.parquet')").df()
    ll = con.execute(f"SELECT * FROM read_parquet('{base}/link_log.parquet')").df()
    gs = con.execute(f"SELECT golden_customer_id FROM read_parquet('{base}/golden_summary.parquet') WHERE n_records BETWEEN 3 AND 6").df()
    auto = ll[(ll.decision == "auto_link") & (ll.rule == "splink") & (ll.golden_l == ll.golden_r)
              & ll.golden_l.isin(gs.golden_customer_id)]
    if auto.empty or len(sq) < 4:
        pytest.skip("sample too small for a synthetic decision set")
    split = auto.iloc[0]
    used = {split.golden_l}

    def pick() -> pd.Series:  # a queue item whose two golden ids no other decision touches
        for r in sq.itertuples():
            if r.golden_l not in used and r.golden_r not in used:
                used.update([r.golden_l, r.golden_r])
                return pd.Series(r._asdict())
        pytest.skip("sample queue too small for disjoint decisions")

    def row(item, dec, r, reason=None):
        return {"steward_item_id": item, "decision": dec, "reviewer": "pytest", "note": None,
                "record_id_l": r.record_id_l, "record_id_r": r.record_id_r, "golden_l": r.golden_l,
                "golden_r": r.golden_r, "match_probability": float(r.match_probability), "reason": reason,
                "decided_at_utc": T0}

    approve, reject, unsure = pick(), pick(), pick()
    d = pd.DataFrame([
        row(approve.steward_item_id, "same_person", approve, approve.reason),
        row(reject.steward_item_id, "different_people", reject, reject.reason),
        row(unsure.steward_item_id, "unsure", unsure, unsure.reason),
        row("SQ-SPLIT", "different_people", split, "auto_link"),
        row("SQ-OOS", "same_person", pd.Series({"record_id_l": "crm:NOPE-1", "record_id_r": "cards:NOPE-2", "golden_l": None,
                                                    "golden_r": None, "match_probability": 0.9}), "review_band"),
    ])
    dpath = tmp_path / "steward_decisions.parquet"
    d.to_parquet(dpath, index=False)
    stats = apply(SAMPLE, out=out, decisions=dpath, verbose=False)

    xo = con.execute(f"SELECT record_id, golden_customer_id g FROM read_parquet('{base}/identity_crosswalk.parquet')").df().set_index("record_id")["g"]
    xn = con.execute(f"SELECT record_id, golden_customer_id g FROM read_parquet('{out}/identity_crosswalk.parquet')").df().set_index("record_id")["g"]
    assert len(xo) == len(xn) and set(xo.index) == set(xn.index)  # every record exactly once, none lost

    # 1. approved pair linked, rejected pairs separated
    assert xn[approve.record_id_l] == xn[approve.record_id_r]
    assert xn[reject.record_id_l] != xn[reject.record_id_r]
    assert xn[split.record_id_l] != xn[split.record_id_r]
    # 2. golden ids stable for every cluster not touched by a decision
    touched = {xo[r] for r in (approve.record_id_l, approve.record_id_r, split.record_id_l, split.record_id_r,
                               reject.record_id_l, reject.record_id_r)}
    changed = xo.index[xo != xn.reindex(xo.index)]
    assert len(changed) > 0
    assert set(xo[changed]) <= touched, "records outside the decided clusters got a new golden id"
    # a cluster that was only touched indirectly keeps its id for at least one of its parts
    assert xn[split.record_id_l] == xo[split.record_id_l] or xn[split.record_id_r] == xo[split.record_id_r]

    # 3. queue: decided items leave, unsure stays flagged
    qn = con.execute(f"SELECT steward_item_id, status, steward_decision FROM read_parquet('{out}/steward_queue.parquet')").df()
    assert approve.steward_item_id not in set(qn.steward_item_id) and reject.steward_item_id not in set(qn.steward_item_id)
    u = qn[qn.steward_item_id == unsure.steward_item_id]
    assert len(u) == 1 and u.iloc[0].status == "unsure"

    # 4. labels + eval.json
    lab = con.execute(f"SELECT decision, outcome FROM read_parquet('{out}/steward_labels.parquet')").df()
    assert sorted(lab.decision) == ["different_people", "different_people", "same_person", "same_person", "unsure"]
    assert dict(zip(lab.decision + "/" + lab.outcome, [1] * len(lab))).keys() >= {
        "same_person/linked", "different_people/separated", "unsure/deferred", "same_person/out_of_scope"}
    ev = __import__("json").loads((out / "eval.json").read_text())
    assert ev["steward_labels"]["n_decisions"] == 5 and ev["steward_labels"]["by_decision"]["same_person"] == 2
    assert stats["steward_labels"] == {"same_person": 2, "different_people": 2, "unsure": 1}
    # link log: the approved pair is a steward_confirmed link
    ln = con.execute(f"SELECT count(*) FROM read_parquet('{out}/link_log.parquet') WHERE rule = 'steward_confirmed' AND decision = 'auto_link'").fetchone()[0]
    assert ln == 1
    # 5. the published outputs were not touched
    assert not (IDENTITY / f"_sample_{SAMPLE}" / "steward_labels.parquet").exists()
