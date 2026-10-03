"""Fast path: apply steward decisions without re-running Splink.

    uv run python -m identity.apply_steward [--sample N] [--out DIR] [--decisions PATH]

Reads the data steward's decisions (data/identity/steward_decisions.parquet, written by the API / Streamlit page),
re-clusters from the existing match_pairs.parquet + exact_links.parquet and rewrites identity_crosswalk,
account_crosswalk, golden_summary, steward_queue, link_log, possible_relatives, steward_labels and
golden_id_changes. Takes about a minute on the full data (no standardise, no Splink, no evaluation).
eval.json is patched in place: `steward_labels` (decision counts, outcomes) and `cluster_stats`; the precision/recall
metrics are not recomputed (they describe the automatic pipeline).

Rules (details in identity/overrides.py): same_person = forced `steward_confirmed` link, different_people =
must-not-link (the cluster is split along its weakest edge), unsure = stays in the queue with status `unsure`.

--out DIR writes the outputs to DIR instead of data/identity/ (dry run, e.g. to preview the effect or to test).
--decisions PATH reads decisions from another parquet file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from identity import cluster, overrides
from identity.config import connect, out_dir, q


def _patch_eval(out: Path, home: Path, stats: dict) -> None:
    """Update the steward-dependent parts of eval.json (counts, cluster stats); keep the automatic-pipeline metrics."""
    src = next((p for p in (out / "eval.json", home / "eval.json") if p.exists()), None)
    ev = json.loads(src.read_text()) if src else {}
    ev["steward_labels"] = {**ev.get("steward_labels", {}), **overrides.summary(out)}
    ev["steward_labels"]["outcomes"] = stats.get("steward_outcomes", {})
    ev["steward_labels"]["pairs_conflicting"] = stats.get("steward_pairs_conflicting", 0)
    ev["steward_labels"]["edges_cut"] = stats.get("steward_edges_cut", 0)
    ev["steward_labels"]["records_with_new_golden_id"] = stats.get("records_with_new_golden_id", 0)
    cs = ev.setdefault("cluster_stats", {})
    cs.update(
        golden_ids=stats["golden_ids"],
        by_n_systems={str(k): v for k, v in stats["by_n_systems"].items()},
        steward_queue=stats["steward_queue"],
        steward_by_reason=stats["steward_by_reason"],
        records=stats["records"],
    )
    con = connect(threads=1)
    cs["max_cluster_records"] = con.execute(
        f"SELECT max(n_records) FROM read_parquet({q(out / 'golden_summary.parquet')})").fetchone()[0]
    con.close()
    (out / "eval.json").write_text(json.dumps(ev, indent=2, default=str))


def apply(sample: int | None = None, out: Path | None = None, decisions: Path | None = None, verbose: bool = True) -> dict:
    if decisions is not None:
        os.environ["ID_STEWARD_DECISIONS"] = str(decisions)
    home = out_dir(sample)
    out = Path(out) if out else home
    p = overrides.decisions_path(sample)
    if verbose:
        n = len(overrides.load_decisions(sample)) if p else 0
        print(f"[apply_steward] decisions: {n} pair(s) from {p if p else 'none (no decisions file)'}", flush=True)
    stats = cluster.run(sample, verbose=verbose, out=out)
    _patch_eval(out, home, stats)
    if verbose:
        print(f"[apply_steward] wrote {out}  outcomes={stats.get('steward_outcomes')} "
              f"queue={stats['steward_queue']} new_golden_ids={stats['records_with_new_golden_id']}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=None, help="work on the _sample_<N> outputs")
    ap.add_argument("--out", type=Path, default=None, help="write outputs here instead of data/identity[/_sample_N]")
    ap.add_argument("--decisions", type=Path, default=None, help="steward_decisions.parquet to read")
    a = ap.parse_args()
    apply(a.sample, a.out, a.decisions)


if __name__ == "__main__":
    main()
