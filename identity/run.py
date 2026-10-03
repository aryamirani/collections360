"""Identity resolution, end to end:  uv run python -m identity.run [--sample N] [--skip-standardise]

1. standardise  -> data/identity/party_records.parquet, account_index.parquet   (always full data)
2. exact        -> data/identity/exact_links.parquet, relationships.parquet      (always full data)
3. splink       -> <out>/match_pairs.parquet, splink_model.json
4. cluster      -> <out>/identity_crosswalk, golden_summary, steward_queue, link_log, account_crosswalk
5. evaluate     -> <out>/eval.json  (+ data/identity/truth_clusters.parquet)

<out> is data/identity/ for a full run, data/identity/_sample_<N>/ with --sample N (all records in a random set
of FSAs holding ~N CRM records).
"""

from __future__ import annotations

import argparse
import json
import time

from identity import cluster, evaluate, exact, splink_model, standardise
from identity.config import out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=None, help="develop on ~N CRM people (FSA sample)")
    ap.add_argument("--skip-standardise", action="store_true", help="reuse party_records / exact links on disk")
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    t0, timings = time.time(), {}

    def step(name, fn, *args):
        t = time.time()
        print(f"[identity] {name} ...", flush=True)
        r = fn(*args)
        timings[name] = round(time.time() - t, 1)
        return r

    if not a.skip_standardise or not (out_dir() / "party_records.parquet").exists():
        step("standardise", standardise.build)
        step("exact", exact.build)
    step("splink", splink_model.run, a.sample)
    step("cluster", cluster.run, a.sample)
    if not a.skip_eval:
        step("evaluate", evaluate.run, a.sample)
    timings["total"] = round(time.time() - t0, 1)
    (out_dir(a.sample) / "run_timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[identity] done: {timings}", flush=True)


if __name__ == "__main__":
    main()
