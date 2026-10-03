"""Run the whole Layer 1 bronze -> silver -> DQ pipeline in order, with timings.

    uv run python -m ingest.pipeline                # bronze, profile, dbt build, DQ register + report
    uv run python -m ingest.pipeline --skip bronze  # reuse existing bronze

Steps run one at a time (8 GB machine). Timings go to data/dq/pipeline_timings.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from ingest.common import DQ_DIR, REPO

STEPS = {
    "bronze": [sys.executable, "-m", "ingest.bronze"],
    "profile": [sys.executable, "-m", "ingest.profile"],
    "dbt": ["dbt", "build", "--project-dir", "dbt", "--profiles-dir", "dbt"],
    "dq": [sys.executable, "-m", "dq.report"],
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=list(STEPS))
    args = ap.parse_args(argv)
    timings = {}
    for name, cmd in STEPS.items():
        if name in args.skip:
            continue
        t0 = time.time()
        print(f"== {name}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
        timings[name] = round(time.time() - t0, 1)
        print(f"== {name} done in {timings[name]}s", flush=True)
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    (DQ_DIR / "pipeline_timings.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings))


if __name__ == "__main__":
    main()
