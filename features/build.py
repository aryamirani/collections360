"""Build the Layer 3 feature store end to end (`make features`).

    uv run python -m features.build                      # list -> text -> payroll -> offline -> online -> manifest
    uv run python -m features.build --sample 5000        # dev run, outputs under data/features/sample/
    uv run python -m features.build --steps offline,online   # skip text (re-uses text_insights.parquet)

Steps:
  list     features/feature_list.yaml from the registry (governance CI reads it)
  text     data/features/text_insights.parquet (+ text_eval.json) from agent notes + call transcripts (no LLM)
  payroll  data/features/payroll_employer_match.parquet (payroll payer vs declared employer, features/payroll.py)
  offline  data/features/offline/training_set.parquet (one row per case at case open, labels, split)
  online   data/features/online.sqlite + offline/serving_snapshot.parquet (open cases at 2026-09-28)
  manifest data/features/offline/feature_manifest.json (always written at the end)
"""

from __future__ import annotations

import argparse
import json
import time

from features import config

ALL_STEPS = ["list", "text", "payroll", "offline", "online"]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=None, help="dev: N cases (outputs to data/features/sample/)")
    ap.add_argument("--steps", default=",".join(ALL_STEPS), help="comma list of " + ",".join(ALL_STEPS))
    args = ap.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if args.sample:
        config.set_output_root(config.DATA / "features" / "sample")
    config.OFFLINE_DIR.mkdir(parents=True, exist_ok=True)

    from features import definitions as d
    from features import offline, online

    build: dict = {"steps": steps, "sample": args.sample, "seconds": {}}
    t_all = time.time()
    if "list" in steps:
        d.write_feature_list()
        print(f"[list] wrote {config.FEATURE_LIST_YAML} ({len(d.feature_names())} features)")
    if not config.data_available():
        print("[build] Layer 1 data not found (data/silver, data/gold, data/identity): run `make bootstrap`")
        return build
    if "text" in steps:
        from features import text

        t0 = time.time()
        build["text"] = text.build(limit=args.sample * 20 if args.sample else None)
        build["seconds"]["text"] = round(time.time() - t0, 1)
    if "payroll" in steps:
        from features import payroll

        build["payroll"] = payroll.build()
        build["seconds"]["payroll"] = build["payroll"]["seconds"]
    if "offline" in steps:
        res = offline.build_training_set(sample=args.sample)
        build["offline"] = res
        build["seconds"]["offline"] = res["seconds"]
    if "online" in steps:
        res = online.materialise(sample=args.sample)
        build["online"] = res
        build["seconds"]["online"] = res["seconds"]
    build["seconds"]["total"] = round(time.time() - t_all, 1)
    if config.MANIFEST.exists():  # keep the results of steps not re-run this time
        old = json.loads(config.MANIFEST.read_text()).get("build", {})
        for k in ("text", "payroll", "offline", "online"):
            if k not in build and k in old:
                build[k] = old[k]
                build["seconds"].setdefault(k, old.get("seconds", {}).get(k))
    offline.write_manifest(build)
    print(f"[build] done in {build['seconds']['total']}s -> {config.MANIFEST}")
    return build


if __name__ == "__main__":
    main()
