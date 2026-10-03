"""Latency harness: dev questions + our unseen smoke questions, p50 / p95 per route.

    uv run python eval/latency.py [--role analyst] [--repeat 1] [--json data/tmp/latency.json]

Uses the LLM automatically when a key is configured (insight.config.has_api_key()), otherwise the offline path
(rules + templates). Three warm-up questions (one per route) pay the one-off catalog / index start-up and are reported separately
(`--include-cold` keeps them in the percentiles). Target (design doc): p95 <= 8 s per question.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("INSIGHT_SOURCE", "raw")

from eval.run_benchmark import read_questions  # noqa: E402
from insight import answer, config  # noqa: E402

TARGET_P95_S = 8.0
# One question per route, run first and reported as the cold start (catalog views, BM25 index, transcript index).
WARMUP = [
    ("metric_sql", "What was the promise-kept rate by queue for promises due in June 2026?"),
    ("policy_doc", "What is the grace period before a promise to pay is considered broken?"),
    ("case_lookup", "Summarise the most recent recorded call on case CS-2026-614370: what did the customer say and agree to?"),
]


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, math.ceil(p / 100 * len(xs)) - 1))
    return xs[k]


def load_questions(unseen: str) -> list[tuple[str, str]]:
    qs = [(r["question_id"], r["question_text"])
          for r in read_questions(str(config.RAW_DATA / "benchmark_questions.csv"), split="dev")]
    with open(unseen, newline="", encoding="utf-8") as f:
        qs += [(r["question_id"], r["question_text"]) for r in csv.DictReader(f)]
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unseen", default=str(Path(__file__).with_name("unseen_questions.csv")))
    ap.add_argument("--role", default="analyst")
    ap.add_argument("--repeat", type=int, default=1, help="run every question this many times")
    ap.add_argument("--include-cold", action="store_true", help="keep the warm-up questions in the stats")
    ap.add_argument("--json", help="also write the raw timings here")
    args = ap.parse_args()

    qs = load_questions(args.unseen)
    llm_on = config.has_api_key()
    llm_name = f"{config.llm_provider()} {config.llm_model()}" if llm_on else "OFF (rules / templates)"
    print(f"{len(qs)} questions x {args.repeat}; role {args.role}; LLM {llm_name}", flush=True)
    if llm_on:
        print("note: answers already in the disk cache (data/cache/llm) are free and fast; a first run on a new "
              "prompt set measures real provider latency and spends money", flush=True)
    rows = []
    cold = {}
    for route, text in WARMUP:
        t0 = time.perf_counter()
        card = answer(text, role=args.role)
        cold[route] = round(time.perf_counter() - t0, 3)
        if args.include_cold:
            rows.append({"id": f"warmup-{route}", "route": card.route, "refused": card.refused, "error": card.error,
                         "s": cold[route], "rep": -1})
    for rep in range(args.repeat):
        for qid, text in qs:
            t0 = time.perf_counter()
            card = answer(text, role=args.role)
            dt = time.perf_counter() - t0
            rows.append({"id": qid, "route": card.route, "refused": card.refused, "error": card.error, "s": round(dt, 3),
                         "rep": rep})
    timed = rows
    by_route: dict[str, list[float]] = defaultdict(list)
    for r in timed:
        by_route[r["route"] if not r["refused"] else "refused"].append(r["s"])

    print("\ncold start (first question per route; excluded unless --include-cold): "
          + ", ".join(f"{k} {v:.2f}s" for k, v in cold.items()) + "\n")
    print(f"{'route':14s} {'n':>4s} {'p50':>7s} {'p95':>7s} {'max':>7s}")
    for route in sorted(by_route):
        xs = by_route[route]
        print(f"{route:14s} {len(xs):4d} {statistics.median(xs):7.2f} {percentile(xs, 95):7.2f} {max(xs):7.2f}")
    allx = [r["s"] for r in timed]
    p95 = percentile(allx, 95)
    print(f"{'ALL':14s} {len(allx):4d} {statistics.median(allx):7.2f} {p95:7.2f} {max(allx):7.2f}")
    errs = [r for r in timed if r["error"]]
    print(f"\ntarget p95 <= {TARGET_P95_S:.0f}s: {'MET' if p95 <= TARGET_P95_S else 'MISSED'}; "
          f"{len(errs)} answers with error (offline mode cannot answer LLM-only metric questions)")
    try:
        from insight.llm import spend_summary, usage_summary

        if llm_on:
            print("LLM usage:", usage_summary())
            if config.llm_provider() == "deepinfra":
                sp = spend_summary()
                print(f"LLM spend (cumulative): ${sp['total_usd']:.4f} of the ${sp['cap_usd']:.2f} cap")
    except Exception:
        pass
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"llm": llm_name, "role": args.role, "cold_s": cold, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
