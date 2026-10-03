"""Smoke test on our own unseen questions: route/refusal accuracy, errors and latency.

    uv run python eval/smoke_unseen.py [--questions eval/unseen_questions.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("INSIGHT_SOURCE", "raw")

from insight import answer, config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(Path(__file__).with_name("unseen_questions.csv")))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.questions, newline="", encoding="utf-8")))
    ok = 0
    lat = []
    for r in rows:
        t0 = time.time()
        c = answer(r["question_text"])
        dt = time.time() - t0
        lat.append(dt)
        good = c.route == r["expected_route"] and not (c.error and not c.refused)
        ok += good
        print(f"{r['question_id']} {'OK ' if good else 'BAD'} {c.route:12s} exp={r['expected_route']:12s} {dt:5.1f}s "
              f"{(c.answer_text or '').splitlines()[0][:70] if c.answer_text else ''}{'  ERR ' + c.error if c.error else ''}")
    lat.sort()
    p95 = lat[max(0, int(len(lat) * 0.95) - 1)]
    print(f"\nroute accuracy {ok}/{len(rows)}; latency median {statistics.median(lat):.1f}s p95 {p95:.1f}s; "
          f"LLM {'on' if config.has_api_key() else 'off'}")


if __name__ == "__main__":
    main()
