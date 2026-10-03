"""Score benchmark answers against the dev gold answers (our proxy for the organisers' scorer).

    uv run python eval/score_dev.py --answers submission/benchmark_answers.csv

Prints pass/fail per dev question with the reason, the overall score, the score on the
held-out subset (questions never used to write prompts/examples/rules beyond the generic trap
notes), and a strict variant where table counts must match exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.scoring import score_one, score_table  # noqa: E402
from insight import config  # noqa: E402

# Held-out dev questions: not used as worked examples or for prompt tuning (see docs/handoff/layer2_insight.md).
HELD_OUT = {"BQ-006", "BQ-010", "BQ-017", "BQ-019", "BQ-022", "BQ-028", "BQ-031", "BQ-035"}


def load(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="submission/benchmark_answers.csv")
    ap.add_argument("--questions", default=str(config.RAW_DATA / "benchmark_questions.csv"))
    ap.add_argument("--gold", default=str(config.LABELS / "benchmark_dev_answers.csv"))
    ap.add_argument("--json", help="write per-question verdicts here")
    args = ap.parse_args()
    qs = load(Path(args.questions))
    gold = load(Path(args.gold))
    ours = load(Path(args.answers))
    verdicts = []
    strict_pass = 0
    for qid, g in sorted(gold.items()):
        o = ours.get(qid)
        if o is None:
            print(f"{qid}  MISSING")
            continue
        v = score_one(qs[qid], g, o)
        if v.kind == "table":
            from eval.scoring import parse_tolerance

            tol, mode = parse_tolerance(qs[qid].get("tolerance"))
            s_ok, _ = score_table(g["gold_answer"], o.get("answer", ""), tol, mode, strict_counts=True)
        else:
            s_ok = v.passed
        strict_pass += bool(s_ok)
        tag = "held-out" if qid in HELD_OUT else "tuning"
        print(f"{qid}  {'PASS' if v.passed else 'FAIL'}  {v.kind:8s} {tag:8s} {v.detail[:150]}")
        verdicts.append({"question_id": qid, "passed": v.passed, "strict": bool(s_ok), "kind": v.kind, "split": tag,
                         "detail": v.detail})
    n = len(verdicts)
    p = sum(v["passed"] for v in verdicts)
    ho = [v for v in verdicts if v["split"] == "held-out"]
    tu = [v for v in verdicts if v["split"] == "tuning"]
    print(f"\nDEV SCORE {p}/{n} = {p / max(n, 1):.0%} | held-out {sum(v['passed'] for v in ho)}/{len(ho)} | "
          f"tuning {sum(v['passed'] for v in tu)}/{len(tu)} | strict counts {strict_pass}/{n}")
    by_kind = {}
    for v in verdicts:
        by_kind.setdefault(v["kind"], [0, 0])
        by_kind[v["kind"]][0] += v["passed"]
        by_kind[v["kind"]][1] += 1
    print("by kind:", {k: f"{a}/{b}" for k, (a, b) in by_kind.items()})
    if args.json:
        Path(args.json).write_text(json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    main()
