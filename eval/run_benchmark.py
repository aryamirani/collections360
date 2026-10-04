"""Run the Layer 2 system on a benchmark questions file and write the submission CSV.

    uv run python eval/run_benchmark.py \
        --questions maple_data/maple_collections_release/data/benchmark_questions.csv \
        --out submission/benchmark_answers.csv

Output format = labels/benchmark_answers_template.csv: question_id,answer,sql_or_sources,refused
(`refused` is true/false). Answers come straight from insight.answer(); nothing is edited by hand.
A JSONL trace with the full answer cards is written next to the CSV (<out>.cards.jsonl).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The reference answers were computed on the release tables, and Layer 1 silver deduplicates
# contact_history (~6% fewer September contacts), so the benchmark reads the raw release
# (typed Parquet cache) unless --source / INSIGHT_SOURCE says otherwise.
if "--source" in sys.argv:
    os.environ["INSIGHT_SOURCE"] = sys.argv[sys.argv.index("--source") + 1]
os.environ.setdefault("INSIGHT_SOURCE", "raw")

from insight import config
from insight.pipeline import answer


def read_questions(paths: str | list[str], split: str | None = None, ids: list[str] | None = None) -> list[dict]:
    """Read one or more question files (e.g. the released set plus the extra questions), keeping the first row per
    question_id so a file that repeats released questions doesn't duplicate them. A file may name its text column
    `question_text` or `question`."""
    rows, seen = [], set()
    for path in [paths] if isinstance(paths, str) else paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
                r.setdefault("question_text", r.get("question", ""))
                if r.get("question_id") and r["question_id"] not in seen and r["question_text"]:
                    seen.add(r["question_id"])
                    rows.append(r)
    if split:
        rows = [r for r in rows if r.get("split") == split]
    if ids:
        rows = [r for r in rows if r["question_id"] in set(ids)]
    return rows


def run(questions: list[dict], workers: int = 1, role: str = "analyst") -> list[tuple[dict, object]]:
    def one(q):
        t0 = time.time()
        card = answer(q["question_text"], role=role)
        print(f"[{q['question_id']}] {card.route:12s} refused={card.refused!s:5s} {time.time() - t0:5.1f}s "
              f"{(card.answer_text or '').splitlines()[0][:90] if card.answer_text else ''}"
              + (f"  ERROR {card.error}" if card.error else ""), flush=True)
        return q, card

    if workers <= 1:
        return [one(q) for q in questions]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, questions))


def write_outputs(results, out: str) -> None:
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(["question_id", "answer", "sql_or_sources", "refused"])
        for q, card in results:
            w.writerow([q["question_id"], card.answer_text, card.sql_or_sources, "true" if card.refused else "false"])
    with open(outp.with_suffix(outp.suffix + ".cards.jsonl"), "w", encoding="utf-8") as f:
        for q, card in results:
            f.write(json.dumps({"question_id": q["question_id"], **card.model_dump()}, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", nargs="+", default=[str(config.RAW_DATA / "benchmark_questions.csv")],
                    help="one or more question CSVs (released + extra); duplicates by question_id are dropped")
    ap.add_argument("--out", default="submission/benchmark_answers.csv")
    ap.add_argument("--split", choices=["dev", "test"], help="only this split")
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--workers", type=int, default=2, help="parallel questions (LLM-bound)")
    ap.add_argument("--role", default="analyst")
    ap.add_argument("--source", choices=["raw", "silver", "auto", "csv"], help="data source for the views (default raw)")
    args = ap.parse_args()
    qs = read_questions(args.questions, args.split, args.ids)
    provider = config.llm_provider()
    print(f"{len(qs)} questions; LLM {provider + ' ' + config.llm_model() if provider != 'none' else 'OFF (rules / templates only)'}; "
          f"source mode {config.SOURCE_MODE}", flush=True)
    t0 = time.time()
    results = run(qs, workers=args.workers, role=args.role)
    write_outputs(results, args.out)
    try:
        from insight.llm import spend_summary, usage_summary

        print("LLM usage:", usage_summary())
        if provider == "deepinfra":
            sp = spend_summary()
            print(f"LLM spend (cumulative, data/llm_spend.json): ${sp['total_usd']:.4f} of the ${sp['cap_usd']:.2f} cap; "
                  f"{sp['calls']} paid calls, {sp['cache_hits']} cache hits")
    except Exception:
        pass
    print(f"wrote {args.out} ({len(results)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
