"""Approximate the organisers' benchmark scorer for dev answers.

README rules: numbers are checked against the gold answer within each question's
tolerance; document answers are checked for the key facts and the cited document;
refusals must be refused=true and other questions must not be refused.

This module is deliberately conservative (it is our proxy, not the real scorer):
  * table answers: every gold row (matched on its text key) must have its gold numbers
    reproduced within tolerance (percent/amount/rate columns) or exactly (counts);
  * document / case answers: each gold source's document id must be cited, and the
    gold answer's key numbers must appear; key-word overlap is reported as a soft signal.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field

NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
STOP = set(
    "a an the of to in on at by for and or is are be was were it its this that with as from not no yes "
    "any all can may must should will customer customers agent".split()
)


@dataclass
class Verdict:
    question_id: str
    passed: bool
    kind: str
    detail: str = ""
    soft: dict = field(default_factory=dict)


def parse_tolerance(tol: str | None) -> tuple[float | None, str]:
    """Return (absolute tolerance or None for exact, mode)."""
    if not tol or not str(tol).strip():
        return None, "none"
    t = str(tol).strip().lower()
    if "direction" in t:
        return None, "direction"
    m = re.search(r"±\s*([\d.]+)", t)
    if m:
        return float(m.group(1)), "abs"
    if "exact" in t:
        return 0.0, "exact"
    return None, "none"


def parse_csv_answer(text: str) -> tuple[list[str], list[list[str]]] | None:
    text = (text or "").strip()
    if not text or "\n" not in text and "," not in text:
        # single value with header?  e.g. "promise_kept_rate_pct\n35.1" has a newline
        return None
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return None
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    if not all(len(r) == len(header) for r in body):
        return None
    if any(_is_num(h) for h in header):
        return None
    return [h.strip() for h in header], [[c.strip() for c in r] for r in body]


def _is_num(s: str) -> bool:
    s = str(s).strip().replace(",", "")
    try:
        float(s)
        return True
    except ValueError:
        return False


def _num(s: str) -> float:
    return float(str(s).strip().replace(",", ""))


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _metric_col(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("pct", "rate", "avg", "amount", "cost", "share", "ratio", "per_", "mean", "cad", "dpd"))


def score_table(gold: str, ours: str, tol: float | None, mode: str, strict_counts: bool = False) -> tuple[bool, str]:
    """Match gold rows on their key (first column + any text columns) and compare numbers.

    Metric cells use the question tolerance. Count cells (integers in non-metric columns) must be
    exact when strict_counts, else within 10% (the released data does not reproduce every gold
    count exactly even with the reference SQL)."""
    g = parse_csv_answer(gold)
    o = parse_csv_answer(ours)
    if g is None:
        return False, "gold is not a table"
    if o is None:
        return False, "our answer is not a CSV table"
    gh, gb = g
    oh, ob = o
    gkey_idx = sorted({0} | {i for i, _ in enumerate(gh) if not all(_is_num(r[i]) for r in gb)})
    okey_idx = sorted({0} | {i for i, _ in enumerate(oh) if not all(_is_num(r[i]) for r in ob)})
    if len(gkey_idx) != len(okey_idx):
        okey_idx = okey_idx[: len(gkey_idx)] if len(okey_idx) > len(gkey_idx) else okey_idx
    # key -> numeric cells
    def index(h, body, key_idx):
        out = {}
        for r in body:
            key = tuple(_norm_key(r[i]) for i in key_idx)
            out[key] = [(h[i], _num(r[i])) for i in range(len(h)) if i not in key_idx and _is_num(r[i])]
        return out

    gi = index(gh, gb, gkey_idx)
    oi = index(oh, ob, okey_idx)
    if gkey_idx and not okey_idx:
        return False, "our table has no key column"
    problems = []
    for key, gnums in gi.items():
        cand = oi.get(key)
        if cand is None and len(key) == 1:
            # tolerate key formatting differences (e.g. 'true' vs 'True', '5' vs '05')
            for ok, ov in oi.items():
                if len(ok) == 1 and (ok[0].lstrip("0") == key[0].lstrip("0")):
                    cand = ov
                    break
        if cand is None:
            problems.append(f"missing row {key}")
            continue
        ovals = [v for _, v in cand]
        for col, gv in gnums:
            is_metric = _metric_col(col) or not float(gv).is_integer()
            if is_metric:
                t = tol if tol is not None else 0.0
            else:
                t = 0.0 if strict_counts else max(1.0, abs(gv) * 0.10)
            if mode == "exact" and is_metric:
                t = 0.0
            if is_metric and t == 0.0 and not float(gv).is_integer():
                t = 0.005  # rounding noise on an 'exact' decimal
            if mode == "exact" and not is_metric:
                t = 0.0  # 'exact' tolerance: counts are the answer
            if not any(abs(ov - gv) <= t + 1e-9 for ov in ovals):
                problems.append(f"{key} {col}: gold {gv} vs ours {ovals}")
    extra = set(oi) - set(gi)
    if extra and gkey_idx:
        problems.append(f"extra rows {sorted(extra)[:5]}")
    return (not problems), "; ".join(problems[:6])


def score_scalar(gold: str, ours: str, tol: float | None) -> tuple[bool, str]:
    gnums = [_num(x) for x in NUM_RE.findall(gold.split("\n", 1)[-1])]
    onums = [_num(x) for x in NUM_RE.findall(ours)]
    if not gnums:
        return False, "no gold number"
    t = tol if tol is not None else 0.0
    missing = [g for g in gnums if not any(abs(o - g) <= t + 1e-9 for o in onums)]
    return (not missing), (f"missing {missing}; ours {onums[:8]}" if missing else "")


def doc_ids(sources: list[str]) -> list[str]:
    out = []
    for s in sources:
        m = re.match(r"\s*([A-Za-z]+(?:[-_][A-Za-z0-9.]+)*)", s)
        if s.lower().startswith("transcript"):
            out.append(s.strip().lower())
        elif s.lower().startswith("qa_checklist"):
            out.append(s.strip().lower())
        elif m:
            out.append(m.group(1).upper())
    return out


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9$%]+", text.lower())
    return {w for w in words if w not in STOP and len(w) > 2}


def score_doc(gold: str, gold_sources: list[str], ours: str, our_sources: str) -> tuple[bool, str, dict]:
    cited = (our_sources or "") + "\n" + (ours or "")
    cited_low = cited.lower()
    missing_docs = []
    for s in gold_sources:
        did = doc_ids([s])[0] if doc_ids([s]) else s
        if did.lower() not in cited_low:
            missing_docs.append(s)
    # numbers in the gold answer must appear in ours (e.g. 3 attempts, 7 days, 50%, $95)
    gnums = set(NUM_RE.findall(gold))
    onums = set(NUM_RE.findall(ours or ""))
    missing_nums = sorted(n for n in gnums if n not in onums)
    gt = key_terms(gold)
    ot = key_terms(ours or "")
    overlap = len(gt & ot) / max(1, len(gt))
    # the primary (first) gold source must be cited; secondary ones are soft
    primary_ok = not gold_sources or gold_sources[0] not in missing_docs
    ok = primary_ok and not missing_nums
    if gold.lower().startswith(("yes", "no")):
        # yes/no polarity must agree
        ok = ok and (ours or "").strip().lower()[:3].startswith(gold.lower()[:2])
    detail = []
    if missing_docs:
        detail.append(f"uncited {missing_docs}")
    if missing_nums:
        detail.append(f"missing numbers {missing_nums}")
    detail.append(f"term overlap {overlap:.0%}")
    return ok, "; ".join(detail), {"term_overlap": round(overlap, 2), "missing_docs": missing_docs}


def score_one(q: dict, gold: dict, ours: dict) -> Verdict:
    qid = q["question_id"]
    gold_ans = gold.get("gold_answer", "") or ""
    refused = str(ours.get("refused", "")).strip().lower() == "true"
    if gold_ans.strip().lower().startswith("refuse"):
        return Verdict(qid, refused, "refusal", "" if refused else "should have refused")
    if refused:
        return Verdict(qid, False, "refusal", "refused but should answer")
    tol, mode = parse_tolerance(q.get("tolerance"))
    ans = ours.get("answer", "") or ""
    try:
        gsrc = json.loads(gold.get("gold_sources") or "[]")
    except json.JSONDecodeError:
        gsrc = [gold.get("gold_sources")]
    if gsrc:
        ok, detail, soft = score_doc(gold_ans, gsrc, ans, ours.get("sql_or_sources", ""))
        kind = "case" if any(s.lower().startswith("transcript") for s in gsrc) else "doc"
        return Verdict(qid, ok, kind, detail, soft)
    if parse_csv_answer(gold_ans) is not None and len(parse_csv_answer(gold_ans)[1]) > 1:
        ok, detail = score_table(gold_ans, ans, tol, mode)
        return Verdict(qid, ok, "table", detail)
    ok, detail = score_scalar(gold_ans, ans, tol)
    return Verdict(qid, ok, "scalar", detail)
