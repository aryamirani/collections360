"""Catalog views, validator, certified templates, RAG retrieval and case summaries (no LLM needed).

These run on the release data (skipped when it is not downloaded), with the views reading the
raw release tables. The dev gold SQL is the reference: it must validate, run on our views and
reproduce every gold answer exactly (counts included).
"""

import csv

import pytest

from insight import config

pytestmark = pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")



def _gold():
    with open(config.LABELS / "benchmark_dev_answers.csv", newline="", encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def _questions():
    with open(config.RAW_DATA / "benchmark_questions.csv", newline="", encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


@pytest.fixture(scope="module")
def cat():
    from insight.catalog import get_catalog

    return get_catalog("raw")


def test_all_views_exist(cat):
    from insight.catalog import table_names

    for t in table_names():
        assert cat.columns[t], t
    assert "benchmark_questions" not in cat.columns


def test_trap_fixes(cat):
    n_null = cat.query("SELECT count(*) FROM contact_history WHERE contact_ts_local >= TIMESTAMP '2026-09-26' "
                       "AND channel IS NULL")[1][0][0]
    assert n_null == 0, "channel must be unified with channel_v2"
    assert "channel_raw" in cat.columns["contact_history"], "original channel column stays available"
    if cat.sources["contact_history"] != "silver":  # silver may already have unified the column
        raw_null = cat.query("SELECT count(*) FROM contact_history WHERE contact_ts_local >= TIMESTAMP '2026-09-26' "
                             "AND channel_raw IS NULL")[1][0][0]
        assert raw_null > 0
    assert cat.query("SELECT count(*) FROM account_monthly_snapshot WHERE month_end_any IS NULL")[1][0][0] == 0
    if cat.sources["account_monthly_snapshot"] != "silver":
        us = cat.query("SELECT count(*) FROM account_monthly_snapshot WHERE month_end IS NULL")[1][0][0]
        assert us == cat.query("SELECT count(*) FROM account_monthly_snapshot WHERE month_end_date LIKE '__/__/____' "
                               "AND try_strptime(month_end_date, '%d/%m/%Y') IS NULL")[1][0][0]
    row = cat.query("SELECT count(*) FILTER (WHERE current_bucket <> current_bucket_derived) FROM collections_cases "
                    "WHERE outcome IS NULL")[1][0][0]
    assert row > 0
    assert cat.query("SELECT count(*) FROM code_lookups WHERE code = 'NA'")[1][0][0] == 1, "'NA' is a code, not null"
    assert cat.query("SELECT count(*) FROM deposit_accounts WHERE src_customer_ref LIKE '0%'")[1][0][0] > 0, \
        "CIF read as text keeps its leading zeros"


@pytest.mark.parametrize("qid", ["BQ-003", "BQ-004", "BQ-006", "BQ-007", "BQ-010", "BQ-011", "BQ-012", "BQ-017",
                                 "BQ-028", "BQ-032", "BQ-034", "BQ-035"])
def test_gold_sql_reproduces(cat, qid):
    from eval.scoring import parse_csv_answer, parse_tolerance, score_scalar, score_table
    from insight.catalog import table_names
    from insight.formatting import rows_to_csv
    from insight.validator import validate_sql

    g = _gold()[qid]
    v = validate_sql(g["gold_sql_reference"], set(table_names()))
    assert v.ok, v.errors
    cols, rows, _ = cat.query(v.sql)
    ours = rows_to_csv(cols, rows)
    tol, mode = parse_tolerance(_questions()[qid]["tolerance"])
    gp = parse_csv_answer(g["gold_answer"])
    if len(gp[1]) > 1:
        ok, detail = score_table(g["gold_answer"], ours, tol, mode, strict_counts=True)
    else:
        ok, detail = score_scalar(g["gold_answer"], ours, tol)
    assert ok, detail


@pytest.mark.parametrize("qid", ["BQ-003", "BQ-004", "BQ-007", "BQ-011", "BQ-012", "BQ-017", "BQ-028", "BQ-032",
                                 "BQ-034", "BQ-035"])
def test_offline_templates_match_gold(cat, qid):
    """The rule-based intent parser + certified templates answer these without an LLM."""
    from eval.scoring import parse_csv_answer, parse_tolerance, score_scalar, score_table
    from insight.formatting import rows_to_csv
    from insight.offline_intent import offline_answer_sql

    q = _questions()[qid]
    res = offline_answer_sql(q["question_text"])
    assert res is not None
    ours = rows_to_csv(res.columns, res.rows)
    g = _gold()[qid]["gold_answer"]
    tol, mode = parse_tolerance(q["tolerance"])
    ok, detail = (score_table(g, ours, tol, mode, strict_counts=True) if len(parse_csv_answer(g)[1]) > 1
                  else score_scalar(g, ours, tol))
    assert ok, detail


def test_rag_retrieves_gold_sources():
    from insight.rag import search

    g = _gold()
    q = _questions()
    for qid in ("BQ-002", "BQ-005", "BQ-019", "BQ-026"):
        import json

        refs = [c.ref for c, _ in search(q[qid]["question_text"], k=10)]
        for src in json.loads(g[qid]["gold_sources"]):
            assert any(r.startswith(src) for r in refs), f"{qid}: {src} not retrieved in {refs}"


def test_rag_never_cites_superseded():
    from insight.rag import build_index

    idx = build_index()
    cur = {c.doc_id for c in idx["current"]}
    assert "SCR-MID-STD-EN-V1.0" not in cur and "POL-COLL-004-V4.1" not in cur
    assert "POL-COLL-004-FR" not in cur  # French copy of an English policy


def test_case_summaries_rules():
    from insight.case_lookup import summarise_case

    g = _gold()
    for qid, case in (("BQ-016", "CS-2026-614370"), ("BQ-022", "CS-2026-855160")):
        r = summarise_case(case, use_llm=False)
        assert r.answer_text == g[qid]["gold_answer"]
        assert "transcript " + r.transcript_id in g[qid]["gold_sources"]


def test_mask_text():
    from insight.case_lookup import mask_text

    t = mask_text("May I speak with Zoe Ayers? Call me at 416-555-0199 or zoe@example.ca", ["Zoe", "Ayers"])
    assert "Zoe" not in t and "Ayers" not in t and "416" not in t and "example.ca" not in t


def test_template_dimension_alias_is_normalised():
    """An LLM plan may name a template dimension with the table alias (a.site): the template's own dimension
    (coalesce(a.site, 'self_serve')) must still apply."""
    from insight.metrics import compile_intent
    from insight.models import Intent

    sql = compile_intent(Intent(metric="broken_promise_rate", dimensions=["a.site"]))
    assert "coalesce(a.site, 'self_serve') AS site" in sql
    assert "c.queue AS queue" in compile_intent(Intent(metric="promise_kept_rate", dimensions=["c.queue"]))
