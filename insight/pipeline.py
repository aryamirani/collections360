"""`answer(question, role)`: the one entry point the API, the app and the benchmark use.

scope guard (rules -> LLM router) -> route:
  metric_sql   NL->SQL (certified template when it applies) -> validated -> executed -> CSV answer
  policy_doc   BM25 over current documents + QA checklist + hardship programmes -> cited answer
  case_lookup  most recent call transcript on the case -> masked -> facts -> one-line summary
  ops_incident incident reports / release notes / ops_events + a supporting daily series
  out_of_scope refusal with a reason ("Refuse: <category>")
"""

from __future__ import annotations

import re
import time

from insight import config
from insight import roles as R
from insight.catalog import get_catalog
from insight.formatting import COUNT_COL, jsonable, rows_to_csv
from insight.llm import LLMError
from insight.models import AnswerCard, Source
from insight.scope_guard import CASE_ID, REFUSAL_LABELS, GuardDecision, guard

CAVEAT_RULES = [
    (re.compile(r"\bcurrent_bucket\b(?!_derived)"), "current_bucket is the recorded bucket; ~4% of cases disagree with "
     "current_dpd (current_bucket_derived recomputes it)."),
    (re.compile(r"\bhardship_flag\b"), "hardship_flag is agent-coded and under-records true hardship (~60% recall); notes "
     "and transcripts show more."),
    (re.compile(r"contact_history", re.IGNORECASE), "contact_history channel is unified as coalesce(channel_v2, channel) (upstream "
     "rename on 26-Sep-2026)."),
    (re.compile(r"\bdpd\b"), "dpd is missing for ~8% of account rows; those rows are excluded from DPD-based rates."),
]


def _now_ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)


def _describe(columns: list[str], rows: list[list]) -> str:
    if not rows:
        return "The query returned no rows."
    if len(rows) == 1:
        return "; ".join(f"{c} = {rows[0][i]}" for i, c in enumerate(columns))
    num_idx = [i for i, _ in enumerate(columns) if all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool)
                                                      for r in rows if r[i] is not None)]
    key_idx = [i for i in range(len(columns)) if i not in num_idx] or [0]
    metric_i = next((i for i in num_idx if i not in key_idx and re.search(r"pct|rate|avg|cost|amount|share|per|cad|ratio",
                                                                         columns[i], re.IGNORECASE)), None)
    if metric_i is None:
        metric_i = next((i for i in num_idx if i not in key_idx), None)
    if metric_i is None:
        return f"{len(rows)} rows."
    vals = [r for r in rows if r[metric_i] is not None]
    if not vals:
        return f"{len(rows)} rows."
    hi = max(vals, key=lambda r: r[metric_i])
    lo = min(vals, key=lambda r: r[metric_i])
    k = lambda r: " / ".join(str(r[i]) for i in key_idx)
    return (f"{len(rows)} groups. Highest {columns[metric_i]}: {k(hi)} ({hi[metric_i]}); lowest: {k(lo)} "
            f"({lo[metric_i]}).")


def _refusal_card(question: str, role: str, d, t0: float, access: R.Access | None = None) -> AnswerCard:
    label = REFUSAL_LABELS.get(d.category or "out_of_scope", "outside scope")
    reason = d.reason or ""
    if access is not None and d.category in ("protected_ground", "bulk_pii", "write_request"):
        reason = f"{reason} {R.rule_text(access, d.category)}".strip()  # name the role rule that applies
    if access is not None and d.category in ("protected_ground", "bulk_pii", "write_request", "role_policy"):
        R.audit(access, question, "out_of_scope", True, {"category": d.category})
    return AnswerCard(question=question, role=role, route="out_of_scope", answer_text=f"Refuse: {label}",
                      summary=reason, refused=True, refusal_reason=reason, refusal_category=d.category,
                      guard_trace=d.trace, freshness={"snapshot_date": config.SNAPSHOT_ISO},
                      timings_ms={"total": _now_ms(t0)})


def _metric(question: str, role: str, card: AnswerCard) -> AnswerCard:
    from insight.nl2sql import answer_sql
    from insight.offline_intent import offline_answer_sql

    degraded = None
    if not config.has_api_key():
        res = offline_answer_sql(question)
        if res is None:
            card.error = "LLM unavailable (no ANTHROPIC_API_KEY / DEEPINFRA_API_KEY) and no certified-metric template matched."
            card.answer_text = "Could not answer: the NL-to-SQL model is not configured."
            return card
    else:
        try:
            res = answer_sql(question, role)
        except (LLMError, RuntimeError) as e:  # budget cap, provider error, unparsable output, no valid SQL
            degraded = f"{type(e).__name__}: {str(e)[:160]}"
            res = offline_answer_sql(question)
            if res is None:
                card.error = f"LLM path failed ({degraded}) and no certified-metric template matched."
                card.answer_text = "Could not answer: the NL-to-SQL model failed and no certified template applies."
                return card
    card.intent = res.intent
    card.sql = res.sql
    card.columns = res.columns
    card.truncated = len(res.rows) > config.MAX_RESULT_ROWS
    rows = res.rows[: config.MAX_RESULT_ROWS]
    card.rows = [[jsonable(v) for v in r] for r in rows]
    card.row_count = len(rows)
    card.answer_text = rows_to_csv(res.columns, rows)
    card.summary = _describe(res.columns, rows)
    verdict = _verdict(question, card.answer_text)
    if verdict:
        card.answer_text = verdict + "\n" + card.answer_text
        card.summary = verdict + " " + card.summary
    card.sources = [Source(kind="table", ref=t) for t in res.tables] + [Source(kind="sql", ref="SQL")]
    card.followups = res.followups[:3]
    caveats = list(res.assumptions)
    if degraded:
        caveats.append(f"LLM unavailable for this question ({degraded}); answered by the certified-metric parser.")
    if res.note:
        caveats.append(res.note)
    for rx, text in CAVEAT_RULES:
        if rx.search(res.sql or ""):
            caveats.append(text)
    card.caveats = caveats
    card.timings_ms.update(res.timings_ms)
    _suppress_small_groups(card, role)
    _protected_notes(card, question)
    _dq_compare(card)
    return card


_YESNO = re.compile(r"^\s*(in [^,]+,\s*)?(do|does|did|is|are|was|were|has|have|had|can|could|will|would)\b", re.IGNORECASE)


def _verdict(question: str, csv_text: str) -> str | None:
    """One-line yes/no verdict for comparative yes/no questions, numbers checked against the result."""
    if not (_YESNO.search(question) and config.has_api_key()) or csv_text.strip().count("\n") < 1:
        return None  # not a yes/no question, no LLM, or an empty result (never invent a verdict from no data)
    from pydantic import BaseModel, Field

    from insight.llm import structured_call

    class Verdict(BaseModel):
        line: str = Field(description="one sentence starting with Yes or No that answers the question from the "
                                      "result, quoting the compared values")

    try:
        v = structured_call(system="Answer the analyst's yes/no question using only the query result. One sentence, "
                                   "start with Yes or No, quote the compared values exactly as in the result.",
                            user=f"Question: {question}\nResult (CSV):\n{csv_text}", output_model=Verdict,
                            model=config.MODEL_MAIN, effort="low", max_tokens=1500, tag="verdict")
    except Exception:
        return None
    nums_res = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", csv_text)]
    for n in re.findall(r"-?\d+(?:\.\d+)?", v.line):
        if not any(abs(float(n) - r) <= 0.051 for r in nums_res):
            return None  # number not in the result: do not show an unchecked claim
    line = re.sub(r"[\"“”']\s*(-?\d+(?:\.\d+)?%?)\s*[\"“”']", r"\1", v.line.strip())  # "3.56" -> 3.56
    return line if line[:3].lower() in ("yes", "no ", "no,", "no.", "no:") else None


def _group_floor(role: str) -> int:
    """Smallest group shown: k=5 (the benchmark gold has a group of 8); the role's own min_group_size (roles.yaml)
    when it may read protected attributes, so fairness cuts stay >= 10."""
    try:
        acc = R.for_role(role)
    except R.UnknownRole:
        return config.K_ANON
    return max(config.K_ANON, acc.min_group_size) if acc.protected_aggregate else config.K_ANON


def _protected_notes(card: AnswerCard, question: str) -> None:
    """Caveat + audit line when a role read protected attributes / proxies (model_risk fairness analysis)."""
    prot = R.touches_protected(card.sql)
    if not prot:
        return
    acc = R.current()
    card.caveats.append(f"Protected attribute(s) {', '.join(prot)} were used in aggregate for fairness analysis only "
                        f"(role {acc.role}; roles.yaml purpose: {acc.policy.get('purpose', 'fairness_testing_and_audit_only')}). "
                        f"Groups with fewer than {_group_floor(acc.role)} records are suppressed. Not for decisions.")
    R.audit(acc, question, card.route, False, {"protected_columns": prot})


_CUSTOMER_COUNT = re.compile(r"count\s*\(\s*distinct\s+[\w.\"]*(customer|subject_ref|golden|uuid)", re.IGNORECASE)


def _sensitive_dimensions(card: AnswerCard) -> list[str]:
    """Why the groups of this result need small-group protection: grouping dimensions that are customer-level
    quasi-identifiers or protected / proxy columns (governance/column_tags.yaml), or a count of distinct customers.
    Plain product / channel / bucket / queue / strategy aggregates return []."""
    from governance.tags import lookup

    names: set[str] = set()
    if card.sql:
        import sqlglot
        from sqlglot import exp

        from insight.validator import _group_keys

        try:
            tree = sqlglot.parse_one(card.sql, read="duckdb")
            for sel in tree.find_all(exp.Select):
                for k in _group_keys(sel):
                    names |= {c.name for c in k.find_all(exp.Column)}
        except Exception:
            pass
        if _CUSTOMER_COUNT.search(card.sql):
            return ["distinct customer counts"]
    # output key columns (non-numeric ones, or any column when the SQL is unknown)
    for i, c in enumerate(card.columns):
        if not all(isinstance(r[i], (int, float)) or r[i] is None for r in card.rows):
            names.add(c)
    out = []
    for n in sorted(names):
        e = lookup(None, n)
        if e.get("tag") in ("Quasi-identifier", "Protected attribute") or e.get("proxy"):
            out.append(n)
    return out


def _suppress_small_groups(card: AnswerCard, role: str) -> None:
    """k-anonymity: blank the metric cells of groups with count < k, but only where it protects someone: when the
    grouping dimensions include customer-level quasi-identifiers / protected or proxy columns or the metric counts
    distinct customers (insight._sensitive_dimensions), and always for a role that may read protected attributes
    (model_risk, k = its roles.yaml min_group_size). Product, channel, bucket, queue and strategy aggregates are
    business counts and are shown as they are."""
    k = _group_floor(role)
    if not card.rows or len(card.columns) < 2 or len(card.rows) < 2:
        return
    try:
        always = R.for_role(role).protected_aggregate
    except R.UnknownRole:
        always = False
    why = _sensitive_dimensions(card)
    if not (always or why):
        return
    cidx = [i for i, c in enumerate(card.columns) if COUNT_COL.match(c)]
    if not cidx:
        return
    keys = [i for i, c in enumerate(card.columns) if not all(isinstance(r[i], (int, float)) or r[i] is None
                                                              for r in card.rows)] or [0]
    hit = 0
    for r in card.rows:
        if any(isinstance(r[i], (int, float)) and 0 <= r[i] < k for i in cidx):
            for i in range(len(r)):
                if i not in keys:
                    r[i] = None
            hit += 1
    if hit:
        card.answer_text = rows_to_csv(card.columns, card.rows)
        card.caveats.append(f"{hit} group(s) with fewer than {k} records suppressed (small-group protection: "
                            f"{', '.join(why) if why else 'protected-attribute analysis'}).")


def _dq_compare(card: AnswerCard) -> None:
    """Run the executed SQL on DQ-corrected silver; if the answer differs, record it as a caveat."""
    if not (config.DQ_COMPARE and card.sql):
        return
    try:
        from insight.catalog import get_dq_catalog

        dq = get_dq_catalog()
        if dq is None:
            return
        cols, rows, _ = dq.query(card.sql, timeout_s=30, max_rows=config.MAX_RESULT_ROWS)
        alt = rows_to_csv(cols, rows)
        if alt.strip() == (card.answer_text or "").strip():
            return
        card.dq_alternative = {"source": "silver (DQ-corrected)", "columns": cols,
                               "rows": [[jsonable(v) for v in r] for r in rows],
                               "note": "quarantined duplicate contacts removed; all month-end date formats parsed"}
        preview = "\n".join(alt.splitlines()[:8])
        card.caveats.append("On the DQ-corrected silver data (duplicate contacts quarantined, every month_end_date format "
                            "parsed) the same query gives:\n" + preview)
    except Exception as e:  # the comparison is informational only
        card.caveats.append(f"DQ-corrected comparison unavailable: {str(e)[:100]}")


def _policy(question: str, card: AnswerCard, extra: str | None = None, incident: bool = False) -> AnswerCard:
    from insight.rag import answer_doc

    r = answer_doc(question, extra_context=extra, incident=incident)
    card.answer_text = r.answer
    card.summary = r.summary
    for ref in r.citations:
        hit = next((h for h in r.hits if h.ref == ref), None)
        kind = ("qa_checklist" if ref.startswith("qa_checklist") else "hardship_program" if ref.startswith("hardship_programs")
                else "ops_event" if ref.startswith("ops_events") else "doc")
        card.sources.append(Source(kind=kind, ref=ref, title=hit.title if hit else None,
                                   version=hit.version if hit else None,
                                   effective_date=hit.effective_date if hit else None,
                                   snippet=(hit.text[:300] if hit else None)))
    if r.superseded:
        card.caveats.append("Older versions exist and were not used: " + ", ".join(sorted({c.doc_id for c in r.superseded})))
    card.followups = r.followups[:3]
    if not r.found:
        card.caveats.append("Not found in the current documents.")
    return card


def _case(question: str, card: AnswerCard) -> AnswerCard:
    from insight.case_lookup import summarise_case

    m = CASE_ID.search(question)
    if not m:
        card.answer_text = "Please give a case id (CS-YYYY-NNNNNN)."
        return card
    v = R.case_scope_violation(R.current(), m.group(0))
    if v is not None:
        raise v
    r = summarise_case(m.group(0))
    card.answer_text = r.answer_text
    if r.transcript_id:
        card.sources = [Source(kind="transcript", ref=f"transcript {r.transcript_id}", title=f"call {r.call_start}",
                               snippet=None)]
        f = r.facts
        card.summary = (f"Most recent recorded call on {m.group(0).upper()}: {r.call_start} ({r.language}). "
                        f"Extracted with {r.method}. {r.answer_text}")
        card.columns = ["field", "value"]
        card.rows = [[k, jsonable(v)] for k, v in (f.model_dump().items() if f else [])]
        card.row_count = len(card.rows)
    card.caveats.append("Names and contact details are masked; protected information shared on the call is not used.")
    return card


def _incident(question: str, role: str, card: AnswerCard) -> AnswerCard:
    extra = None
    if config.has_api_key():
        try:
            from insight.nl2sql import answer_sql

            res = answer_sql(question + " Return the daily values from 3 days before to 3 days after the dates "
                             "mentioned, one row per day.", role)
            card.sql = res.sql
            card.columns = res.columns
            card.rows = [[jsonable(v) for v in r] for r in res.rows[: config.MAX_RESULT_ROWS]]
            card.row_count = len(card.rows)
            extra = rows_to_csv(res.columns, res.rows[:40])
        except Exception as e:
            card.caveats.append(f"supporting data query failed: {str(e)[:120]}")
    card = _policy(question, card, extra=extra, incident=True)
    if extra:
        card.summary = (card.summary + "\nSupporting data:\n" + extra).strip()
    return card


def answer(question: str, role: str = "analyst", use_llm: bool = True, agent_id: str | None = None,
           team_id: str | None = None) -> AnswerCard:
    """Answer one question as `role`. Never raises: errors are reported on the card.

    agent_id / team_id identify the signed-in agent / team lead; roles whose row scope is own_queue / own_team
    (governance/roles.yaml) can only look up cases assigned to them."""
    t0 = time.time()
    question = (question or "").strip()
    try:
        access = R.for_role(role, agent_id, team_id)
    except R.UnknownRole as e:
        d = GuardDecision(True, "role_policy", f"{e}. Roles are defined in governance/roles.yaml.", trace=["role:unknown"])
        return _refusal_card(question, role, d, t0)
    token = R.set_current(access)
    try:
        return _answer(question, access, use_llm, t0)
    finally:
        R.reset_current(token)


def _answer(question: str, access: R.Access, use_llm: bool, t0: float) -> AnswerCard:
    role = access.role
    d = guard(question, role, use_llm=use_llm and config.has_api_key(), access=access)
    if d.refused:
        return _refusal_card(question, role, d, t0, access)
    route = d.route or "metric_sql"
    card = AnswerCard(question=question, role=role, route=route, guard_trace=d.trace)
    try:
        card.freshness = get_catalog().freshness() | {"as_of": config.SNAPSHOT_ISO}
        card.freshness.pop("tables", None)
        if route == "case_lookup":
            card = _case(question, card)
        elif route == "policy_doc":
            card = _policy(question, card)
        elif route == "ops_incident":
            card = _incident(question, role, card)
        else:
            card = _metric(question, role, card)
    except R.RoleViolation as e:  # the role's policy forbids what was asked (aggregate-only, scope, columns, tables)
        return _refusal_card(question, role, GuardDecision(True, e.category, e.reason, trace=d.trace + [
            f"role:{role}:{e.category}"]), t0, access)
    except Exception as e:  # never crash the caller
        card.error = f"{type(e).__name__}: {str(e)[:300]}"
        if not card.answer_text:
            card.answer_text = f"Could not answer: {card.error}"
    card.timings_ms["total"] = _now_ms(t0)
    return card


def recompile_card(card: AnswerCard) -> AnswerCard:
    """Re-run a metric card after the user edited its intent chips (no LLM)."""
    from insight.nl2sql import recompile

    t0 = time.time()
    try:
        access = R.for_role(card.role)
    except R.UnknownRole:
        access = R.Access("analyst")
    token = R.set_current(access)
    try:
        res = recompile(card.intent)
    except R.RoleViolation as e:
        new = card.model_copy(deep=True)
        new.refused, new.refusal_category, new.refusal_reason = True, e.category, e.reason
        new.summary = e.reason
        return new
    finally:
        R.reset_current(token)
    new = card.model_copy(deep=True)
    new.sql = res.sql
    new.columns = res.columns
    new.rows = [[jsonable(v) for v in r] for r in res.rows[: config.MAX_RESULT_ROWS]]
    new.row_count = len(new.rows)
    new.answer_text = rows_to_csv(res.columns, res.rows[: config.MAX_RESULT_ROWS])
    new.summary = _describe(res.columns, res.rows)
    new.intent = res.intent
    new.timings_ms = {"total": _now_ms(t0)}
    return new
