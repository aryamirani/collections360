"""Policy / document RAG: BM25 over document sections, QA checklist items and hardship programmes.

Only current documents are indexed for answering: effective_date <= snapshot and not superseded
(reference_documents.superseded_by). Superseded versions are indexed separately so the answer
card can warn "an older version said X" -- they are never cited. French versions are kept only
when there is no English version of the same document (e.g. the Québec annex).

Citations use the reference style of the benchmark: "POL-COLL-001 §5.2", "FAQ-COLL-001 Q2",
"qa_checklist item 7", "HPT-2026" (documents without numbered sections are cited by doc id).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from insight import config
from insight.catalog import get_catalog

STOP = set(["a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "and", "or", "is", "are", "be", "was", "were", "it", "its", "this", "that", "with", "as", "from", "not", "no", "yes", "any", "all", "can", "may", "must", "should", "will", "do", "does", "did", "we", "our", "us", "you", "your", "they", "their", "them", "i", "me", "my", "what", "which", "who", "whom", "how", "when", "where", "why", "there", "here", "than", "then", "so", "if", "about", "into", "over", "under", "also", "only", "per", "each"])

AUTHORITY = {"policy": 0, "procedure": 1, "hardship_programme_terms": 2, "regulatory_summary": 3, "call_script": 4,
             "data_contract": 5, "incident_report": 6, "release_note": 6, "faq": 8, "qa_checklist": 2,
             "hardship_program": 2, "ops_event": 6}

SYNONYMS = {
    "dncl": "national do not call list", "ptp": "promise to pay", "proposal": "consumer proposal insolvency stay",
    "bankruptcy": "insolvency stay proceedings", "casl": "casl express consent marketing", "fee": "fees",
    "hours": "reduced hours hardship", "cut": "reduced hardship", "sue": "legal action", "attempts": "call attempts frequency",
    "grace": "grace period kept broken", "vulnerable": "vulnerable customers vulnerability", "french": "language french",
    "dialer": "dialer outage call capacity", "dispute": "dispute late-fee", "disputes": "dispute late-fee",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9§.]+", text.lower().replace("-", " "))
    out = []
    for w in words:
        w = w.strip(".")
        if not w or w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@dataclass
class Chunk:
    ref: str
    doc_id: str
    kind: str
    title: str
    text: str
    doc_type: str
    version: str = ""
    effective_date: str = ""
    language: str = "EN"
    current: bool = True
    superseded_by: str | None = None
    tokens: list[str] = field(default_factory=list)


def _base_id(doc_id: str) -> str:
    return re.sub(r"-(V\d+(\.\d+)*|FR|EN)$", "", doc_id, flags=re.IGNORECASE)


def _split_sections(md: str) -> list[tuple[str | None, str, str]]:
    """[(section_id, heading, body)] from a markdown doc. FAQ questions become Q1..Qn."""
    md = re.sub(r"^>.*$", "", md, flags=re.MULTILINE)  # synthetic-document banner
    out: list[tuple[str | None, str, str]] = []
    if re.search(r"^## ", md, re.MULTILINE):
        parts = re.split(r"^## ", md, flags=re.MULTILINE)
        for p in parts[1:]:
            head, _, body = p.partition("\n")
            m = re.match(r"(§[\d.]+)\s*(.*)", head.strip())
            sid = m.group(1) if m else None
            out.append((sid, head.strip(), body.strip()))
        return out
    qs = re.split(r"^\*\*(Q\d+)\.\s*", md, flags=re.MULTILINE)
    if len(qs) > 1:
        for i in range(1, len(qs), 2):
            q_id = qs[i]
            body = qs[i + 1].strip()
            head, _, rest = body.partition("**")
            out.append((q_id, head.strip(), (head + " " + rest).strip()))
        return out
    body = re.sub(r"^#.*$", "", md, flags=re.MULTILINE).strip()
    out.append((None, "", body))
    return out


@lru_cache(maxsize=1)
def build_index() -> dict:
    cat = get_catalog()
    docs = cat.query(
        "SELECT doc_id, doc_type, title, language, version, CAST(effective_date AS VARCHAR), superseded_by, file_path, "
        "related_incident_id FROM reference_documents ORDER BY doc_id")[1]
    en_bases = {_base_id(d[0]) for d in docs if d[3] == "EN"}
    chunks: list[Chunk] = []
    for doc_id, dtype, title, lang, ver, eff, sup, path, _inc in docs:
        p = config.RAW_FILES / path
        if not p.exists():
            continue
        if lang != "EN" and _base_id(doc_id) in en_bases:
            continue  # French copy of an English document: the English version is cited
        md = p.read_text()
        current = not sup and (eff or "0000") <= config.SNAPSHOT_ISO
        for sid, head, body in _split_sections(md):
            ref = f"{doc_id} {sid}" if sid else doc_id
            text = f"{title}. {head}. {body}"
            chunks.append(Chunk(ref=ref, doc_id=doc_id, kind="doc", title=title, text=text, doc_type=dtype,
                                version=ver, effective_date=eff or "", language=lang, current=current,
                                superseded_by=sup, tokens=[]))
    # QA checklist items
    for r in cat.query("SELECT item_no, item_name, pass_criteria, fail_examples, applies_when, critical_flag, version "
                       "FROM qa_checklist ORDER BY item_no")[1]:
        text = (f"QA checklist item {r[0]}: {r[1]}. Pass criteria: {r[2]}. Fail example: {r[3]}. Applies when: {r[4]}. "
                f"Critical: {r[5]}.")
        chunks.append(Chunk(ref=f"qa_checklist item {r[0]}", doc_id="qa_checklist", kind="qa_checklist",
                            title="Call QA checklist", text=text, doc_type="qa_checklist", version=r[6] or ""))
    # hardship programmes (current versions only)
    for r in cat.query(
        "SELECT program_id, program_name, product_types, policy_section, description, max_dpd, requires_income_evidence, "
        "payment_reduction_pct, duration_months, approver_level, CAST(effective_from AS VARCHAR), CAST(effective_to AS VARCHAR), "
        "version, excludes_insolvency FROM hardship_programs ORDER BY program_id, effective_from")[1]:
        current = (r[10] or "") <= config.SNAPSHOT_ISO <= (r[11] or "9999")
        text = (f"Hardship programme {r[0]} ({r[1]}), products {r[2]}, POL-COLL-004 {r[3]}: {r[4]}. Max DPD {r[5]}; "
                f"income evidence required: {r[6]}; payment reduction share: {r[7]}; duration months: {r[8]}; "
                f"approver: {r[9]}; excludes insolvency: {r[13]}; version {r[12]} effective {r[10]} to {r[11]}.")
        chunks.append(Chunk(ref=f"hardship_programs {r[0]}", doc_id="hardship_programs", kind="hardship_program",
                            title=r[1], text=text, doc_type="hardship_program", version=r[12] or "",
                            effective_date=r[10] or "", current=current))
    # operational events
    for r in cat.query("SELECT event_id, event_type, system, CAST(start_ts AS VARCHAR), CAST(end_ts AS VARCHAR), severity, "
                       "description, affected_tables, affected_customers_est, reference_doc_id FROM ops_events")[1]:
        text = (f"Operational event {r[0]} ({r[1]}, {r[2]}, {r[5]}) from {r[3]} to {r[4]} ET: {r[6]}. Affected tables "
                f"{r[7]}; ~{r[8]} customers; reference {r[9]}.")
        chunks.append(Chunk(ref=f"ops_events {r[0]}", doc_id="ops_events", kind="ops_event", title=r[1], text=text,
                            doc_type="ops_event"))
    for c in chunks:
        c.tokens = tokenize(c.text)
    cur = [c for c in chunks if c.current]
    old = [c for c in chunks if not c.current]
    return {"current": cur, "superseded": old,
            "bm25_current": BM25Okapi([c.tokens for c in cur]),
            "bm25_superseded": BM25Okapi([c.tokens for c in old]) if old else None}


def _expand(q: str) -> list[str]:
    toks = tokenize(q)
    extra = []
    for t in toks:
        if t in SYNONYMS:
            extra += tokenize(SYNONYMS[t])
    return toks + extra


def search(question: str, k: int = 10, kinds: set[str] | None = None,
           doc_types: set[str] | None = None) -> list[tuple[Chunk, float]]:
    idx = build_index()
    q = _expand(question)
    scores = idx["bm25_current"].get_scores(q)
    ranked = sorted(zip(idx["current"], scores), key=lambda x: -x[1])
    if kinds:
        ranked = [r for r in ranked if r[0].kind in kinds]
    if doc_types:
        ranked = [r for r in ranked if r[0].doc_type in doc_types]
    return [r for r in ranked[:k] if r[1] > 0]


def search_superseded(question: str, k: int = 3) -> list[tuple[Chunk, float]]:
    idx = build_index()
    if idx["bm25_superseded"] is None:
        return []
    scores = idx["bm25_superseded"].get_scores(_expand(question))
    ranked = sorted(zip(idx["superseded"], scores), key=lambda x: -x[1])
    return [r for r in ranked[:k] if r[1] > 1.0]


class DocAnswer(BaseModel):
    found: bool = Field(description="false when the passages do not answer the question")
    answer: str = Field(description="concise answer with the key facts (numbers, durations, yes/no first); "
                                    "no citations inside; 'Not found in the current policy documents.' when not found")
    citations: list[str] = Field(description="refs of the passages used, exactly as given, most authoritative first")
    summary: str = Field(description="2-4 sentence explanation for the analyst, may mention superseded/conflicting docs")
    followups: list[str] = Field(description="2 short follow-up questions")


DOC_SYSTEM = f"""You answer questions from Maple Bank collections staff using ONLY the passages provided.
Today is {config.SNAPSHOT_ISO}. All passages marked CURRENT are in force; passages marked SUPERSEDED are older
versions shown only so you can avoid them: never use or cite them.
Authority when passages disagree: policy > procedure > hardship programme terms / hardship_programs > regulatory
summary > call script > FAQ. The FAQ can be outdated: if it conflicts with a policy, the policy wins and you cite the
policy (cite the FAQ only when it agrees).
Write `answer` as the shortest complete statement of the key facts, the way a policy expert would answer in one or
two sentences: start with Yes/No for yes/no questions; give exact numbers, durations, limits and conditions; for
"what should the agent do" give the required steps in order. Do not pad with background.
`citations`: the refs (exactly as written in the passage headers, e.g. "POL-COLL-001 §5.2", "FAQ-COLL-001 Q2",
"qa_checklist item 7", "HPT-2026") of every passage that supports the answer, most authoritative first. Include a
hardship-programme terms document or QA checklist item when it states the same rule.
If the passages do not contain the answer, set found=false and say it is not found; do not use outside knowledge."""


def _passages_text(hits: list[tuple[Chunk, float]], old: list[tuple[Chunk, float]]) -> str:
    lines = []
    for c, _s in hits:
        meta = f"{c.doc_type}" + (f", v{c.version}" if c.version else "") + (f", effective {c.effective_date}" if c.effective_date else "")
        lines.append(f"[{c.ref}] CURRENT ({meta}) {c.text}")
    for c, _s in old:
        lines.append(f"[{c.ref}] SUPERSEDED by {c.superseded_by} (v{c.version}) -- do not use: {c.text}")
    return "\n\n".join(lines)


@dataclass
class RagResult:
    answer: str
    citations: list[str]
    summary: str
    found: bool
    hits: list[Chunk]
    superseded: list[Chunk]
    followups: list[str] = field(default_factory=list)
    method: str = "llm"


INCIDENT_TYPES = {"incident_report", "release_note", "ops_event", "data_contract"}


def answer_doc(question: str, k: int = 10, extra_context: str | None = None, incident: bool = False) -> RagResult:
    hits = search(question, k=k, doc_types=INCIDENT_TYPES if incident else None)
    if incident:
        hits = hits + [h for h in search(question, k=4) if h[0].doc_type not in INCIDENT_TYPES]
    old = search_superseded(question)
    # always give the model the hardship-programme terms and checklist neighbours of what we retrieved
    if config.has_api_key():
        from insight.llm import structured_call

        user = f"Question: {question}\n\nPassages:\n{_passages_text(hits, old)}"
        if extra_context:
            user += f"\n\nAdditional data:\n{extra_context}"
        try:
            out = structured_call(system=DOC_SYSTEM, user=user, output_model=DocAnswer, model=config.MODEL_MAIN,
                                  effort=config.EFFORT_DOCS, max_tokens=4000, tag="rag")
            valid = {c.ref for c, _ in hits}
            cites = [c for c in out.citations if c in valid] or [c for c in out.citations if c.split()[0] in
                                                                  {h.doc_id for h, _ in hits}]
            return RagResult(out.answer.strip(), cites, out.summary.strip(), out.found, [c for c, _ in hits],
                             [c for c, _ in old], list(out.followups), "llm")
        except Exception as e:  # fall through to extractive
            err = str(e)[:200]
    else:
        err = "no API key"
    if not hits:
        return RagResult("Not found in the current policy documents.", [], "No matching passage.", False, [], [], [],
                         "extractive")
    return _extractive(question, hits, old, err, incident)


def _extractive(question, hits, old, err, incident=False) -> RagResult:
    """No-LLM answer: the best-matching sentences of the most authoritative top passages."""
    q = set(_expand(question))
    top_score = hits[0][1]
    pool = [h for h in hits[:6] if h[1] >= 0.35 * top_score and (incident or h[0].doc_type != "faq")] or hits[:1]
    best = []
    for c, sc in pool:
        body = c.text.split(". ", 2)[-1] if c.kind == "doc" else c.text
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*])", body):
            toks = set(tokenize(sent))
            if not toks:
                continue
            overlap = len(q & toks) / (len(q) or 1)
            best.append((overlap - 0.03 * AUTHORITY.get(c.doc_type, 9), sent.strip(), c))
    best.sort(key=lambda x: -x[0])
    chosen = best[:2] if best else []
    answer = re.sub(r"\*\*|`", "", " ".join(s for _, s, _ in chosen))[:500] or pool[0][0].text[:400]
    refs = []
    for _, _, c in chosen:
        if c.ref not in refs:
            refs.append(c.ref)
    for c, sc in pool[:3]:
        if c.ref not in refs and sc >= 0.6 * top_score and len(refs) < 3:
            refs.append(c.ref)
    refs.sort(key=lambda r: AUTHORITY.get(next((c.doc_type for c, _ in hits if c.ref == r), "faq"), 9))
    return RagResult(answer, refs, f"Extractive answer ({err}).", True, [c for c, _ in hits], [c for c, _ in old], [],
                     "extractive")


def index_stats() -> dict:
    idx = build_index()
    return {"current_chunks": len(idx["current"]), "superseded_chunks": len(idx["superseded"]),
            "refs": [c.ref for c in idx["current"]][:80]}


if __name__ == "__main__":
    print(json.dumps(index_stats(), indent=1))
