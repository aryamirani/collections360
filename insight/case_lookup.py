"""Case look-up: summarise the most recent recorded call on a case.

1. find the case's transcripts in call_transcripts, take the latest by call_start_ts
2. load the JSON turns and mask PII (customer/agent names, phones, emails; [PII]/[PCI] stay)
3. extract call facts (hardship level + reason, promise amount/date, dispute type, complaint,
   insolvency mention, cease request, next step) -- with the LLM (structured output, few-shot
   from the organisers' public transcript labels) when a key is set, else with rules
4. render the facts with one fixed template, the style of the labelled call summaries:
   "Customer reports illness; promised $95 on 14 Oct; next step: hardship plan review."
The rendered sentence is the benchmark answer; sources = "transcript <id>".
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from insight import config
from insight.catalog import get_catalog

REASON_PHRASE = {
    "reduced_income": "reduced hours / income", "job_loss": "job loss", "separation": "separation",
    "illness": "illness", "rate_reset": "payment increase after rate reset", "disaster_evacuation": "evacuation (disaster)",
    "disability": "disability", "ei_waiting": "waiting for EI", "bereavement": "bereavement",
    "strike_lockout": "strike / lockout",
}
REASONS = list(REASON_PHRASE) + ["other"]
NEXT_STEPS = ["send_payment_link", "hardship_plan_review", "escalate_supervisor", "dispute_investigation",
              "stop_contact", "call_back"]
DISPUTE_TYPES = ["late_fee", "billing_error", "payment_not_applied", "fraud", "merchant"]


class CallFacts(BaseModel):
    hardship: str = Field(description="none | possible | clear (clear = customer states a concrete hardship cause)")
    reason: str | None = Field(description="hardship reason code when hardship is clear: " + ", ".join(REASONS))
    dispute_type: str | None = Field(description="null or one of " + ", ".join(DISPUTE_TYPES))
    ptp_amount: float | None = Field(description="amount the customer agreed to pay (the agent's read-back), else null")
    ptp_date: str | None = Field(description="promise date yyyy-mm-dd, else null")
    complaint: bool = Field(description="customer wants to make a complaint")
    insolvency: bool = Field(description="customer mentions a consumer proposal or bankruptcy")
    cease_request: bool = Field(description="customer asks the bank to stop contacting/calling them")
    next_step: str = Field(description="one of " + ", ".join(NEXT_STEPS))


@dataclass
class CaseResult:
    case_id: str
    transcript_id: str | None
    answer_text: str
    facts: CallFacts | None
    call_start: str | None = None
    language: str | None = None
    turns_masked: list[dict] = field(default_factory=list)
    method: str = "rules"
    found: bool = True


# ---------------------------------------------------------------- render
def _fmt_date(iso: str | None) -> str | None:
    if not iso:
        return None
    try:
        d = dt.date.fromisoformat(iso[:10])
    except ValueError:
        return iso
    return f"{d.day} {d.strftime('%b')}"


def render(f: CallFacts) -> str:
    parts: list[str] = []
    if f.hardship == "clear" and f.reason in REASON_PHRASE:
        parts.append(f"Customer reports {REASON_PHRASE[f.reason]}")
    elif f.hardship in ("possible", "clear"):
        parts.append("Customer indicates finances are tight")
    if f.dispute_type:
        parts.append(f"disputes {f.dispute_type.replace('_', ' ')}")
    if f.ptp_amount is not None and f.ptp_amount > 0:
        amt = round(float(f.ptp_amount))
        date = _fmt_date(f.ptp_date)
        parts.append(f"promised ${amt:,}" + (f" on {date}" if date else ""))
    elif not parts:
        parts.append("No commitment made")
    if f.complaint:
        parts.append("wants to complain")
    if f.insolvency:
        parts.append("mentions consumer proposal / bankruptcy")
    if f.cease_request:
        parts.append("asked to stop contact")
    parts.append(f"next step: {f.next_step.replace('_', ' ')}")
    return "; ".join(parts) + "."


# ---------------------------------------------------------------- PII masking
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_DOB = re.compile(r"\b((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2},? (19|20)\d{2}|\d{1,2} (janv|févr|mars|"
                  r"avr|mai|juin|juil|août|sept|oct|nov|déc)[a-zé]*\.? (19|20)\d{2}|(19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}|"
                  r"\d{1,2}[-/]\d{1,2}[-/](19|20)\d{2})\b", re.IGNORECASE)
_PHONE = re.compile(r"(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_SPEAK_WITH = re.compile(r"((?:speak|talk) (?:with|to)|parler (?:à|avec)|joindre) ([A-ZÀ-Ý][\w'’-]+(?: [A-ZÀ-Ý][\w'’-]+){0,2})")
_THIS_IS = re.compile(r"((?:this is|it's|ici|c'est)) ([A-ZÀ-Ý][a-zà-ÿ]+)(?= (?:calling|with|from|de la|de))")


def mask_text(text: str, names: list[str] | None = None) -> str:
    t = _EMAIL.sub("[EMAIL]", text)
    t = _DOB.sub("[DATE]", t)
    t = _PHONE.sub("[PHONE]", t)
    t = _SPEAK_WITH.sub(lambda m: f"{m.group(1)} [CUSTOMER]", t)
    t = _THIS_IS.sub(lambda m: f"{m.group(1)} [AGENT]", t)
    for n in names or []:
        if n and len(n) > 1:
            t = re.sub(rf"\b{re.escape(n)}\b", "[NAME]", t)
    return t


def _customer_names(crm_id: str | None) -> list[str]:
    if not crm_id:
        return []
    try:
        cur = get_catalog().cursor()
        row = cur.execute(
            "SELECT first_name, last_name, preferred_name, middle_name FROM src.customers WHERE crm_customer_id = ? LIMIT 1",
            [crm_id]).fetchone()
        cur.close()
        return [x for x in (row or []) if isinstance(x, str)]
    except Exception:
        return []


# ---------------------------------------------------------------- rules extractor
_R = lambda p: re.compile(p, re.IGNORECASE)
REASON_RULES = [
    ("disaster_evacuation", _R(r"evacuat|fire|flood|wildfire|house (burned|flooded)|leave our house|staying with family|"
                                r"incendie|inond|évacu")),
    ("rate_reset", _R(r"renew\w* at a higher rate|rate (reset|went up|increase)|payment went up|mortgage renew|"
                      r"hypothèque a été renouvelée|taux plus élevé")),
    ("separation", _R(r"separat|divorc|one income now|split up|séparation|divorce")),
    ("job_loss", _R(r"laid off|lost my job|position was eliminated|unemployed|let go|plant clos|job loss|"
                    r"mis à pied|perdu mon emploi|poste a été aboli|congédi")),
    ("ei_waiting", _R(r"waiting (for|on) (my )?(ei|employment insurance)|\bei\b|assurance[- ]emploi")),
    ("disability", _R(r"disabilit|disabled|injur|accident|invalidit|bless")),
    ("illness", _R(r"sick|illness|hospital|surgery|cancer|treatment|off work|malade|maladie|hôpital|chirurgie")),
    ("reduced_income", _R(r"(hours|shifts)\b.{0,25}\b(cut|reduced|cut back|slashed)|reduced hours|fewer (hours|shifts)|"
                          r"\d days a week|only getting|pay cut|less work|heures.{0,25}(coupées|réduites)|"
                          r"jours par semaine|moins d'heures|income (dropped|went down|was reduced)|reduced income|"
                          r"commission|overtime|making less|earning less|less (money|income) (now|coming)|"
                          r"income is down|hours are down|gagne moins|moins de revenus")),
    ("bereavement", _R(r"passed away|funeral|died|décéd|funérailles")),
    ("strike_lockout", _R(r"\bstrike\b|lockout|lock-out|grève")),
]
POSSIBLE = _R(r"money is tight|budget (has been )?(really )?tight|hard time|struggling|things are hard|tight (this|right)|"
              r"don't have the money|c'est serré|période (très )?difficile|pas l'argent|difficult")
DISPUTE_RULES = [
    ("late_fee", _R(r"late fee|frais de retard")),
    ("payment_not_applied", _R(r"(payment|paid).{0,40}(wasn't|was not|not) applied|already (made a )?pa(id|yment)|"
                               r"paiement.{0,30}(pas été appliqué|pas appliqué)|déjà payé")),
    ("fraud", _R(r"fraud|don't recognize|didn't make (this|that|these)|not my (purchase|transaction)|fraude|"
                 r"je ne reconnais pas")),
    ("billing_error", _R(r"billing error|wrong amount|charged twice|double charged|error on (my )?(bill|statement)|"
                         r"statement is wrong|don't add up|don't agree with (that|the|this) (charge|amount|balance)|"
                         r"erreur de facturation|relevé est erroné|ne concordent pas|pas d'accord avec (ce|les) (frais|montant)")),
]
COMPLAINT = _R(r"complain|complaint|plainte")
INSOLVENCY = _R(r"consumer proposal|bankrupt|trustee|proposition de consommateur|faillite|syndic")
CEASE = _R(r"(stop calling|stop contacting|don't call me|do not call me|stop (the )?calls|arrêtez de m'appeler|"
            r"cessez de m'appeler|ne m'appelez plus)(?! (me )?(every|so|tous|autant|à tout))")
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                         "september", "october", "november", "december"], 1)}
_MONTHS_FR = {"janv": 1, "févr": 2, "fevr": 2, "mars": 3, "avr": 4, "mai": 5, "juin": 6, "juil": 7, "août": 8,
              "aout": 8, "sept": 9, "oct": 10, "nov": 11, "déc": 12, "dec": 12}
_CONFIRM_EN = _R(r"payment of \$([\d,]+(?:\.\d+)?) on (january|february|march|april|may|june|july|august|september|"
                 r"october|november|december) (\d{1,2})")
_CONFIRM_FR = _R(r"paiement de ([\d\s ]+(?:,\d+)?)\s*\$ le (\d{1,2}) (janv|févr|fevr|mars|avr|mai|juin|juil|août|aout|"
                 r"sept|oct|nov|déc|dec)")


_CUST_PTP_EN = _R(r"pay \$?([\d,]+(?:\.\d+)?)\s*(?:on\s+)?(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
                  r"(\d{1,2})\b|the (\d{1,2})(?:st|nd|rd|th)\b)")
_CUST_PTP_FR = _R(r"payer ([\d\s ]+(?:,\d+)?)\s*\$?\s*le (\d{1,2})(?:\s+(janv|févr|fevr|mars|avr|mai|juin|juil|août|aout|sept|oct|"
                  r"nov|déc|dec)\w*)?")
_MON3 = {m[:3]: i for m, i in _MONTHS.items()}


def _next_day(call_date: dt.date | None, day: int) -> tuple[int, int]:
    base = call_date or config.SNAPSHOT_DATE
    y, m = base.year, base.month
    if day <= base.day:
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return y, m


def _ptp_from_customer(cust_text: str, call_date: dt.date | None) -> tuple[float | None, str | None]:
    m = _CUST_PTP_EN.search(cust_text)
    fr = None if m else _CUST_PTP_FR.search(cust_text)
    if not m and not fr:
        return None, None
    try:
        if m:
            amt = float(m.group(1).replace(",", ""))
            if m.group(2):
                mon, day = _MON3[m.group(2).lower()[:3]], int(m.group(3))
                year = (call_date or config.SNAPSHOT_DATE).year
                if call_date and mon < call_date.month - 1:
                    year += 1
            else:
                day = int(m.group(4))
                year, mon = _next_day(call_date, day)
        else:
            amt = float(fr.group(1).replace(" ", "").replace("\u202f", "").replace("\xa0", "").replace(",", "."))
            day = int(fr.group(2))
            if fr.group(3):
                mon = _MONTHS_FR[fr.group(3).lower()]
                year = (call_date or config.SNAPSHOT_DATE).year
                if call_date and mon < call_date.month - 1:
                    year += 1
            else:
                year, mon = _next_day(call_date, day)
        return amt, dt.date(year, mon, day).isoformat()
    except (ValueError, KeyError):
        return None, None


def _ptp_from_turns(agent_text: str, call_date: dt.date | None) -> tuple[float | None, str | None]:
    amt = mon = day = None
    m = _CONFIRM_EN.search(agent_text)
    if m:
        amt = float(m.group(1).replace(",", ""))
        mon, day = _MONTHS[m.group(2).lower()], int(m.group(3))
    else:
        m = _CONFIRM_FR.search(agent_text)
        if m:
            amt = float(m.group(1).replace(" ", "").replace(" ", "").replace("\xa0", "").replace(",", "."))
            mon, day = _MONTHS_FR[m.group(3).lower()], int(m.group(2))
    if amt is None:
        return None, None
    year = call_date.year if call_date else config.SNAPSHOT_DATE.year
    if call_date and mon < call_date.month - 1:
        year += 1
    try:
        return amt, dt.date(year, mon, day).isoformat()
    except ValueError:
        return amt, None


def rules_extract(turns: list[dict], call_date: dt.date | None) -> CallFacts:
    cust = " ".join(t.get("text", "") for t in turns if t.get("speaker") == "customer")
    agent = " ".join(t.get("text", "") for t in turns if t.get("speaker") == "agent")
    reason = None
    for code, rx in REASON_RULES:
        if rx.search(cust):
            reason = code
            break
    hardship = "clear" if reason else ("possible" if POSSIBLE.search(cust) else "none")
    dispute = None
    for code, rx in DISPUTE_RULES:
        if rx.search(cust):
            dispute = code
            break
    amt, date = _ptp_from_turns(agent, call_date)
    if amt is None:
        amt, date = _ptp_from_customer(cust, call_date)
    complaint = bool(COMPLAINT.search(cust))
    insolvency = bool(INSOLVENCY.search(cust))
    cease = bool(CEASE.search(cust))
    if insolvency or cease:
        nxt = "stop_contact"
    elif complaint or re.search(r"transfer(ring)? you|before i transfer|transf[ée]r\w* .{0,20}superviseur|avant de vous "
                                r"transférer", agent, re.IGNORECASE):
        nxt = "escalate_supervisor"
    elif dispute:
        nxt = "dispute_investigation"
    elif hardship == "clear":
        nxt = "hardship_plan_review"
    elif re.search(r"call you back|callback|rappeler", agent + " " + cust, re.IGNORECASE) and amt is None:
        nxt = "call_back"
    else:
        nxt = "send_payment_link"
    return CallFacts(hardship=hardship, reason=reason, dispute_type=dispute, ptp_amount=amt, ptp_date=date,
                     complaint=complaint, insolvency=insolvency, cease_request=cease, next_step=nxt)


# ---------------------------------------------------------------- LLM extractor
EXTRACT_SYSTEM = """You read one collections call transcript (customer names are masked) and extract structured facts.
Definitions:
- hardship: 'clear' when the customer states a concrete cause of financial hardship (reduced hours or income,
  job loss, separation, illness, disability, payment increase after a rate reset, disaster/evacuation, waiting for
  EI, bereavement, strike/lockout); 'possible' when they only say money is tight / it's a hard time; else 'none'.
  Forgetting, travel, payroll timing, bank errors and disputes are not hardship.
- reason: the hardship reason code when hardship is clear (reduced_income covers reduced hours, fewer days, pay cuts).
- dispute_type: late_fee, billing_error, payment_not_applied, fraud or merchant when the customer disputes a charge.
- ptp_amount / ptp_date: the promise to pay the agent reads back ("Just to confirm, a payment of $X on <date>"),
  dated relative to the call date (the promise is after the call). null when there is no agreed promise.
- complaint: the customer says they want to complain. insolvency: mentions a consumer proposal or bankruptcy.
- cease_request: the customer asks the bank to stop calling/contacting them.
- next_step: stop_contact if insolvency or a cease request; escalate_supervisor if a complaint, a refusal that is
  escalated, or the agent transfers to a supervisor; dispute_investigation if a dispute (and no complaint);
  hardship_plan_review if a clear hardship is referred to the hardship team; call_back if a callback is arranged
  and nothing is promised; otherwise send_payment_link.
Facts about protected grounds (origin, family, health details beyond the hardship reason) are not extracted."""

_FEWSHOT: list[dict] | None = None


def _fewshot() -> list[dict]:
    """Six labelled public transcripts (labels/call_transcripts_labels_public_500.csv) as examples."""
    global _FEWSHOT
    if _FEWSHOT is not None:
        return _FEWSHOT
    out: list[dict] = []
    try:
        import pandas as pd

        lab = pd.read_csv(config.LABELS / "call_transcripts_labels_public_500.csv", keep_default_na=False, dtype=str)
        wanted = ["reduced_income", "illness", "job_loss", "dispute", "cease", "possible"]
        used = set()
        for _, r in lab.iterrows():
            j = json.loads(r["summary_gold_json"].replace("NaN", "null"))
            key = ("cease" if r["label_cease_request"] == "true" else
                   "dispute" if r["label_dispute"] == "true" else
                   "possible" if j.get("hardship") == "possible" else j.get("reason"))
            if key in wanted and key not in used:
                path = _transcript_path_for(r["transcript_id"])
                if not path:
                    continue
                doc = json.loads(path.read_text())
                ptp = j.get("ptp") or {}
                facts = CallFacts(
                    hardship=j.get("hardship") or "none",
                    reason=j.get("reason") if j.get("hardship") == "clear" else None,
                    dispute_type=r["label_dispute_type"] or None, ptp_amount=ptp.get("amount"), ptp_date=ptp.get("date"),
                    complaint=r["label_complaint"] == "true", insolvency=r["label_insolvency_mention"] == "true",
                    cease_request=r["label_cease_request"] == "true", next_step=j.get("next_step") or "send_payment_link")
                out.append({"transcript": _turns_text(doc, []), "facts": facts.model_dump_json()})
                used.add(key)
            if len(used) == len(wanted):
                break
    except Exception:
        out = []
    _FEWSHOT = out
    return out


def _transcript_path_for(transcript_id: str):
    try:
        row = get_catalog().query(
            f"SELECT file_path FROM call_transcripts WHERE transcript_id = '{transcript_id}'")[1]
    except Exception:
        return None
    if not row:
        return None
    p = config.RAW_FILES / row[0][0]
    return p if p.exists() else None


def _turns_text(doc: dict, names: list[str]) -> str:
    lines = [f"call_start: {doc.get('call_start_ts')} | direction: {doc.get('direction')} | language: {doc.get('language')}"]
    for t in doc.get("turns", []):
        lines.append(f"{t.get('speaker')}: {mask_text(t.get('text', ''), names)}")
    return "\n".join(lines)


def llm_extract(doc: dict, names: list[str]) -> CallFacts | None:
    if not config.has_api_key():
        return None
    from insight.llm import structured_call

    shots = _fewshot()
    ex = "\n\n".join(f"Example transcript:\n{s['transcript']}\nFacts: {s['facts']}" for s in shots)
    system = [EXTRACT_SYSTEM, ex] if ex else EXTRACT_SYSTEM
    try:
        return structured_call(system=system, user="Transcript:\n" + _turns_text(doc, names), output_model=CallFacts,
                               model=config.MODEL_MAIN, effort=config.EFFORT_DOCS, max_tokens=4000, tag="case_facts")
    except Exception:
        return None


def _clean(f: CallFacts) -> CallFacts:
    if f.hardship not in ("none", "possible", "clear"):
        f.hardship = "none"
    if f.reason not in REASONS:
        f.reason = None
    if f.dispute_type not in DISPUTE_TYPES:
        f.dispute_type = None
    if f.next_step not in NEXT_STEPS:
        f.next_step = "send_payment_link"
    return f


# ---------------------------------------------------------------- entry point
def summarise_case(case_id: str, use_llm: bool = True) -> CaseResult:
    case_id = case_id.upper()
    cat = get_catalog()
    rows = cat.query(
        "SELECT transcript_id, file_path, call_start_ts, crm_customer_id, language FROM call_transcripts "
        f"WHERE case_id = '{case_id}' ORDER BY call_start_ts DESC, transcript_id DESC")[1]
    if not rows:
        exists = cat.query(f"SELECT count(*) FROM collections_cases WHERE case_id = '{case_id}'")[1][0][0]
        msg = (f"No recorded call transcript found for case {case_id}." if exists
               else f"Case {case_id} was not found.")
        return CaseResult(case_id, None, msg, None, found=False)
    tid, fpath, start, crm, lang = rows[0]
    path = config.RAW_FILES / fpath
    doc = json.loads(path.read_text())
    names = _customer_names(crm)
    call_date = start.date() if hasattr(start, "date") else None
    facts = llm_extract(doc, names) if use_llm else None
    method = "llm"
    if facts is None:
        facts = rules_extract(doc.get("turns", []), call_date)
        method = "rules"
    facts = _clean(facts)
    masked = [{"speaker": t.get("speaker"), "start_sec": t.get("start_sec"), "text": mask_text(t.get("text", ""), names)}
              for t in doc.get("turns", [])]
    return CaseResult(case_id, str(tid), render(facts), facts, call_start=str(start), language=lang,
                      turns_masked=masked, method=method)
