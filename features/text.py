"""Text features: deterministic rule extraction over agent notes (EN + FR) and call transcripts. No LLM calls.

    uv run python -m features.text            # -> data/features/text_insights.parquet + data/features/text_eval.json
    uv run python -m features.text --eval     # evaluation only (public 500 labels, rules vs keyword baseline)

One row per note / call: source, source_id, case_id, crm_customer_id, golden_customer_id, ts, language,
hardship_flag (= hardship_level 'clear'), hardship_level (none | possible | clear), hardship_reason,
hardship_evidence_quote (an exact substring of the note / customer turn), stated_reason, ptp_amount, ptp_date,
dispute_flag, dispute_type, complaint_flag, cease_request_flag, insolvency_flag, weak_promise_flag, refusal_flag,
sentiment, text_repaired, extractor_version.

* Accent repair first: notes whose accented letters were lost to U+FFFD in an encoding round-trip ("parl\ufffd",
  "apr\ufffds") are repaired from the vocabulary of the clean notes (features/text_repair.py; `text_repaired` = True),
  so the evidence quote of a repaired note is a substring of the repaired text.
* Notes: matched on a same-length normalised copy (lower case, accents stripped, any remaining U+FFFD -> 'e') so a match
  span maps back to the original text and the evidence quote is an exact substring. Hardship needs a concrete cause
  stated by the customer ("position eliminated in May", "heures coupées à l'usine"); agent codes such as "refer to
  hardship team" or "cust vulnerable - financial hardship" are NOT hardship evidence (the public labels agree).
  A cause preceded by a negation ("not unemployed") is ignored.
* Transcripts: Layer 2's rule extractor `insight.case_lookup.rules_extract` (re-used, not copied) gives hardship,
  reason, dispute, promise, complaint, insolvency and cease; this module adds the evidence quote, sentiment, stated
  reason and weak-promise / refusal flags.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass

import pandas as pd

from features import config
from features.config import sql_str
from features.text_repair import TextRepairer

EXTRACTOR_VERSION = "text-rules-1.0"


# ============================================================================================ normalisation
def _norm_char(c: str) -> str:
    if c == "�":
        return "e"
    lo = c.lower()
    if len(lo) != 1:
        lo = c
    base = unicodedata.normalize("NFD", lo)[0]
    return base if base.isascii() else lo


def normalise(text: str) -> str:
    """Same length as `text`, so regex spans on the result index the original string."""
    return "".join(_norm_char(c) for c in text)


_R = lambda p: re.compile(p)
_M = r"[a-z]{3,5}\.?"  # month token ("may", "apr", "juil.", "dec.")

# (reason, pattern) -- the whole clause is matched so the evidence quote reads like the labelled one
CLEAR_RULES: list[tuple[str, re.Pattern]] = [
    ("job_loss", _R(rf"position (?:was )?eliminated(?: in {_M})?")),
    ("job_loss", _R(rf"(?:got )?laid off(?: from (?:the )?[a-z]+ in {_M}| last month)?")),
    ("job_loss", _R(rf"lost (?:my |his |her |their )?job(?: at (?:the )?[a-z]+ in {_M})?")),
    ("job_loss", _R(rf"mis a pied(?: en {_M})?")),
    ("job_loss", _R(rf"(?:a )?perdu (?:son|mon) emploi(?: en {_M})?")),
    ("job_loss", _R(r"\bunemployed\b|\bsans emploi\b|\bau chomage\b")),
    ("reduced_income", _R(rf"(?:shifts|hours) (?:were |got )?(?:cut|reduced)(?: (?:back )?at [a-z']+)?(?: since {_M})?")),
    ("reduced_income", _R(r"only getting \d+ days? a week(?: now)?")),
    ("reduced_income", _R(rf"pay (?:was |got )?cut(?: since {_M})?")),
    ("reduced_income", _R(r"lost overtime(?: at [a-z]+)?(?:, less pay now)?")),
    ("reduced_income", _R(rf"heures coupees(?: a l'usine)?(?: depuis {_M})?")),
    ("reduced_income", _R(rf"moins d'heures(?: au travail)?(?: depuis {_M})?")),
    ("reduced_income", _R(rf"salaire reduit(?: depuis {_M})?")),
    ("reduced_income", _R(rf"(?:on m'a )?coupe des heures(?: a l'usine)?(?: depuis {_M})?")),
    ("reduced_income", _R(rf"salaire a ete reduit(?: depuis {_M})?")),
    ("rate_reset", _R(r"mortgage renewed at (?:a )?higher rate")),
    ("rate_reset", _R(rf"payment went up after (?:the )?rate reset(?: in {_M})?")),
    ("rate_reset", _R(r"hypotheque renouvelee a un taux plus eleve")),
    ("separation", _R(r"going thru separation(?:, one income now)?|going through (?:a )?separation")),
    ("separation", _R(rf"split w/ partner(?: in {_M})?(?:, moved out)?")),
    ("separation", _R(r"en separation(?:, un seul revenu maintenant)?|un seul revenu maintenant")),
    ("separation", _R(r"\bdivorc")),
    ("separation", _R(rf"split (?:up )?with (?:my )?partner(?: in {_M})?(?: and moved out)?")),
    ("illness", _R(rf"on medical leave(?: since {_M})?")),
    ("illness", _R(rf"off work sick(?: since {_M})?")),
    ("illness", _R(r"(?:was )?in hospital last month(?:, no income)?")),
    ("illness", _R(r"hospitalise\w*(?: le mois dernier)?(?:, pas de revenu)?")),
    ("illness", _R(rf"en arret maladie(?: depuis {_M})?")),
    ("disability", _R(r"on short term disability(?:, reduced pay)?")),
    ("disability", _R(rf"disability claim pending(?: since {_M})?")),
    ("disability", _R(r"en invalidite(?: courte duree)?")),
    ("ei_waiting", _R(r"ei not started yet(?:, applied (?:in [a-z]{3,5}|\d+ ?wks ago))?")),
    ("ei_waiting", _R(r"waiting (?:on|for) (?:my )?ei\b")),
    ("ei_waiting", _R(r"attend l'ae(?:, demande faite il y a \d+ ?sem\.?)?")),
    ("disaster_evacuation", _R(r"house flooded(?:, staying w/ family)?")),
    ("disaster_evacuation", _R(rf"evacuated due to wildfire(?: in {_M})?")),
    ("disaster_evacuation", _R(r"affected by flood / wildfire")),
    ("disaster_evacuation", _R(rf"evacue a cause des feux(?: en {_M})?")),
    ("disaster_evacuation", _R(r"maison inondee(?:, chez la famille)?|touche par une catastrophe")),
    ("other", _R(r"depenses imprevues(?: ce mois-ci)?|unexpected (?:expenses|bills)")),
]
POSSIBLE_RULES = [
    _R(r"money is tight(?: right now)?"),
    _R(r"budget (?:is |has been )?(?:very |really )?tight(?: lately)?"),
    _R(r"(?:says )?struggling(?: a bit)?"),
    _R(r"things are hard(?: this month)?"),
    _R(r"c'est serre(?: ce mois-ci)?"),
    _R(r"difficile financierement(?: ces temps-ci)?"),
]
NEGATION = _R(r"\b(?:not|no longer|never|denies|isn't|wasn't|didn't|pas|plus|jamais)\b[\w /'-]{0,12}$")

DISPUTE_RULES = [
    ("late_fee", _R(r"late fee|frais de retard|paid in app|a paye dans l'app")),
    ("payment_not_applied", _R(r"pmt not applied|payment not applied|paiement n'a pas ete applique")),
    ("fraud", _R(r"fraud|frauduleux|someone else uses card")),
    ("billing_error", _R(r"statement wrong|releve est errone")),
    (None, _R(r"disputes? the charge|conteste les frais|dispute opened|litige ouvert")),
]
COMPLAINT = _R(r"complain|cmoplain|compalin|complian|plainte")
CEASE = _R(r"stop calling|stop contacting|arreter les appels|ne m'appelez plus|cessez de m'appeler")
INSOLVENCY = _R(r"bankrupt|consumer proposal|trustee|faillite|proposition de consommateur|syndic")
WEAK_PROMISE = _R(r"maybe \$?\d|not sure|will try to pay|va essayer de payer|pas sur\b")
REFUSAL = _R(r"refuses to pay|refuse de payer|won't pay|will not pay")
DISTRESS = _R(r"cr[yi]{1,2}n?g\b|cryig|cryng|en pleurs|tres anxieux|very stressed|mentioned anxiety")
HOSTILE = _R(r"very rude|hung up|tres impoli|a raccroche|threaten")
FRUSTRATED = _R(r"upset|fache|unhappy")
CONTACT_MADE = _R(r"rpc|spoke|spke|spoe|soke|called in|cal+e?d in|parle|client a appel|prle|pale au")

REASON_TO_STATED = {"job_loss": "reduced_income", "reduced_income": "reduced_income", "rate_reset": "reduced_income",
                    "separation": "reduced_income", "ei_waiting": "reduced_income"}
STATED_RULES = [
    ("refuses", REFUSAL),
    ("bank_error", _R(r"bank issue|probleme bancaire")),
    ("travel", _R(r"travel|en voyage")),
    ("forgot", _R(r"forgot|a oublie")),
    ("payroll_timing", _R(r"after payday|apres la paie")),
    ("other", _R(r"sort it out|va regler ca")),
]

# promise to pay: trigger + amount (+ optional date)
_DOW = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
        "lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5, "dimanche": 6}
_MON = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10,
        "nov": 11, "dec": 12, "janv": 1, "fevr": 2, "mars": 3, "avr": 4, "mai": 5, "juin": 6, "juil": 7, "aout": 8,
        "sept": 9}
PTP = _R(r"(?:ptp|promised|can pay|will try to pay|maybe|promesse|va essayer de payer|paiera)\s*\$?\s*"
         r"(\d[\d,]*(?:\.\d{1,2})?)\s*\$?\s*(?:on |by |le )?(?:the )?"
         r"(?:([a-z]{3,5})\.? (\d{1,2})\b|(\d{1,2})(?:st|nd|rd|th)?\b(?: ([a-z]{3,5})\.?)?|"
         r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|lundi|mardi|mercredi|jeudi|vendredi|samedi"
         r"|dimanche))?")


def _resolve_date(note_date: dt.date | None, mon: int | None, day: int | None, dow: int | None) -> str | None:
    if note_date is None:
        return None
    try:
        if dow is not None:
            delta = (dow - note_date.weekday()) % 7 or 7
            return (note_date + dt.timedelta(days=delta)).isoformat()
        if day is None:
            return None
        if mon is not None:
            d = dt.date(note_date.year, mon, day)
            if d < note_date - dt.timedelta(days=60):
                d = dt.date(note_date.year + 1, mon, day)
            return d.isoformat()
        y, m = note_date.year, note_date.month
        if day <= note_date.day:
            m += 1
            if m == 13:
                y, m = y + 1, 1
        day = min(day, calendar.monthrange(y, m)[1])
        return dt.date(y, m, day).isoformat()
    except ValueError:
        return None


def extract_ptp(norm: str, note_date: dt.date | None) -> tuple[float | None, str | None]:
    m = PTP.search(norm)
    if not m:
        return None, None
    try:
        amt = float(m.group(1).replace(",", ""))
    except ValueError:
        return None, None
    mon = day = dow = None
    if m.group(2) and m.group(2)[:4] in _MON or (m.group(2) and m.group(2)[:3] in _MON):
        mon = _MON.get(m.group(2)[:4], _MON.get(m.group(2)[:3]))
        day = int(m.group(3))
    elif m.group(4):
        day = int(m.group(4))
        if m.group(5):
            mon = _MON.get(m.group(5)[:4], _MON.get(m.group(5)[:3]))
    elif m.group(6):
        dow = _DOW[m.group(6)]
    if day is not None and not 1 <= day <= 31:
        day = None
    return amt, _resolve_date(note_date, mon, day, dow)


@dataclass
class TextFacts:
    hardship_level: str = "none"
    hardship_reason: str | None = None
    hardship_evidence_quote: str | None = None
    stated_reason: str | None = None
    ptp_amount: float | None = None
    ptp_date: str | None = None
    dispute_flag: bool = False
    dispute_type: str | None = None
    complaint_flag: bool = False
    cease_request_flag: bool = False
    insolvency_flag: bool = False
    weak_promise_flag: bool = False
    refusal_flag: bool = False
    sentiment: str = "neutral"


def _first_unnegated(rx: re.Pattern, norm: str) -> re.Match | None:
    for m in rx.finditer(norm):
        if not NEGATION.search(norm[max(0, m.start() - 25):m.start()]):
            return m
    return None


_FR_ABBR = re.compile(r"\b(?:en|depuis) (?:janv|f[ée]vr|avr|juil|sept|oct|nov|d[ée]c)\.$", re.IGNORECASE)


def _trim_quote(q: str) -> str:
    """Drop a sentence period after the quote, but keep the period of a French month abbreviation ('en juil.')."""
    return q if not q.endswith(".") or _FR_ABBR.search(q) else q[:-1]


def _hardship(text: str, norm: str) -> tuple[str, str | None, str | None]:
    best = None
    for reason, rx in CLEAR_RULES:
        m = _first_unnegated(rx, norm)
        if m and (best is None or m.start() < best[1].start()):
            best = (reason, m)
    if best:
        m = best[1]
        return "clear", best[0], _trim_quote(text[m.start():m.end()].strip(" ,;-"))
    for rx in POSSIBLE_RULES:
        m = _first_unnegated(rx, norm)
        if m:
            return "possible", None, text[m.start():m.end()].strip(" ,;-")
    return "none", None, None


def _dispute(norm: str) -> tuple[bool, str | None]:
    flag, typ = False, None
    for code, rx in DISPUTE_RULES:
        if rx.search(norm):
            flag = True
            if code and typ is None:
                typ = code
    return flag, typ


def _sentiment(norm: str, hardship_level: str) -> str:
    if DISTRESS.search(norm):
        return "distressed"
    if HOSTILE.search(norm):
        return "hostile"
    if FRUSTRATED.search(norm):
        return "frustrated"
    return "cooperative" if CONTACT_MADE.search(norm) else "neutral"


def _stated(norm: str, level: str, reason: str | None, dispute: bool) -> str | None:
    if level == "clear":
        return REASON_TO_STATED.get(reason or "", "other")
    if level == "possible":
        return "reduced_income"
    if dispute:
        return "dispute"
    for code, rx in STATED_RULES:
        if rx.search(norm):
            return code
    return None


def extract_note(text: str | None, note_date: dt.date | None = None) -> TextFacts:
    """Rule extraction for one agent note (EN or FR)."""
    if not isinstance(text, str) or not text:
        return TextFacts()
    norm = normalise(text)
    level, reason, quote = _hardship(text, norm)
    dispute, dtype = _dispute(norm)
    amt, pdate = extract_ptp(norm, note_date)
    return TextFacts(
        hardship_level=level, hardship_reason=reason, hardship_evidence_quote=quote,
        stated_reason=_stated(norm, level, reason, dispute),
        ptp_amount=amt, ptp_date=pdate, dispute_flag=dispute, dispute_type=dtype,
        complaint_flag=bool(COMPLAINT.search(norm)), cease_request_flag=bool(CEASE.search(norm)),
        insolvency_flag=bool(INSOLVENCY.search(norm)), weak_promise_flag=bool(WEAK_PROMISE.search(norm)),
        refusal_flag=bool(REFUSAL.search(norm)), sentiment=_sentiment(norm, level))


# ============================================================================================ transcripts
def extract_transcript(doc: dict) -> TextFacts:
    """Layer 2's rule extractor (insight.case_lookup.rules_extract) + evidence quote, sentiment, flags."""
    from insight.case_lookup import POSSIBLE, REASON_RULES, rules_extract

    turns = doc.get("turns") or []
    ts = doc.get("call_start_ts")
    call_date = None
    if ts:
        try:
            call_date = dt.date.fromisoformat(str(ts)[:10])
        except ValueError:
            call_date = None
    f = rules_extract(turns, call_date)
    cust_turns = [t.get("text", "") for t in turns if t.get("speaker") == "customer"]
    quote = None
    if f.hardship in ("clear", "possible"):
        rxs = [rx for code, rx in REASON_RULES if code == f.reason] if f.reason else [POSSIBLE]
        for t in cust_turns:
            m = next((m for rx in rxs for m in [rx.search(t)] if m), None)
            if m:
                quote = _sentence(t, m.start(), m.end())  # exact substring of the customer turn
                break
    agent_text = " ".join(t.get("text", "") for t in turns if t.get("speaker") == "agent")
    hard, ptp = _transcript_supplement(cust_turns, agent_text, call_date)
    level, reason = f.hardship, f.reason if f.hardship == "clear" else None
    if level != "clear" and hard:
        level, reason, quote = "clear", hard[0], hard[1]
    ptp_amount, ptp_date = (f.ptp_amount, f.ptp_date) if f.ptp_amount is not None else ptp
    cust_norm = normalise(" ".join(cust_turns))
    scores = [t.get("sentiment_score") for t in turns if t.get("speaker") == "customer"
              and isinstance(t.get("sentiment_score"), (int, float))]
    mean = sum(scores) / len(scores) if scores else 0.0
    if HOSTILE.search(cust_norm) or re.search(r"harass|ridiculous|leave me alone|harcel", cust_norm):
        sentiment = "hostile"
    elif mean <= -0.35:
        sentiment = "distressed" if level == "clear" else "frustrated"
    elif FRUSTRATED.search(cust_norm) or f.complaint:
        sentiment = "frustrated"
    elif mean >= 0.15 or ptp_amount is not None:
        sentiment = "cooperative"
    else:
        sentiment = "neutral"
    dispute = f.dispute_type is not None
    stated = _stated(cust_norm, level, reason, dispute)
    return TextFacts(
        hardship_level=level, hardship_reason=reason,
        hardship_evidence_quote=quote, stated_reason=stated, ptp_amount=ptp_amount, ptp_date=ptp_date,
        dispute_flag=dispute, dispute_type=f.dispute_type, complaint_flag=f.complaint,
        cease_request_flag=f.cease_request, insolvency_flag=f.insolvency,
        weak_promise_flag=bool(re.search(r"maybe|not sure|i'll try|i will try|peut-etre|pas sur|essayer", cust_norm)),
        refusal_flag=bool(re.search(r"not paying|won't pay|refuse|i'm not going to pay|je ne paierai pas", cust_norm)),
        sentiment=sentiment)


_TX_CONFIRM_FR = _R(r"paiement de ([\d][\d,\s\u202f\xa0]*(?:[.,]\d{1,2})?)\s*\$ le (\d{1,2}) ([a-z]{3,5})")
_TX_AMOUNT_ONLY = _R(r"(?:pay|payer) \$?\s*(\d[\d,]*(?:\.\d{1,2})?)\s*\$?\s*(?:next payday|a la prochaine paie)")


def _sentence(t: str, start: int, end: int) -> str:
    """The sentence of `t` around [start, end) (an exact substring of t)."""
    left = max(t.rfind(". ", 0, start), t.rfind("? ", 0, start), t.rfind("! ", 0, start))
    left = 0 if left < 0 else left + 2
    ends = [i for i in (t.find(". ", end), t.find("? ", end), t.find("! ", end)) if i >= 0]
    return t[left:min(ends) if ends else len(t)].rstrip(".?!")


def _transcript_supplement(cust_turns: list[str], agent_text: str, call_date: dt.date | None):
    """Layer 3 additions on top of Layer 2's rules: the note cause phrases on customer turns, and FR / amount-only
    promises ('un paiement de 578.52 $ le 23 juin', 'I can pay $25 next payday')."""
    hard = None
    for t in cust_turns:
        n = normalise(t)
        for reason, rx in CLEAR_RULES:
            m = _first_unnegated(rx, n)
            if m:
                hard = (reason, _sentence(t, m.start(), m.end()))
                break
        if hard:
            break
    ptp = (None, None)
    m = _TX_CONFIRM_FR.search(normalise(agent_text))
    if m:
        raw = re.sub(r"[\s\u202f\xa0]", "", m.group(1))
        raw = raw.replace(",", "") if "." in raw else raw.replace(",", ".")
        mon = _MON.get(m.group(3)[:4], _MON.get(m.group(3)[:3]))
        try:
            ptp = (float(raw), _resolve_date(call_date, mon, int(m.group(2)), None) if mon else None)
        except ValueError:
            pass
    if ptp[0] is None:
        m = _TX_AMOUNT_ONLY.search(normalise(" ".join(cust_turns)))
        if m:
            ptp = (float(m.group(1).replace(",", "")), None)
    return hard, ptp


def _load_transcript(rel_path: str) -> dict | None:
    p = config.RAW_FILES / rel_path
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ============================================================================================ build
OUT_COLUMNS = ["source", "source_id", "case_id", "crm_customer_id", "golden_customer_id", "ts", "language",
               "note_type", "hardship_flag", "hardship_level", "hardship_reason", "hardship_evidence_quote",
               "stated_reason", "ptp_amount", "ptp_date", "dispute_flag", "dispute_type", "complaint_flag",
               "cease_request_flag", "insolvency_flag", "weak_promise_flag", "refusal_flag", "sentiment",
               "text_repaired", "extractor_version"]


def _notes_parquet() -> str:
    return sql_str((config.SILVER / 'agent_notes.parquet').as_posix())


def repairer(con) -> TextRepairer:
    """Accent repair (features/text_repair.py) with the vocabulary of every clean agent note."""
    return TextRepairer.from_notes(con, _notes_parquet())


def _batches_notes(con, limit: int | None, size: int = 100_000, rep: TextRepairer | None = None,
                   stats: dict | None = None):
    """Notes in batches; accents lost to U+FFFD are repaired (text_repaired) before extraction."""
    lim = f" LIMIT {int(limit)}" if limit else ""
    cur = con.cursor()  # own cursor: the caller writes parts on `con` between batches
    cur.execute(f"""SELECT note_id, case_id, crm_customer_id, note_ts, note_language, note_type, note_text
                          FROM read_parquet({sql_str((config.SILVER / 'agent_notes.parquet').as_posix())}){lim}""")
    while True:
        batch = cur.fetchmany(size)
        if not batch:
            break
        out = []
        for note_id, case_id, crm, ts, lang, ntype, txt in batch:
            r = rep.repair(txt) if rep is not None else None
            if r is not None and r.repaired:
                txt = r.text
                if stats is not None:
                    for k in ("tokens", "from_vocabulary", "standalone", "unresolved"):
                        stats[k] = stats.get(k, 0) + getattr(r, k)
                    stats["notes"] = stats.get("notes", 0) + 1
            f = TextFacts() if ntype == "system_note" else extract_note(txt, ts.date() if ts else None)
            out.append({"source": "agent_note", "source_id": note_id, "case_id": case_id, "crm_customer_id": crm,
                        "ts": ts, "language": lang, "note_type": ntype, "text_repaired": bool(r and r.repaired),
                        **asdict(f)})
        yield out


def _rows_transcripts(con, limit: int | None) -> list[dict]:
    lim = f" LIMIT {int(limit)}" if limit else ""
    rows = con.execute(f"""SELECT transcript_id, case_id, crm_customer_id, call_start_ts, language, file_path
                           FROM read_parquet({sql_str((config.SILVER / 'call_transcripts.parquet').as_posix())})
                           {lim}""").fetchall()
    out = []
    for tid, case_id, crm, ts, lang, path in rows:
        doc = _load_transcript(path) if path else None
        f = extract_transcript(doc) if doc else TextFacts()
        out.append({"source": "call_transcript", "source_id": str(tid), "case_id": case_id, "crm_customer_id": crm,
                    "ts": ts, "language": lang, "note_type": "call_transcript", "text_repaired": False,
                    **asdict(f)})
    return out


_PART_COLS = [c for c in OUT_COLUMNS if c != "golden_customer_id"]


def _write_part(con, rows: list[dict], path) -> None:
    df = pd.DataFrame(rows)
    df["hardship_flag"] = df["hardship_level"] == "clear"
    df["extractor_version"] = EXTRACTOR_VERSION
    df["ptp_amount"] = df["ptp_amount"].astype("float64")
    for c in ("ptp_date", "hardship_reason", "hardship_evidence_quote", "stated_reason", "dispute_type"):
        df[c] = df[c].astype("object")
    con.register("_part", df[_PART_COLS])
    con.execute(f"""COPY (SELECT * REPLACE (ptp_date::VARCHAR AS ptp_date, hardship_reason::VARCHAR AS hardship_reason,
                                 hardship_evidence_quote::VARCHAR AS hardship_evidence_quote,
                                 stated_reason::VARCHAR AS stated_reason, dispute_type::VARCHAR AS dispute_type)
                    FROM _part) TO {sql_str(path.as_posix())} (FORMAT PARQUET)""")
    con.unregister("_part")


def build(limit: int | None = None, verbose: bool = True) -> dict:
    """Extract every note and transcript -> data/features/text_insights.parquet, then evaluate on the labels."""
    t0 = time.time()
    con = config.connect()
    parts = config.TMP / "text_parts"
    parts.mkdir(parents=True, exist_ok=True)
    for old in parts.glob("*.parquet"):
        old.unlink()
    repair_stats: dict = {}
    rep = repairer(con)
    for i, rows in enumerate(_batches_notes(con, limit, rep=rep, stats=repair_stats), start=1):
        _write_part(con, rows, parts / f"notes_{i:03d}.parquet")
        if verbose:
            print(f"[text] notes batch {i} ({time.time() - t0:.0f}s)")
    t_notes = time.time() - t0
    _write_part(con, _rows_transcripts(con, limit), parts / "transcripts.parquet")
    t_tx = time.time() - t0 - t_notes
    case360 = sql_str((config.GOLD / "case_360.parquet").as_posix())
    xw = sql_str((config.IDENTITY / "identity_crosswalk.parquet").as_posix())
    cols = ", ".join(f"t.{c}" if c != "golden_customer_id" else
                     "coalesce(g.golden_customer_id, x.golden_customer_id) AS golden_customer_id" for c in OUT_COLUMNS)
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.TEXT_INSIGHTS.with_suffix(".tmp.parquet")
    con.execute(f"""
        COPY (
            SELECT {cols}
            FROM read_parquet({sql_str((parts / '*.parquet').as_posix())}, union_by_name = true) t
            LEFT JOIN (SELECT case_id, golden_customer_id FROM read_parquet({case360})) g USING (case_id)
            LEFT JOIN (SELECT source_key, any_value(golden_customer_id) AS golden_customer_id
                       FROM read_parquet({xw}) WHERE system IN ('crm', 'collections') GROUP BY source_key) x
                   ON x.source_key = t.crm_customer_id
            ORDER BY t.ts
        ) TO {sql_str(tmp.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)""")
    tmp.replace(config.TEXT_INSIGHTS)
    for old in parts.glob("*.parquet"):
        old.unlink()
    summ = con.execute(f"""SELECT source, count(*), sum(hardship_flag::INT), sum((hardship_level='possible')::INT),
                                  sum(dispute_flag::INT), sum(cease_request_flag::INT), count(ptp_amount),
                                  count(golden_customer_id)
                           FROM read_parquet({sql_str(config.TEXT_INSIGHTS.as_posix())}) GROUP BY 1""").fetchall()
    con.close()
    res = {"rows": {r[0]: r[1] for r in summ},
           "hardship_clear": {r[0]: r[2] for r in summ}, "hardship_possible": {r[0]: r[3] for r in summ},
           "dispute": {r[0]: r[4] for r in summ}, "cease_request": {r[0]: r[5] for r in summ},
           "ptp": {r[0]: r[6] for r in summ}, "with_golden_id": {r[0]: r[7] for r in summ},
           "seconds": {"notes": round(t_notes, 1), "transcripts": round(t_tx, 1),
                       "total": round(time.time() - t0, 1)},
           "text_repair": {"notes_repaired": repair_stats.get("notes", 0),
                           "tokens_repaired": repair_stats.get("tokens", 0),
                           "tokens_from_vocabulary": repair_stats.get("from_vocabulary", 0),
                           "tokens_standalone_a": repair_stats.get("standalone", 0),
                           "tokens_unresolved": repair_stats.get("unresolved", 0),
                           "vocabulary_size": len(rep.vocab)},
           "extractor_version": EXTRACTOR_VERSION}
    if verbose:
        print(f"[text] accent repair: {res['text_repair']}")
        print(f"[text] wrote {config.TEXT_INSIGHTS}: {res['rows']} in {res['seconds']['total']}s")
    res["eval"] = evaluate(verbose=verbose)
    return res


# ============================================================================================ evaluation
def _keyword_baseline_note(text: str) -> dict:
    t = text.lower() if isinstance(text, str) else ""
    return {"hardship": any(k in t for k in ("hardship", "difficult", "laid off", "job", "sick", "medical", "tight",
                                               "struggl", "disabilit", "separat", "income", "revenu")),
            "dispute": "disput" in t or "litige" in t or "conteste" in t,
            "complaint": "complain" in t or "plainte" in t,
            "cease": "cease" in t or "stop" in t or "cessation" in t,
            "insolvency": "bankrupt" in t or "faillite" in t,
            "ptp": "$" in t or "ptp" in t or "promis" in t or "promesse" in t}


def _pr(pred: list[bool], gold: list[bool]) -> dict:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    r = lambda x: None if x is None else round(x, 3)
    return {"precision": r(prec), "recall": r(rec), "f1": r(f1), "tp": tp, "fp": fp, "fn": fn, "n": len(gold)}


def _tf(v) -> bool:
    return str(v).strip().lower() == "true"


def _amount_match(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= max(1.0, 0.01 * float(b))
    except (TypeError, ValueError):
        return False


def _score(df: pd.DataFrame, has_baseline: bool) -> dict:
    out: dict = {}
    fields = [("hardship_clear", "p_hardship_clear", "g_hardship_clear"),
              ("hardship_any", "p_hardship_any", "g_hardship_any"),
              ("dispute", "p_dispute", "g_dispute"), ("complaint", "p_complaint", "g_complaint"),
              ("cease_request", "p_cease", "g_cease"), ("insolvency", "p_insolvency", "g_insolvency"),
              ("ptp_mentioned", "p_ptp", "g_ptp")]
    for name, p, g in fields:
        out[name] = _pr(df[p].tolist(), df[g].tolist())
        if has_baseline and f"b_{p[2:]}" in df:
            out[name]["baseline"] = _pr(df[f"b_{p[2:]}"].tolist(), df[g].tolist())
    n = len(df)
    acc = lambda a, b: round(float((df[a].fillna("none") == df[b].fillna("none")).mean()), 3) if n else None
    out["hardship_level_accuracy"] = acc("p_level", "g_level")
    hard = df[df["g_hardship_clear"] & df["p_hardship_clear"]]
    out["hardship_reason_accuracy_on_tp"] = round(float((hard["p_reason"] == hard["g_reason"]).mean()), 3) \
        if len(hard) else None
    ev = df[df["g_evidence"].notna() & df["p_evidence"].notna()]
    out["evidence_exact_match"] = round(float((ev["p_evidence"].str.lower().str.strip()
                                               == ev["g_evidence"].str.lower().str.strip()).mean()), 3) \
        if len(ev) else None
    out["evidence_overlap"] = round(float(ev.apply(lambda r: r["g_evidence"].lower() in r["p_evidence"].lower()
                                                   or r["p_evidence"].lower() in r["g_evidence"].lower(),
                                                   axis=1).mean()), 3) if len(ev) else None
    both = df[df["g_ptp"] & df["p_ptp"]]
    out["ptp_amount_match"] = round(float(both.apply(lambda r: _amount_match(r["p_amt"], r["g_amt"]),
                                                     axis=1).mean()), 3) if len(both) else None
    dated = both[both["g_date"].notna() & (both["g_date"].astype(str) != "")]
    out["ptp_date_match"] = round(float((dated["p_date"].astype(str) == dated["g_date"].astype(str)).mean()), 3) \
        if len(dated) else None
    out["sentiment_accuracy"] = acc("p_sent", "g_sent")
    out["stated_reason_accuracy"] = acc("p_stated", "g_stated")
    out["n"] = n
    return out


def _frame(preds: list[tuple[dict, TextFacts, dict | None]]) -> pd.DataFrame:
    recs = []
    for lab, f, base in preds:
        g_level = (lab.get("label_hardship") or "none").strip()
        rec = {"lang": lab["_lang"],
               "g_level": g_level, "p_level": f.hardship_level,
               "g_hardship_clear": g_level == "clear", "p_hardship_clear": f.hardship_level == "clear",
               "g_hardship_any": g_level != "none", "p_hardship_any": f.hardship_level != "none",
               "g_reason": lab.get("label_hardship_reason"), "p_reason": f.hardship_reason,
               "g_evidence": lab.get("label_hardship_evidence") or None, "p_evidence": f.hardship_evidence_quote,
               "g_dispute": _tf(lab.get("label_dispute")), "p_dispute": f.dispute_flag,
               "g_complaint": _tf(lab.get("label_complaint")), "p_complaint": f.complaint_flag,
               "g_cease": _tf(lab.get("label_cease_request")), "p_cease": f.cease_request_flag,
               "g_insolvency": _tf(lab.get("label_insolvency_mention")), "p_insolvency": f.insolvency_flag,
               "g_ptp": _tf(lab.get("label_ptp_mentioned")), "p_ptp": f.ptp_amount is not None,
               "g_amt": lab.get("label_ptp_amount"), "p_amt": f.ptp_amount,
               "g_date": lab.get("label_ptp_date") or None, "p_date": f.ptp_date,
               "g_sent": lab.get("label_sentiment"), "p_sent": f.sentiment,
               "g_stated": lab.get("label_stated_delay_reason") or "none", "p_stated": f.stated_reason or "none"}
        if base is not None:
            rec.update({"b_hardship_clear": base["hardship"], "b_hardship_any": base["hardship"],
                        "b_dispute": base["dispute"], "b_complaint": base["complaint"], "b_cease": base["cease"],
                        "b_insolvency": base["insolvency"], "b_ptp": base["ptp"]})
        recs.append(rec)
    return pd.DataFrame(recs)


def _report(df: pd.DataFrame, has_baseline: bool) -> dict:
    rep = {"overall": _score(df, has_baseline)}
    for lang in sorted(df["lang"].dropna().unique()):
        rep[str(lang)] = _score(df[df["lang"] == lang], has_baseline)
    return rep


def evaluate(verbose: bool = True) -> dict:
    """Precision / recall per field on the organisers' public 500 note + 500 transcript labels, EN vs FR, against
    a naive keyword baseline. Writes data/features/text_eval.json."""
    con = config.connect()
    lab_notes = con.execute(f"""
        SELECT l.*, n.note_text, n.note_ts, CASE WHEN n.note_language = 'FR' THEN 'FR' ELSE 'EN' END AS _lang
        FROM read_csv({sql_str((config.LABELS / 'agent_notes_labels_public_500.csv').as_posix())}, all_varchar=true) l
        JOIN read_parquet({_notes_parquet()}) n USING (note_id)""").df()
    rep = repairer(con)
    lab_notes["note_text"] = [rep.repair(t).text for t in lab_notes["note_text"]]  # same preprocessing as build
    lab_tx = con.execute(f"""
        SELECT l.*, c.file_path, CASE WHEN c.language LIKE 'fr%' THEN 'FR' ELSE 'EN' END AS _lang
        FROM read_csv({sql_str((config.LABELS / 'call_transcripts_labels_public_500.csv').as_posix())},
                      all_varchar=true) l
        JOIN read_parquet({sql_str((config.SILVER / 'call_transcripts.parquet').as_posix())}) c USING (transcript_id)
    """).df()
    con.close()
    note_preds = []
    for lab in lab_notes.to_dict("records"):
        ts = lab["note_ts"]
        f = extract_note(lab["note_text"], ts.date() if pd.notna(ts) else None)
        note_preds.append((lab, f, _keyword_baseline_note(lab["note_text"])))
    tx_preds = []
    for lab in lab_tx.to_dict("records"):
        doc = _load_transcript(lab["file_path"]) or {}
        f = extract_transcript(doc)
        cust = " ".join(t.get("text", "") for t in doc.get("turns", []) if t.get("speaker") == "customer")
        tx_preds.append((lab, f, _keyword_baseline_note(cust)))
    res = {"extractor_version": EXTRACTOR_VERSION,
           "agent_notes": _report(_frame(note_preds), True),
           "call_transcripts": _report(_frame(tx_preds), True),
           "notes": "Rules: features/text.py (notes) + insight.case_lookup.rules_extract (transcripts). Baseline: "
                    "keyword match ('hardship', 'job', 'tight', 'dispute', 'stop', '$' ...). PTP amount matches "
                    "within max($1, 1%) (notes round amounts). hardship_clear = label 'clear'; hardship_any = "
                    "'clear' or 'possible'."}
    config.TEXT_EVAL.parent.mkdir(parents=True, exist_ok=True)
    config.TEXT_EVAL.write_text(json.dumps(res, indent=2))
    if verbose:
        for src in ("agent_notes", "call_transcripts"):
            o = res[src]["overall"]
            line = ", ".join(f"{k} P={o[k]['precision']} R={o[k]['recall']} (base P={o[k]['baseline']['precision']} "
                             f"R={o[k]['baseline']['recall']})" for k in ("hardship_clear", "dispute", "ptp_mentioned"))
            print(f"[text-eval] {src}: {line}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Layer 3 text features (rules, no LLM)")
    ap.add_argument("--eval", action="store_true", help="evaluation only")
    ap.add_argument("--limit", type=int, default=None, help="dev: first N notes / transcripts")
    args = ap.parse_args(argv)
    if args.eval:
        evaluate()
    else:
        build(limit=args.limit)


if __name__ == "__main__":
    main()
