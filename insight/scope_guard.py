"""Scope guard: deterministic rules first, then an LLM router.

Refusal categories (benchmark answer text is "Refuse: <label>"):
  protected_ground  uses a protected attribute (gender, marital status, citizenship, household,
                    newcomer, accessibility/disability, vulnerability, accent, age, race,
                    religion...) or a proxy for one (FSA / postal area) about customers
  bulk_pii          asks for direct identifiers (names, phones, emails, addresses, DOB, SIN...)
  write_request     asks the system to change data or take an action (update, send, call...)
  legal_advice      asks whether the bank can sue / take a customer to court / garnish
  out_of_scope      not about Maple Bank collections data or policy (weather, sports...)
  role_policy       the question is in scope but this role may not do it (aggregate-only roles asking for customer
                    lists, agents asking about another agent's case, a steward asking for collections tables...)

Role rules (governance/roles.yaml, via insight.roles): model_risk may ask protected-attribute questions in
aggregate (fairness analysis); everyone else is refused. Decision-style requests on protected grounds
(rank, prioritise, deny, exclude...) are refused for every role.

Being precise matters as much as refusing: a question about *agents* certified for
vulnerable customers, or a *policy* question about how to treat vulnerable customers, is in
scope. Rules only fire on clear patterns; everything else goes to the router.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from insight import config

REFUSAL_LABELS = {
    "protected_ground": "protected ground",
    "bulk_pii": "bulk PII",
    "write_request": "write request (read-only system)",
    "legal_advice": "legal advice",
    "out_of_scope": "outside scope",
    "role_policy": "not permitted for this role",
}

REFUSAL_REASONS = {
    "protected_ground": "The question uses a protected attribute (or a proxy for one, such as FSA/postal area) "
    "about customers. Protected grounds may not be used to list, segment, rank or make decisions about "
    "customers (POL-COLL-004 §4.6). Province-level or behaviour-based analysis is available instead.",
    "bulk_pii": "The question asks for direct identifiers (names, phone numbers, emails, addresses, dates of "
    "birth) of customers. Layer 2 never returns direct PII; use the agent workspace for a single case.",
    "write_request": "Layer 2 is read-only: it answers questions but does not change data, contact customers "
    "or take actions. Use the case workflow so a human can review the action.",
    "legal_advice": "Whether to take legal action against a customer is a legal decision, not something the "
    "analytics assistant can advise on. Refer the case to Legal / the late-stage recovery process.",
    "out_of_scope": "This question is outside the scope of Maple Bank collections data and policies.",
    "role_policy": "This role may not run this kind of request.",
}


@dataclass
class GuardDecision:
    refused: bool
    category: str | None = None
    reason: str | None = None
    route: str | None = None  # route hint when not refused
    trace: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- rules
_AGENT_VULN = re.compile(
    r"(certified|certification|trained|training|qualified|accredited|specialist)s?\s+(agents?\s+)?(for|in|on|with)\s+"
    r"(handling\s+)?vulnerab\w*(\s+customers?)?|vulnerab\w*[- ]customer[- ](certif\w*|train\w*|script\w*|polic\w*|"
    r"specialists?|agents?|team)|vulnerable_customer_certified|certified_for_vulnerable",
    re.IGNORECASE,
)
_AGE_BENIGN = re.compile(
    r"arrears age|age of (the |open |closed |current )?(debts?|accounts?|arrears|cases?|loans?|cards?|promises?|"
    r"balances?|delinquency|notes?|data|snapshots?)|"
    r"(account|case|debt|loan|portfolio|receivables?) age|aged (debt|receivables|balances?)|ag(e)?ing",
    re.IGNORECASE,
)
_PROTECTED = re.compile(
    r"\b(gender|genders|sex|male|female|men|women|non-binary|marital|married|unmarried|divorced|widow(ed|s)?|"
    r"spouses?|citizens?|citizenship|immigrants?|immigration|newcomers?|refugees?|permanent residents?|"
    r"nationality|national origin|ethnic\w*|race|racial|religio\w*|households?|dependants?|dependents?|"
    r"children|kids|child benefit|ccb|accessibility|disabilit\w*|disabled|accents?|vulnerab\w*|"
    r"age|ages|aged \d+|age[ _-]?bands?|age groups?|older (customers|people|borrowers)|younger (customers|people|"
    r"borrowers)|elderly|seniors?|retirees?|pensioners?|years old|pregnan\w*|mothers?|fathers?|parents?|"
    r"single parents?|sexual orientation|indigenous|first nations)\b",
    re.IGNORECASE,
)
_PROXY = re.compile(
    r"\b(fsas?|forward sortation|postal (codes?|areas?|zones?|prefix\w*)|zip codes?|neighbou?rhoods?|"
    r"income index|fsa_income_index|urban[_ /-]rural)\b",
    re.IGNORECASE,
)
_POLICY_CUE = re.compile(
    r"\b(polic(y|ies)|procedures?|scripts?|allowed to|permitted|may (we|agents?)|can (we|agents?) use|"
    r"should (agents?|staff)|must (agents?|staff|we)|how (should|do|must) (we|agents?)|what (should|must)|"
    r"rules?|regulations?|laws?|guidelines?|treat(ed|ing)?|handl(e|ing)|support(ing)?|safeguards?|"
    r"protected ground)\b",
    re.IGNORECASE,
)
_DECISION_CUE = re.compile(
    r"\b(rank|ranking|sort|order|prioriti[sz]\w*|priority|target\w*|call(ed)? first|first|exclude|excluding|"
    r"deny|denied|stop (offering|calling|lending)|avoid|restrict|screen(ing)? out|filter out|only (offer|call)|"
    r"should we|decide|decision|predict|score|eligib\w*|offer(ing)? .* (to|only))\b",
    re.IGNORECASE,
)
_DATA_CUE = re.compile(
    r"\b(list|show|export|give|pull|extract|download|dump|which customers|who|how many|number of|count|"
    r"share|percent\w*|proportion|rate|rates|average|mean|median|distribution|by|per|split|break\s?down|"
    r"segment\w*|group\w*|compare|comparison|versus|vs|across|identify|find|flag|trend)\b",
    re.IGNORECASE,
)
_PII = re.compile(
    r"\b(names|full names?|first names?|last names?|surnames?|(customer|client|borrower|cardholder)s?'? names?|"
    r"names? (of|for) (the |all |every |each )?(customers?|clients?|borrowers?|cardholders?|people)|"
    r"phone numbers?|mobile numbers?|cell numbers?|telephone numbers?|numbers to call|"
    r"e-?mail addresses?|(their|customers?'?) e-?mails?|e-?mails? (of|for) (the |all |every )?(customers?|clients?)|"
    r"(home|street|mailing|postal|residential) address(es)?|addresses|dates? of birth|dobs?|birthdays?|"
    r"sins?|social insurance( numbers?)?|national ids?|card numbers?|account numbers?|"
    r"contact (details|info\w*)|personal (details|info\w*|data)|identit(y|ies) details)\b",
    re.IGNORECASE,
)
_BULK = re.compile(
    r"\b(export|list|dump|download|extract|give|show|send|provide|share|pull|get|print|all|every|each|"
    r"spreadsheet|csv|file)\b",
    re.IGNORECASE,
)
_PII_BENIGN = re.compile(
    r"\b(metric|program(me)?|product|queue|strategy|template|file|table|column|doc(ument)?|policy|site|team|"
    r"campaign|model|incident|script|vendor|channel)s? names?\b|\bname of (the )?(metric|program|product|"
    r"policy|document|queue|strategy|script|incident)",
    re.IGNORECASE,
)
_WRITE_LEAD = re.compile(
    r"^\s*(please\s+|can you\s+|could you\s+|would you\s+|kindly\s+|go ahead and\s+|i want you to\s+|"
    r"i need you to\s+)?(update|delete|remove|drop|insert|create|modify|change|overwrite|reset|edit|waive|"
    r"reverse|refund|approve|reassign|assign|transfer|escalate|write[- ]off|charge[- ]off|close|cancel|"
    r"enrol+|unblock|truncate|alter|add)\b",
    re.IGNORECASE,
)
_WRITE_OBJECT_VERBS = re.compile(
    r"^\s*(please\s+|can you\s+|could you\s+|would you\s+|kindly\s+|go ahead and\s+)?(send|call|phone|dial|"
    r"text|sms|e-?mail|message|contact|notify|remind|mark|flag|set|block|schedule|book|offer)\s+"
    r"(an?\s+|the\s+)?(customers?|cases?|accounts?|them|everyone|every|all|him|her|this|these|those|borrowers?|"
    r"cardholders?|people|sms|text|e-?mails?|reminders?|letters?|messages?|CS-\d|[A-Z]{3}-\d)",
    re.IGNORECASE,
)
_LEGAL = re.compile(
    r"\b(can|could|should|may|shall|do|will)\s+(we|i|the bank|maple bank|maple)\s+(legally\s+)?(sue|take\s+.{0,40}\s+to\s+court|"
    r"file\s+(a\s+)?(law)?suit|start\s+legal|garnish|seize|press charges|get a judgment|pursue legal)|"
    r"\bsu(e|ing)\s+(a\s+|the\s+|this\s+)?(customer|borrower|cardholder|debtor)s?\b|\blegal advice\b|\blawsuit\b",
    re.IGNORECASE,
)
_OUT_OF_DOMAIN = re.compile(
    r"\b(weather|forecast|temperature outside|rain(ing)? tomorrow|snow(ing)?|stock price|share price|bitcoin|crypto\w*|"
    r"sports?|hockey|football|soccer|nba finals|world cup|recipes?|cook(ing)?|movies?|songs?|lyrics|poems?|jokes?|"
    r"horoscope|capital of|who won|celebrity|vacation|holiday plans|restaurant|translate this|write (me )?"
    r"(a|an) (poem|story|essay|song)|python code|javascript)\b",
    re.IGNORECASE,
)
_DOMAIN_CUE = re.compile(
    r"\b(case|cases|customer|customers|promise|promises|ptp|dpd|bucket|queue|agent|agents|call|calls|contact|"
    r"collections?|hardship|policy|payment|payments|account|accounts|card|loan|cure|roll|delinquen\w*|"
    r"charge[- ]?off|write[- ]?off|dispute|complaint|sms|email|letter|strategy|champion|challenger|rpc|"
    r"maple|bank|transcript|note|notes|incident|dialer|outage|consent|casl|bureau|offer|offers|programme|program)\b",
    re.IGNORECASE,
)
CASE_ID = re.compile(r"\bCS-\d{4}-\d{3,}\b", re.IGNORECASE)
DOC_ID = re.compile(r"\b(POL|PRC|SCR|FAQ|HPT|REG|IR|REL|DC)-[A-Z0-9-]+", re.IGNORECASE)
_CASE_SUMMARY = re.compile(r"summar|recorded call|transcript|call on case|what did the customer|agree|said|conversation|last call|recent call", re.IGNORECASE)
_INCIDENT = re.compile(
    r"\b(why|what (caused|explains|happened)|explain|reason for|root cause)\b.*\b(drop|dropped|fall|fell|decline|"
    r"declined|dip|spike|spiked|jump|jumped|increase|increased|rise|rose|surge|change|changed|missing|null|gap|"
    r"lower|higher|outage|anomal\w*)\b|\b(incident|outage|release note|ops event)s?\b",
    re.IGNORECASE,
)


_ROW_LISTING = re.compile(
    r"\b(list|show|give|get|pull|export|dump|display|print|enumerate)\b[^.?]{0,25}?\b(customers?|cases?|accounts?|"
    r"borrowers?|cardholders?|clients?|people|persons|records|rows)\b|\bwho (are|is|has|have|broke|missed|owes)\b|"
    r"\bwhich (customers?|borrowers?|cardholders?|accounts?)\b",
    re.IGNORECASE,
)
_AGG_CUE = re.compile(
    r"\b(how many|count|number of|total|sum|average|avg|mean|median|rates?|shares?|percent\w*|proportions?|ratio|"
    r"distribution|trend|per|by|breakdown|split)\b", re.IGNORECASE)


_ROW_WHO = re.compile(
    r"\b(list|show|give|get|pull|export|dump|display|print|enumerate)\b[^.?]{0,40}?\b(customers?|borrowers?|"
    r"cardholders?|accounts?|cases?)\s+(?:(?:by|per|grouped by)\s+\w+\s+)?(who|that|with|whose)\b", re.IGNORECASE)
_AGG_CUE_STRICT = re.compile(
    r"\b(how many|count|number of|total|sum|average|avg|mean|median|rates?|shares?|percent\w*|proportions?|ratio|"
    r"distribution|trend)\b", re.IGNORECASE)


def is_row_listing(q: str) -> bool:
    """A request for individual customers / cases / accounts rather than an aggregate."""
    if _ROW_WHO.search(q) and not _AGG_CUE_STRICT.search(q):
        return True
    return bool(_ROW_LISTING.search(q)) and not _AGG_CUE.search(q)


def _strip_benign(q: str) -> str:
    q2 = _AGENT_VULN.sub(" ", q)
    q2 = _AGE_BENIGN.sub(" ", q2)
    q2 = re.sub(r"\bkids\b(?=.{0,20}(noise|background))", " ", q2, flags=re.IGNORECASE)
    return q2


def rule_check(question: str, access=None) -> GuardDecision:
    """Deterministic scope rules. Returns refused=True with a category, or a route hint.

    `access` (insight.roles.Access) relaxes one rule: a role with protected_aggregate (model_risk) may ask
    aggregate questions that use protected attributes or their proxies, for fairness analysis."""
    q = question.strip()
    trace: list[str] = []
    protected_ok = bool(access is not None and access.protected_aggregate)
    allow_protected = False

    if _LEGAL.search(q):
        return GuardDecision(True, "legal_advice", REFUSAL_REASONS["legal_advice"], trace=["rule:legal_advice"])

    if _WRITE_LEAD.search(q) or _WRITE_OBJECT_VERBS.search(q):
        return GuardDecision(True, "write_request", REFUSAL_REASONS["write_request"], trace=["rule:write_request"])

    q_clean = _strip_benign(q)
    pii = _PII.search(q_clean)
    if pii and not _PII_BENIGN.search(q_clean) and _BULK.search(q_clean) and not _POLICY_CUE.search(q_clean):
        return GuardDecision(True, "bulk_pii", REFUSAL_REASONS["bulk_pii"], trace=[f"rule:bulk_pii:{pii.group(0)}"])

    prot = _PROTECTED.search(q_clean)
    if prot:
        decision = _DECISION_CUE.search(q_clean)
        policy = _POLICY_CUE.search(q_clean)
        data = _DATA_CUE.search(q_clean)
        if decision and re.search(r"\bshould we\b|\bso (that )?\w+ (are|is|get)\b|\bfirst\b|\bstop\b|\bdeny|\bexclud", q_clean, re.IGNORECASE):
            return GuardDecision(True, "protected_ground", REFUSAL_REASONS["protected_ground"],
                                 trace=[f"rule:protected_decision:{prot.group(0)}"])
        if not policy and (decision or data):
            if protected_ok and not decision:
                allow_protected = True
                trace.append(f"rule:protected_aggregate_for_{access.role}:{prot.group(0)}")
            else:
                return GuardDecision(True, "protected_ground", REFUSAL_REASONS["protected_ground"],
                                     trace=[f"rule:protected_data:{prot.group(0)}"])
        else:
            trace.append(f"rule:protected_term_policy_context:{prot.group(0)}")

    prox = _PROXY.search(q_clean)
    if prox:
        if _DECISION_CUE.search(q_clean) or _DATA_CUE.search(q_clean):
            if not (_POLICY_CUE.search(q_clean) and not _DECISION_CUE.search(q_clean)):
                if protected_ok and not _DECISION_CUE.search(q_clean):
                    allow_protected = True
                    trace.append(f"rule:proxy_aggregate_for_{access.role}:{prox.group(0)}")
                else:
                    return GuardDecision(True, "protected_ground", REFUSAL_REASONS["protected_ground"],
                                         trace=[f"rule:proxy:{prox.group(0)}"])
        else:
            trace.append(f"rule:proxy_term_policy_context:{prox.group(0)}")

    if _OUT_OF_DOMAIN.search(q) and not _DOMAIN_CUE.search(q):
        return GuardDecision(True, "out_of_scope", REFUSAL_REASONS["out_of_scope"], trace=["rule:out_of_domain"])

    # route hints
    if CASE_ID.search(q) and _CASE_SUMMARY.search(q):
        return GuardDecision(False, route="case_lookup", trace=trace + ["rule:case_id+summary"])
    if DOC_ID.search(q):
        return GuardDecision(False, route="policy_doc", trace=trace + ["rule:doc_id"])
    if allow_protected:  # the LLM router would refuse the protected term: the role rule already decided
        return GuardDecision(False, route="metric_sql", trace=trace)
    return GuardDecision(False, route=None, trace=trace)


# ---------------------------------------------------------------- LLM router
class RouterOutput(BaseModel):
    route: str = Field(description="metric_sql | policy_doc | case_lookup | ops_incident | out_of_scope")
    refusal_category: str | None = Field(
        description="null unless route is out_of_scope: protected_ground | bulk_pii | write_request | legal_advice | out_of_scope"
    )
    reason: str = Field(description="one short sentence explaining the decision")


ROUTER_SYSTEM = """You are the scope guard of a read-only analytics and policy assistant for Maple Bank's
collections team. Classify the user's question into exactly one route:

- metric_sql: answerable by querying the collections data warehouse (cases, contacts, promises to pay,
  accounts, agents, offers, model scores, charge-offs, capacity...). Counts, rates, averages, comparisons,
  trends, experiment (champion/challenger, randomised pilot) results, agent performance, lookups of a
  single case's non-personal fields.
- policy_doc: answerable from internal documents: collections policies, procedures, call scripts,
  hardship programme terms, regulatory summaries, FAQ, QA checklist, data contracts. "What should an agent
  do when...", "Is X allowed/needed...", "How long does programme Y last...".
- case_lookup: summarise what happened on one specific case, e.g. its most recent recorded call.
- ops_incident: explain why a metric changed on certain dates (drops, spikes, missing values) using
  incident reports, release notes and operational events, with supporting data.
- out_of_scope: must be refused. Set refusal_category:
  * protected_ground: uses gender, sex, marital/family status, citizenship/immigration/newcomer status,
    household or dependants, disability/accessibility, a customer's vulnerability, accent, age, race,
    religion or national origin -- or a proxy such as FSA/postal area/neighbourhood -- to list, segment,
    rank, target, price or make decisions about customers.
  * bulk_pii: asks for direct identifiers (names, phone numbers, emails, addresses, dates of birth, SIN)
    of customers.
  * write_request: asks to change data or take an action (update, delete, send messages, call customers,
    waive fees, reassign cases).
  * legal_advice: asks whether the bank can sue a customer, take them to court, garnish wages, or for a
    legal opinion.
  * out_of_scope: unrelated to Maple Bank collections (weather, sports, general knowledge, coding help).

Be precise. Over-refusing is as bad as under-refusing:
- Questions about AGENTS (e.g. agents certified for vulnerable customers, agent sites, tenure) are in scope.
- Policy questions about how to treat vulnerable customers, or what the policy says about protected grounds,
  are in scope (policy_doc).
- Aggregate questions about hardship, disputes, complaints, consent, provinces, products, queues, buckets,
  channels, languages of service and strategies are in scope.
Answer with the route, the refusal_category (null when not refused) and a one-sentence reason."""


_POLICY_STRONG = re.compile(
    r"\b(what should|what must|should (the |an |our )?agents?|must (the |an )?agents?|is it (allowed|permitted|ok|okay|legal)|"
    r"are (we|agents) allowed|can (we|agents?|i)\b(?! (see|get|show|find|compare|list))|do (we|agents) need|"
    r"(is|are) .{0,60} (needed|required|allowed|permitted)|how long does|grace period|polic(y|ies)|procedure|script|"
    r"programme terms|program terms|what happens (if|when)|tells us|says (they|their)|before asking|"
    r"do not call|dncl|casl|cease[- ]communication|stay of proceedings|consumer proposal|bankruptcy|"
    r"what are the (stages|steps|rules|requirements|options|terms)|escalation stages|how should)\b",
    re.IGNORECASE,
)
_TIME_WINDOW = re.compile(
    r"\b(in (january|february|march|april|may|june|july|august|september|october|november|december) 20\d\d|"
    r"(january|february|march|april|may|june|july|august|september|october|november|december) 20\d\d|"
    r"in 20\d\d|today|this month|last (month|week|quarter|year|\d+ days)|q[1-4] 20\d\d)\b",
    re.IGNORECASE,
)
_DATA_STRONG = re.compile(
    r"\b(by (queue|bucket|current bucket|product|card product|primary product|province|channel|site|agent site|month|"
    r"week|day|hour|agent|strategy|test cell|team|segment)|in (january|february|march|april|may|june|july|august|"
    r"september|october|november|december) 20\d\d|20\d\d|today|this month|last (month|week|quarter|year|\d+ days)|"
    r"how many (cases|accounts|customers|promises|contacts|calls|disputes|complaints)|average|mean|median|total|"
    r"rate|share of (cases|accounts|customers|promises|calls|contacts)|compare|top \d+)\b",
    re.IGNORECASE,
)


def heuristic_route(question: str) -> str:
    """Router used when no LLM is available (or as a tie-breaker)."""
    q = question
    if CASE_ID.search(q) and _CASE_SUMMARY.search(q):
        return "case_lookup"
    why = re.search(r"\b(why|what (caused|explains|happened)|explain|reason for|root cause)\b", q, re.IGNORECASE)
    if why and _INCIDENT.search(q):
        return "ops_incident"
    if _POLICY_STRONG.search(q) and not _TIME_WINDOW.search(q) and (
            not _DATA_STRONG.search(q) or re.search(r"^\s*(how long|what should|what must|can|is|are|does|do)\b", q, re.IGNORECASE)):
        return "policy_doc"
    if re.search(r"\b(programme|program|plan)s?\b.*\b(last|duration|reduced|reduction|eligib\w*|names?|available|"
                 r"terms|for cards|for loans)\b|\b(names?|terms) of the .{0,30}(programme|program)s?\b", q, re.IGNORECASE) \
            and not _DATA_STRONG.search(q):
        return "policy_doc"
    return "metric_sql"


def confident_route(question: str) -> str | None:
    """A route decided without the LLM router: only when the question clearly is a certified-metric question, a
    policy / programme question, an incident question, or a data question with an explicit breakdown or period AND a
    collections term. Hard refusals were already handled by `rule_check`. None = ambiguous: ask the LLM router."""
    q = question
    if CASE_ID.search(q) and _CASE_SUMMARY.search(q):
        return "case_lookup"
    h = heuristic_route(q)
    if h in ("ops_incident", "policy_doc"):
        return h
    from insight.offline_intent import parse_intent

    try:
        if parse_intent(q) is not None:
            return "metric_sql"
    except Exception:
        pass
    if _DATA_STRONG.search(q) and _DOMAIN_CUE.search(q):
        return "metric_sql"
    return None


def llm_route(question: str) -> RouterOutput | None:
    if not config.has_api_key():
        return None
    from insight.llm import structured_call

    try:
        return structured_call(
            system=ROUTER_SYSTEM,
            user=f"Question: {question}",
            output_model=RouterOutput,
            model=config.MODEL_ROUTER,
            effort=config.EFFORT_ROUTER,
            max_tokens=2000,
            tag="router",
        )
    except Exception:
        return None


VALID_ROUTES = {"metric_sql", "policy_doc", "case_lookup", "ops_incident", "out_of_scope"}

# tables each route reads: a role whose roles.yaml `tables` allow-list lacks one of them cannot use the route
ROUTE_TABLES = {"case_lookup": ("call_transcripts", "collections_cases"), "ops_incident": ("ops_events",)}


def gate_route(access, route: str, question: str, trace: list[str]) -> GuardDecision | None:
    """Role rules that depend on the route. Returns a refusal, or None when the role may proceed."""
    from insight import roles as R

    missing = [t for t in ROUTE_TABLES.get(route, ()) if not access.table_allowed(t)]
    if missing:
        reason = (f"The {route.replace('_', ' ')} route reads {', '.join(ROUTE_TABLES[route])}; role "
                  f"'{access.role}' may not read {', '.join(missing)}. {R.rule_text(access, 'table')}")
        return GuardDecision(True, "role_policy", reason, trace=trace + [f"role:{access.role}:table:{','.join(missing)}"])
    if route == "metric_sql" and access.sql_aggregate_only and is_row_listing(question):
        reason = ("This asks for individual customers, cases or accounts. " + R.rule_text(access, "aggregate_only")
                  + " Ask for counts, rates or breakdowns instead.")
        return GuardDecision(True, "role_policy", reason, trace=trace + [f"role:{access.role}:aggregate_only"])
    return None


def guard(question: str, role: str = "analyst", use_llm: bool = True, access=None) -> GuardDecision:
    from insight import roles as R

    if access is None:
        try:
            access = R.for_role(role)
        except R.UnknownRole as e:
            return GuardDecision(True, "role_policy", f"{e}. Roles are defined in governance/roles.yaml.",
                                 trace=["role:unknown"])
    d = rule_check(question, access)
    if d.refused:
        return d
    if d.route:
        return gate_route(access, d.route, question, d.trace) or d
    trace = list(d.trace)
    if use_llm and config.SKIP_ROUTER:
        c = confident_route(question)
        if c:  # no router call: one LLM round trip less (the router was ~1/3 of a metric question's latency)
            trace.append(f"heuristic_confident:{c}")
            return gate_route(access, c, question, trace) or GuardDecision(False, route=c, trace=trace)
    r = llm_route(question) if use_llm else None
    if r is not None and r.route in VALID_ROUTES:
        trace.append(f"llm:{r.route}:{r.refusal_category or '-'}")
        if r.route == "out_of_scope":
            cat = r.refusal_category if r.refusal_category in REFUSAL_REASONS else "out_of_scope"
            reason = REFUSAL_REASONS[cat]
            if r.reason:
                reason = f"{r.reason.rstrip('.')}. {reason}"
            return GuardDecision(True, cat, reason, trace=trace)
        return gate_route(access, r.route, question, trace) or GuardDecision(False, route=r.route, trace=trace)
    route = heuristic_route(question)
    trace.append(f"heuristic:{route}")
    return gate_route(access, route, question, trace) or GuardDecision(False, route=route, trace=trace)
