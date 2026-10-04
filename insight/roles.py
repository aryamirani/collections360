"""Per-role enforcement for Layer 2: one `Access` object per question, derived from governance/roles.yaml.

Single source of truth: `governance/roles.yaml` (via governance.views.role_policy) and
`governance/column_tags.yaml` (via governance.tags). Nothing in this module restates a role's columns,
tables or scope; it only translates the policy into Layer 2 decisions:

  * `Access.sql_aggregate_only`  aggregate_only: true, or any row scope other than `all`
    (Layer 2 SQL runs on the unscoped analytics views, so an agent or team lead may only see aggregates;
    their own-queue / own-team row scope is enforced on case look-ups instead)
  * `Access.protected_aggregate` Protected attribute: show (model_risk): protected attributes and proxies may
    be queried in aggregate, for fairness analysis only
  * `blocked_for(role)`          columns the validator rejects for that role: the Q&A blocklist
    (insight.governance: Direct PII, protected attributes, proxies) adjusted by the role's column policy
  * `case_scope_violation`       own_queue / own_team / table allow-list checks for case look-ups
  * a ContextVar (`current`) carries the Access to `nl2sql.run_sql`, so every SQL statement a route executes
    (LLM, certified template, offline parser, UI recompile) goes through the same role-aware validator.

Direct PII is never returned by Layer 2, whatever the role (stricter than the `mask` / `show` columns policy,
which governs the masked secure views used by the agent desktop and the steward UI).
"""

from __future__ import annotations

import contextvars
import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from governance import tags as gtags
from governance.views import load_roles, role_policy
from insight import config
from insight.governance import blocked_columns


class UnknownRole(ValueError):
    pass


class RoleViolation(PermissionError):
    """A statement or request breaks the role's policy. `category` is a scope-guard refusal category."""

    def __init__(self, category: str, reason: str):
        super().__init__(reason)
        self.category = category
        self.reason = reason


@dataclass(frozen=True)
class Access:
    role: str
    agent_id: str | None = None
    team_id: str | None = None

    @property
    def policy(self) -> dict:
        return role_policy(self.role)

    @property
    def label(self) -> str:
        return self.policy.get("label", self.role)

    @property
    def row_scope(self) -> str:
        return self.policy.get("row_scope", "all")

    @property
    def sql_aggregate_only(self) -> bool:
        return bool(self.policy.get("aggregate_only")) or self.row_scope != "all"

    @property
    def protected_aggregate(self) -> bool:
        """Protected attributes and proxies visible (model_risk), aggregated, for fairness testing."""
        c = self.policy.get("columns", {})
        return c.get("Protected attribute") == "show" and self.policy.get("proxy") == "show"

    @property
    def tables(self):
        return self.policy.get("tables", "*")

    @property
    def min_group_size(self) -> int:
        return int(self.policy.get("min_group_size", 10))

    @property
    def allow_columns(self) -> set[str]:
        return set(self.policy.get("allow_columns", []))

    def table_allowed(self, table: str) -> bool:
        t = self.tables
        return t == "*" or table in t

    def scope_text(self) -> str:
        if self.row_scope == "own_queue":
            return f"agent {self.agent_id}'s queue" if self.agent_id else "the signed-in agent's queue"
        if self.row_scope == "own_team":
            return f"team {self.team_id}" if self.team_id else "the signed-in team lead's team"
        return "all cases"


def known_roles() -> list[str]:
    return sorted(load_roles()["roles"])


def for_role(role: str | None, agent_id: str | None = None, team_id: str | None = None) -> Access:
    r = (role or "analyst").strip()
    if r not in load_roles()["roles"]:
        raise UnknownRole(f"unknown role {r!r}; expected one of {known_roles()}")
    return Access(r, (agent_id or None), (team_id or None))


# ---------------------------------------------------------------- context
_CURRENT: contextvars.ContextVar[Access | None] = contextvars.ContextVar("insight_access", default=None)


def set_current(access: Access | None):
    return _CURRENT.set(access)


def reset_current(token) -> None:
    _CURRENT.reset(token)


def current() -> Access:
    """The Access of the running question; analyst (the most restrictive aggregate role) when none is set."""
    return _CURRENT.get() or Access("analyst")


# ---------------------------------------------------------------- columns
# per-row keys: grouping by these turns an aggregate into a customer / case / transaction listing
ROW_KEYS = {
    "account_id", "bank_subject_ref", "call_recording_id", "card_account_id", "case_id", "chat_session_id",
    "coll_customer_ref", "contact_id", "crm_customer_id", "current_ptp_id", "customer_uuid", "deposit_account_id",
    "duplicate_of_crm_id", "entity_id", "last_note_id", "loan_id", "note_id", "offer_id", "primary_account_id",
    "ptp_id", "score_id", "src_customer_ref", "transcript_id", "txn_id", "voice_sample_id", "golden_customer_id",
    "source_key", "steward_item_id", "bureau_request_id", "reversal_of_txn_id", "target_account_id", "assignment_id",
}
_ROW_KEY_RE = re.compile(r"^(record_id\w*|golden_\w*|steward_item\w*)$", re.IGNORECASE)


def is_row_key(column: str) -> bool:
    c = column.lower()
    return c in ROW_KEYS or bool(_ROW_KEY_RE.match(c))


def _category(reason: str) -> str:
    return "bulk_pii" if ("PII" in reason or "identifier" in reason) else "protected_ground"


@lru_cache(maxsize=16)
def blocked_for(role: str) -> dict[str, tuple[str, str]]:
    """{column: (refusal category, reason)} the validator rejects for `role`."""
    acc = Access(role)
    pol = acc.policy
    out: dict[str, tuple[str, str]] = {}
    for col, reason in blocked_columns().items():
        cat = _category(reason)
        if cat == "protected_ground" and acc.protected_aggregate:
            continue  # model_risk: protected attributes and proxies are readable, in aggregate
        out[col] = (cat, reason)
    cols = pol.get("columns", {})
    for tag in ("Quasi-identifier", "Restricted"):
        if cols.get(tag) == "drop":
            for key, e in gtags.column_entries().items():
                bare = key.split(".", 1)[1]
                if e.get("tag") == tag and bare not in acc.allow_columns:
                    out.setdefault(bare, ("role_policy", f"{tag.lower()} column dropped for this role"))
    return out


@lru_cache(maxsize=16)
def protected_columns() -> frozenset[str]:
    """Columns that only a protected_aggregate role may read (for audit logging and caveats)."""
    return frozenset(c for c, r in blocked_columns().items() if _category(r) == "protected_ground")


def touches_protected(sql: str | None) -> list[str]:
    if not sql:
        return []
    import sqlglot
    from sqlglot import exp

    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return []
    prot = protected_columns()
    return sorted({(c.name or "").lower() for c in tree.find_all(exp.Column)} & {p.lower() for p in prot})


# ---------------------------------------------------------------- explanations (name the role rule)
def rule_text(access: Access, category: str | None) -> str:
    r, pol = access.role, access.policy
    cols = pol.get("columns", {})
    if category == "protected_ground":
        if access.protected_aggregate:
            return (f"Role '{r}' (roles.yaml purpose: {pol.get('purpose', 'fairness_testing_and_audit_only')}) may "
                    "read protected attributes only as aggregates for fairness analysis; decisions, rankings and "
                    "customer-level lists on protected grounds are refused for every role.")
        return (f"Role '{r}' ({access.label}): roles.yaml columns.Protected attribute = "
                f"{cols.get('Protected attribute', 'drop')}, proxy = {pol.get('proxy', 'drop')}. Only role "
                "'model_risk' may use them, aggregated, for fairness testing.")
    if category == "bulk_pii":
        return (f"Role '{r}' ({access.label}): roles.yaml columns.Direct PII = {cols.get('Direct PII', 'drop')}; "
                "Layer 2 never returns direct identifiers for any role.")
    if category == "write_request":
        return (f"Role '{r}': Layer 2 is read-only (roles.yaml read_only: {pol.get('read_only')}); allowed actions "
                f"are {pol.get('actions', [])} in the case workflow.")
    if category == "aggregate_only":
        return (f"Role '{r}' ({access.label}): roles.yaml aggregate_only: {pol.get('aggregate_only')}, row_scope: "
                f"{access.row_scope}; Layer 2 returns aggregates only for this role (groups under "
                f"{config.K_ANON} are suppressed).")
    if category == "table":
        return (f"Role '{r}' ({access.label}): roles.yaml tables allow-list is {pol.get('tables')}.")
    if category == "case_scope":
        return (f"Role '{r}' ({access.label}): roles.yaml row_scope {access.row_scope} "
                f"(case look-ups only for {access.scope_text()}).")
    return f"Role '{r}' ({access.label})."


def schema_profile(access: Access) -> str:
    """Key under which the SQL planner's cached prompt prefix is shared: roles with the same readable columns
    and tables use the same text (and so the same provider-side cache entry)."""
    import hashlib

    h = hashlib.sha1(json.dumps([sorted(blocked_for(access.role)), access.tables], default=str).encode())
    return h.hexdigest()[:10]


def violation(access: Access, category: str, message: str) -> RoleViolation:
    return RoleViolation(category if category in ("protected_ground", "bulk_pii", "write_request") else "role_policy",
                         f"{message} {rule_text(access, category)}".strip())


def prompt_note(access: Access) -> str:
    """One paragraph for the SQL planner's user message: what this role may query."""
    parts = [f"Role {access.role} ({access.label})."]
    if access.sql_aggregate_only:
        parts.append("Return AGGREGATE results only (GROUP BY / aggregate functions); never one row per customer, "
                     "case, account or contact, and never group by an identifier column.")
    if access.protected_aggregate:
        parts.append("Protected attributes and proxies (e.g. customers.gender_code, marital_status, "
                     "citizenship_status, age_band; join collections_cases.coll_customer_ref = "
                     "customers.crm_customer_id) are readable here, in aggregate, for fairness analysis only.")
    elif access.tables != "*":
        parts.append(f"Only these tables are readable: {', '.join(access.tables)}.")
    return " ".join(parts)


# ---------------------------------------------------------------- case look-ups
_CASE_REQ_TABLES = ("call_transcripts", "collections_cases")


def case_scope_violation(access: Access, case_id: str) -> RoleViolation | None:
    """None when `access` may look up `case_id`; else the violation (own queue / own team / table allow-list)."""
    missing = [t for t in _CASE_REQ_TABLES if not access.table_allowed(t)]
    if missing:
        return violation(access, "table", f"Case look-ups read {', '.join(_CASE_REQ_TABLES)}; role "
                                          f"'{access.role}' may not read {', '.join(missing)}.")
    if access.row_scope == "all":
        return None
    key, who, col = (("agent_id", access.agent_id, "assigned_agent_id") if access.row_scope == "own_queue"
                     else ("team_id", access.team_id, "assigned_team"))
    if not who:
        return violation(access, "case_scope", f"Case look-ups need the signed-in {key} for role '{access.role}'.")
    from insight.catalog import get_catalog

    cid = case_id.upper().replace("'", "")
    who_sql = str(who).replace("'", "''")
    rows = get_catalog().query(
        f"SELECT 1 FROM collections_cases WHERE case_id = '{cid}' AND {col} = '{who_sql}' LIMIT 1")[1]
    if rows:
        return None
    return violation(access, "case_scope", f"Case {cid} is not in {access.scope_text()}.")


# ---------------------------------------------------------------- audit trail
AUDIT_LOG = config.DATA / "logs" / "insight_access.jsonl"


def audit(access: Access, question: str, route: str, refused: bool, detail: dict | None = None) -> None:
    """Append one line for every protected-attribute query and every role refusal (data/ is gitignored)."""
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG, "a") as f:
            f.write(json.dumps({"ts": time.time(), "role": access.role, "agent_id": access.agent_id,
                                "team_id": access.team_id, "question": question[:300], "route": route,
                                "refused": refused, **(detail or {})}, default=str) + "\n")
    except OSError:
        pass
