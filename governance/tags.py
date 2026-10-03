"""Read access to governance/column_tags.yaml (and the gold contract) for every layer.

    from governance.tags import lookup, is_blocked
    e = lookup("customers", "age_band")     # {'tag': 'Quasi-identifier', 'proxy': True, 'decision_allowed': 'no', ...}
    is_blocked(e)                           # True -> never in decisions / gold C360

`lookup` resolves silver/gold/derived tables too:
  1. exact `table.column` from column_tags.yaml (silver tables keep source table names)
  2. gold tables described by a contract in contracts/ (c360_customer)
  3. the same bare column name in any source table (most restrictive wins)
  4. name heuristics for clearly sensitive derived names (gender, newcomer, phone, ...)
  5. otherwise tag "none", decision_allowed "yes", resolved_by "default"
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
TAGS_PATH = REPO / "governance" / "column_tags.yaml"
CONTRACTS_DIR = REPO / "contracts"

TAGS = ("Direct PII", "Quasi-identifier", "Protected attribute", "Restricted", "none")
DECISION_VALUES = ("yes", "safeguard_only", "no")

# most restrictive first
_SEVERITY = {"Protected attribute": 5, "proxy": 4, "Direct PII": 3, "Restricted": 2, "Quasi-identifier": 1, "none": 0}

# derived-name heuristics (only used when the column is unknown everywhere)
_BLOCKED_NAME_RE = re.compile(
    r"gender|marital|citizenship|household|dependant|newcomer|accessib|vulnerab|accent|"
    r"child_benefit|ccb_|age_band|customer_age|age_years|^age$|fsa_income|urban_rural|^fsa$|_fsa$|"
    r"pitch_|voice_feature|speaking_rate|salutation",
    re.I,
)
_PII_NAME_RE = re.compile(r"(^|_)(first_name|last_name|full_name|phone|email|address_line|date_of_birth|dob)(_|$)", re.I)

GOLD_CONTRACTS = {"c360_customer": "c360_customer.yaml"}


def normalise_decision(value: Any) -> str:
    """YAML 1.1 turns bare yes/no into booleans; map them back."""
    if value is True:
        return "yes"
    if value is False or value is None:
        return "no"
    v = str(value).strip().lower()
    if v in ("true", "y"):
        return "yes"
    if v in ("false", "n"):
        return "no"
    return v


@lru_cache(maxsize=4)
def load_tags(path: str | None = None) -> dict:
    p = Path(path) if path else TAGS_PATH
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `make tags` (uv run python governance/build_tags.py)")
    doc = yaml.safe_load(p.read_text())
    for cols in doc["columns"].values():
        for e in cols.values():
            e["decision_allowed"] = normalise_decision(e.get("decision_allowed"))
            e.setdefault("proxy", False)
    return doc


def column_entries() -> dict[str, dict]:
    """{'table.column': entry} for every source column in column_tags.yaml."""
    out = {}
    for table, cols in load_tags()["columns"].items():
        for col, e in cols.items():
            out[f"{table}.{col}"] = e
    return out


def severity(entry: dict) -> int:
    if entry.get("tag") == "Protected attribute":
        return _SEVERITY["Protected attribute"]
    if entry.get("proxy"):
        return _SEVERITY["proxy"]
    return _SEVERITY.get(entry.get("tag", "none"), 0)


def is_blocked(entry: dict) -> bool:
    """Protected attribute or proxy: never in a decision feature list or the gold C360."""
    return entry.get("tag") == "Protected attribute" or bool(entry.get("proxy"))


@lru_cache(maxsize=1)
def _by_bare_name() -> dict[str, dict]:
    best: dict[str, dict] = {}
    for key, e in column_entries().items():
        col = key.split(".", 1)[1]
        if col not in best or severity(e) > severity(best[col]):
            best[col] = {**e, "resolved_from": key}
    return best


@lru_cache(maxsize=8)
def contract_columns(table: str) -> dict[str, dict]:
    fname = GOLD_CONTRACTS.get(table)
    if not fname or not (CONTRACTS_DIR / fname).exists():
        return {}
    doc = yaml.safe_load((CONTRACTS_DIR / fname).read_text())
    out = {}
    for c in doc.get("schema", {}).get("columns", []):
        sens = c.get("sensitivity") or "none"
        out[c["name"]] = {
            "tag": sens if sens in TAGS else "none",
            "proxy": False,
            "decision_allowed": normalise_decision(c.get("decision_allowed", "yes")),
            "type": c.get("type", ""),
        }
    return out


def _strip_layer_prefix(table: str) -> str:
    t = table.split(".")[-1]
    for prefix in ("silver_", "stg_", "bronze_", "gold_", "v_"):
        if t.startswith(prefix):
            t = t[len(prefix):]
    return t


def lookup(table: str | None, column: str) -> dict:
    """Resolve the governance entry for (table, column). Always returns a dict with tag/proxy/decision_allowed."""
    entries = column_entries()
    col = column.strip()
    if table:
        t = _strip_layer_prefix(table)
        if f"{t}.{col}" in entries:
            return {**entries[f"{t}.{col}"], "resolved_by": "exact"}
        cc = contract_columns(t)
        if col in cc:
            return {**cc[col], "resolved_by": "contract"}
    bare = _by_bare_name()
    if col in bare:
        return {**bare[col], "resolved_by": "bare_name"}
    if _BLOCKED_NAME_RE.search(col):
        return {"tag": "none", "proxy": True, "decision_allowed": "no", "resolved_by": "name_heuristic",
                "reason": "column name suggests a protected attribute or proxy"}
    if _PII_NAME_RE.search(col):
        return {"tag": "Direct PII", "proxy": False, "decision_allowed": "no", "resolved_by": "name_heuristic"}
    return {"tag": "none", "proxy": False, "decision_allowed": "yes", "resolved_by": "default"}


def blocked_columns() -> set[str]:
    """'table.column' keys that are Protected attributes or proxies."""
    return {k for k, e in column_entries().items() if is_blocked(e)}


def blocked_bare_names() -> set[str]:
    return {k.split(".", 1)[1] for k in blocked_columns()}


def protected_grounds() -> dict[str, list[str]]:
    """{ground: ['table.column', ...]} for offline fairness tests (model_risk only)."""
    return load_tags().get("protected_grounds", {})


def summary() -> dict:
    return load_tags().get("summary", {})
