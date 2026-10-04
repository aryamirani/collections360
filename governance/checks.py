"""Governance checks used by the CI blocker (tests/test_governance.py) and by other layers at build time.

    from governance.checks import check_feature_list, check_contract, check_schema_columns
    violations = check_feature_list(load_feature_list("features/feature_list.yaml"))
    assert not violations, "\n".join(map(str, violations))

feature_list.yaml format (owned by Layer 3, read here), PLAN.md §5:

    features:
      - feature_name: worst_dpd_trend_3m        # also accepted: name
        entity: case_id                         # golden_customer_id | case_id | agent_id | account_key
        family: delinquency                     # delinquency | payments | promises | cashflow | bureau |
                                                #   contactability | text | ...
        source: [card_accounts.dpd_m01, loan_accounts.dpd_m01]   # 'table.column' list or comma string
        decision_allowed: yes                   # yes | safeguard_only | no
        owner: naman

Rules (any violation fails CI):
  F1  a feature used in decisions (yes / safeguard_only) must not be named like a protected attribute/proxy
  F2  ... and must not read any source column tagged Protected attribute or proxy
  F3  a feature reading financial-hardship data (Restricted / safeguard_only sources) must be safeguard_only or no
  F4  a feature used in decisions must not read Direct PII / Quasi-identifier / lineage columns
      (decision_allowed=no), except free-text sources for family=text features
  F5  decision_allowed must be one of yes | safeguard_only | no
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from governance.tags import DECISION_VALUES, is_blocked, lookup, normalise_decision

FREE_TEXT_SOURCES = {
    "agent_notes.note_text",
    "call_transcripts.turns",
    "call_transcripts.turn.text",
    "contact_history.sms_reply_text",
}


@dataclass(frozen=True)
class Violation:
    rule: str
    subject: str
    column: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.subject}: {self.column}: {self.detail}"


def _split_sources(src) -> list[str]:
    if src is None:
        return []
    if isinstance(src, str):
        return [s.strip() for s in src.replace(";", ",").split(",") if s.strip()]
    out: list[str] = []
    for s in src:
        out.extend(_split_sources(s))
    return out


def _resolve(ref: str) -> dict:
    """'table.column' (or bare column) -> governance entry. 'gold.c360_customer.x' style refs are accepted."""
    parts = ref.split(".")
    if len(parts) > 2 and parts[0] in ("gold", "silver", "bronze", "features", "data", "main"):
        ref = ".".join(parts[1:])
    if "." in ref:
        table, col = ref.split(".", 1)
        return lookup(table, col)
    return lookup(None, ref)


def load_feature_list(path: str | Path) -> list[dict]:
    doc = yaml.safe_load(Path(path).read_text()) or []
    feats = doc.get("features", []) if isinstance(doc, dict) else doc
    out = []
    for f in feats:
        f = dict(f)
        f["feature_name"] = f.get("feature_name") or f.get("name")
        f["decision_allowed"] = normalise_decision(f.get("decision_allowed", "yes"))
        f["source"] = _split_sources(f.get("source", f.get("sources")))
        out.append(f)
    return out


def check_feature_list(features: Iterable[dict]) -> list[Violation]:
    violations: list[Violation] = []
    for f in features:
        name = f.get("feature_name") or f.get("name") or "<unnamed>"
        decision = normalise_decision(f.get("decision_allowed", "yes"))
        family = str(f.get("family", "")).lower()
        sources = _split_sources(f.get("source", f.get("sources")))
        # quasi-identifiers used only inside a comparison (the feature is the match flag, e.g. payroll payer vs declared
        # employer). Never protected attributes or proxies: F2 below still blocks those.
        comparison_only = set(_split_sources(f.get("comparison_only")))
        if decision not in DECISION_VALUES:
            violations.append(Violation("F5", name, "-", f"decision_allowed={decision!r} not in {DECISION_VALUES}"))
            continue
        if decision == "no":
            continue  # registered but never used in decisions (e.g. fairness-only)

        own = lookup(None, name)
        if is_blocked(own) and own.get("resolved_by") in ("bare_name", "name_heuristic"):
            violations.append(Violation("F1", name, name, "feature name matches a protected attribute / proxy"))

        for ref in sources:
            e = _resolve(ref)
            if is_blocked(e):
                kind = "Protected attribute" if e.get("tag") == "Protected attribute" else "proxy"
                violations.append(Violation("F2", name, ref, f"source is a {kind} (ground: {e.get('ground', '?')})"))
                continue
            if e.get("decision_allowed") == "safeguard_only" and decision != "safeguard_only":
                violations.append(
                    Violation("F3", name, ref, "hardship source: feature must be decision_allowed=safeguard_only")
                )
            if e.get("decision_allowed") == "no":
                if ref in FREE_TEXT_SOURCES and family == "text":
                    continue
                if ref in comparison_only and e.get("tag") == "Quasi-identifier" and not e.get("proxy"):
                    continue
                violations.append(
                    Violation("F4", name, ref, f"source has decision_allowed=no (tag: {e.get('tag')})")
                )
    return violations


def check_schema_columns(table: str, columns: Iterable[str]) -> list[Violation]:
    """No Protected attribute / proxy column in a gold table's physical schema."""
    out = []
    for c in columns:
        e = lookup(None, c)  # bare-name resolution on purpose: catches carried-through source columns
        if is_blocked(e):
            out.append(Violation("Q8", table, c, f"blocked column in gold schema ({e.get('resolved_from', c)})"))
    return out


def check_contract(contract: dict) -> list[Violation]:
    """Q8 of the gold contract: no Protected attribute / proxy column, by name, declared tag, or lineage."""
    table = contract.get("dataset", {}).get("name", "c360_customer")
    cols = contract.get("schema", {}).get("columns", [])
    out = check_schema_columns(table, [c["name"] for c in cols])
    for c in cols:
        sens = str(c.get("sensitivity", "none"))
        if sens == "Protected attribute" or c.get("proxy"):
            out.append(Violation("Q8", table, c["name"], f"declared sensitivity {sens!r} / proxy is not allowed"))
        if normalise_decision(c.get("decision_allowed", "yes")) not in DECISION_VALUES:
            out.append(Violation("F5", table, c["name"], "invalid decision_allowed"))
        for ref in _split_sources(c.get("sources")):
            if "." not in ref:
                continue
            e = _resolve(ref)
            if is_blocked(e) and e.get("resolved_by") == "exact":
                out.append(Violation("Q8", table, c["name"], f"derived from blocked source {ref}"))
    return out
