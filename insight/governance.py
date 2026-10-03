"""Column sensitivity for Layer 2, from the data dictionary (+ our proxy list).

The validator blocks every column tagged `Direct PII` or `Protected attribute` in
DATA_DICTIONARY.xlsx (Columns sheet, Sensitivity column), plus proxies for protected
grounds that the dictionary tags only as quasi-identifiers or not at all (age, FSA,
postal code, salutation, vulnerability fields, child-benefit deposits, accent/voice).
If the glue workstream's `governance/column_tags.yaml` exists, its PII/protected tags
are added too.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from insight import config

# Proxies for protected grounds (organisers' list + POL-COLL-004 §4.6 + HANDOFF.md §2).
PROXY_COLUMNS = {
    "age", "age_band", "salutation",
    "fsa", "fsa_income_index", "urban_rural", "postal_code", "postal_code_raw", "geo_lat", "geo_lon",
    "centroid_lat", "centroid_lon",
    "cardholder_postal_raw", "borrower_postal_raw", "holder_postal_raw",
    "vulnerability_flag", "vulnerability_type", "vulnerability_source", "vulnerability_recorded_date",
    "vulnerability_review_date", "vulnerable_customer_flag", "vulnerability_disclosed_flag",
    "ccb_deposit_flag", "customer_accent_region", "agent_accent_region",
    "customer_pitch_mean_hz", "customer_pitch_std_hz", "customer_energy_mean_db",
    "customer_voice_id", "speaking_rate_wpm_customer", "customer_filler_rate", "customer_pause_count",
}

# Extra direct identifiers the dictionary does not tag.
EXTRA_PII = {"subject_name_reported", "licensed_insolvency_trustee_name", "relationship_manager_id",
             "employer_name", "payroll_descriptor_raw", "raw_description", "sms_text", "email_subject"}

_CACHE_FILE = config.CACHE / "sensitivity.json"


@lru_cache(maxsize=1)
def dictionary_sensitivity() -> dict[str, dict[str, str]]:
    """{table: {column: sensitivity}} for tagged columns (Direct PII / Quasi-identifier / Protected attribute)."""
    if _CACHE_FILE.exists() and _CACHE_FILE.stat().st_mtime >= config.DICTIONARY_XLSX.stat().st_mtime:
        return json.loads(_CACHE_FILE.read_text())
    out: dict[str, dict[str, str]] = {}
    try:
        import pandas as pd

        cols = pd.read_excel(config.DICTIONARY_XLSX, sheet_name="Columns")
        for _, r in cols.iterrows():
            s = r.get("Sensitivity")
            if isinstance(s, str) and s.strip():
                out.setdefault(str(r["Table"]), {})[str(r["Column"])] = s.strip()
    except Exception:  # fall back to schema.json tags
        schema = json.loads(config.SCHEMA_JSON.read_text())
        for t, meta in schema.items():
            for c in meta["columns"]:
                if c.get("sensitivity"):
                    out.setdefault(t, {})[c["name"]] = c["sensitivity"]
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_FILE.write_text(json.dumps(out, indent=1))
    except OSError:
        pass
    return out


def _yaml_tags() -> dict[str, set[str]]:
    p = config.REPO / "governance" / "column_tags.yaml"
    out: dict[str, set[str]] = {"pii": set(), "protected": set()}
    if not p.exists():
        return out
    try:
        import yaml

        doc = yaml.safe_load(p.read_text()) or {}
    except Exception:
        return out

    def walk(node, table=None):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str):
                    tag = v.lower()
                    if "pii" in tag and "quasi" not in tag:
                        out["pii"].add(str(k))
                    elif "protected" in tag or "proxy" in tag:
                        out["protected"].add(str(k))
                elif isinstance(v, list) and str(k).lower() in ("direct_pii", "pii", "protected", "protected_attribute", "proxies", "proxy"):
                    bucket = "pii" if "pii" in str(k).lower() else "protected"
                    out[bucket].update(str(x) for x in v if isinstance(x, str))
                else:
                    walk(v, k)
        elif isinstance(node, list):
            for x in node:
                walk(x, table)

    walk(doc)
    return out


@lru_cache(maxsize=1)
def blocked_columns() -> dict[str, str]:
    """{column_name: reason} for every column the Q&A layer must never read."""
    out: dict[str, str] = {}
    for _t, cols in dictionary_sensitivity().items():
        for c, s in cols.items():
            if s == "Direct PII":
                out[c] = "direct PII"
            elif s == "Protected attribute":
                out[c] = "protected attribute"
    for c in PROXY_COLUMNS:
        out.setdefault(c, "proxy for a protected ground")
    for c in EXTRA_PII:
        out.setdefault(c, "direct identifier")
    tags = _yaml_tags()
    for c in tags["pii"]:
        out.setdefault(c, "direct PII (governance tag)")
    for c in tags["protected"]:
        out.setdefault(c, "protected attribute (governance tag)")
    # transcript turn fields are nested JSON, not SQL columns
    out.pop("turn.text", None)
    return out


def is_blocked(column: str) -> str | None:
    return blocked_columns().get(column.lower()) or blocked_columns().get(column)


def blocked_in_table(table: str, columns: list[str]) -> set[str]:
    b = blocked_columns()
    return {c for c in columns if c in b}


def sensitivity_path() -> Path:
    return _CACHE_FILE
