"""Build governance/column_tags.yaml from the data dictionary.

Run:  uv run python governance/build_tags.py      (or: make tags)

Inputs
  maple_data/maple_collections_release/DATA_DICTIONARY.xlsx   sheet "Columns", column "Sensitivity"
  maple_data/maple_collections_release/schema/schema.json      columns missing from the dictionary

Output
  governance/column_tags.yaml   one entry per table.column with
    tag               Direct PII | Quasi-identifier | Protected attribute | Restricted | none
    proxy             true when the column is a proxy for a protected ground (blocked from decisions)
    decision_allowed  yes | safeguard_only | no   (default for features built on this column)
    ground            protected ground the column reveals (for offline fairness tests)
    dictionary_tag    the dictionary's own tag, only when we changed it
    reason            why we changed / flagged it

The dictionary only uses three tags (Direct PII, Quasi-identifier, Protected attribute). We add:
  * the organisers' full protected list (some of it is untagged in the dictionary, e.g. vulnerability_flag),
  * our proxy list (age, FSA geography, child-benefit deposits, voice/acoustic features, ...),
  * "Restricted" for financial-hardship data, which may only be used by the hardship safeguard.

Edit the rule tables below, never the YAML by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / "maple_data" / "maple_collections_release"
DICT_PATH = RELEASE / "DATA_DICTIONARY.xlsx"
SCHEMA_PATH = RELEASE / "schema" / "schema.json"
OUT_PATH = REPO / "governance" / "column_tags.yaml"

TAGS = ("Direct PII", "Quasi-identifier", "Protected attribute", "Restricted", "none")
DECISION_VALUES = ("yes", "safeguard_only", "no")

# --------------------------------------------------------------------------------------------
# 1. Organisers' protected list: gender, marital status, citizenship, household, newcomer,
#    accessibility, vulnerability, accent. Forced to "Protected attribute", decision_allowed=no.
# --------------------------------------------------------------------------------------------
ORGANISER_PROTECTED: dict[str, list[str]] = {
    "gender": ["customers.gender_code"],
    "marital_status": ["customers.marital_status"],
    "citizenship": ["customers.citizenship_status"],
    "household": [
        "customers.household_size",
        "customers.dependants_count",
        "deposit_accounts.ccb_deposit_flag",  # Canada Child Benefit deposit -> children in household
    ],
    "newcomer": ["customers.newcomer_program_flag", "customers.newcomer_arrival_date"],
    "accessibility": ["customers.accessibility_needs_flag", "customers.accessibility_type"],
    "vulnerability": [
        "customers.vulnerability_flag",
        "customers.vulnerability_type",
        "customers.vulnerability_source",
        "customers.vulnerability_recorded_date",
        "customers.vulnerability_review_date",
        "collections_cases.vulnerable_customer_flag",
        "contact_history.vulnerability_disclosed_flag",
    ],
    "accent": ["voice_samples.customer_accent_region"],
}

# --------------------------------------------------------------------------------------------
# 2. Proxies for protected grounds. proxy=true, decision_allowed=no. The dictionary tag is kept
#    (most are Quasi-identifier or untagged); views drop proxies for every role except model_risk.
#    Each entry: column -> (ground, reason)
# --------------------------------------------------------------------------------------------
PROXIES: dict[str, tuple[str, str]] = {
    # age
    "customers.age": ("age", "age is a protected ground under human-rights law; design blocks it"),
    "customers.age_band": ("age", "age band; design blocks it"),
    "customers.employment_status": ("age", "values 'retired' and 'student' encode age"),
    "customers.income_source": ("age", "value 'pension_cpp_oas' encodes age; 'social_assistance' disability"),
    "deposit_accounts.cpp_oas_deposit_flag": ("age", "CPP/OAS pension deposits encode age (OAS is 65+)"),
    # gender / marital status
    "customers.salutation": ("gender", "Mr./Ms./Mrs./Mme encode gender and marital status"),
    "customers.third_party_relationship": ("marital_status", "values spouse/child/parent encode family status"),
    "collections_cases.hardship_reason": (
        "marital_status",
        "values 'separation', 'disability', 'illness', 'bereavement' encode family status and disability",
    ),
    # citizenship / newcomer
    "customers.id_document_type": ("citizenship", "'passport' and 'pr_card' encode citizenship / newcomer status"),
    # household / child benefits
    "transactions.benefit_type": ("household", "values 'ccb' (child benefit) and 'oas' (age) encode household and age"),
    "deposit_accounts.provincial_benefit_flag": (
        "accessibility",
        "provincial social assistance includes disability support",
    ),
    # geography / income (FSA is a planted proxy for protected grounds)
    "customers.fsa": ("geography_income", "FSA is a planted proxy for protected grounds (organiser trap)"),
    "customers.urban_rural": ("geography_income", "design blocks urban_rural"),
    "customers.geo_lat": ("geography_income", "FSA centroid latitude"),
    "customers.geo_lon": ("geography_income", "FSA centroid longitude"),
    "geo_reference.fsa": ("geography_income", "FSA key of the income/geography reference"),
    "geo_reference.fsa_income_index": ("geography_income", "design blocks fsa_income_index"),
    "geo_reference.urban_rural": ("geography_income", "design blocks urban_rural"),
    "geo_reference.majority_language": ("geography_income", "neighbourhood language majority encodes ethnicity"),
    "geo_reference.centroid_lat": ("geography_income", "FSA centroid latitude"),
    "geo_reference.centroid_lon": ("geography_income", "FSA centroid longitude"),
    # vulnerability
    "collections_cases.escalation_reason": ("vulnerability", "value 'vulnerability' reveals a protected attribute"),
    "case_assignment_history.assignment_reason": ("vulnerability", "value 'vulnerability' reveals a protected attribute"),
    "case_assignment_history.certified_for_vulnerable_flag": (
        "vulnerability",
        "vulnerable customers are routed to certified agents, so this reveals vulnerability",
    ),
    # accent / voice / language
    "contact_history.language_used": ("accent", "value 'other' encodes first language / ethnicity"),
    "contact_history.interpreter_used_flag": ("accent", "interpreter use encodes language, newcomer or hearing needs"),
    "call_transcripts.asr_confidence_avg": ("accent", "speech-recognition confidence varies with accent"),
    "call_transcripts.wer_estimate": ("accent", "word error rate varies with accent"),
    "call_transcripts.diarization_confidence": ("accent", "voice feature"),
    "call_transcripts.code_switch_flag": ("accent", "language switching encodes first language / ethnicity"),
    "call_transcripts.turn.asr_confidence": ("accent", "speech-recognition confidence varies with accent"),
}

# Every acoustic / voice column of voice_samples is a proxy (accent, gender via pitch, household via 'kids' noise).
VOICE_PROXY_COLUMNS = [
    "agent_accent_region",
    "customer_voice_id",
    "agent_voice_id",
    "speaking_rate_wpm_customer",
    "speaking_rate_wpm_agent",
    "background_noise_type",
    "snr_db",
    "packet_loss_pct",
    "clipping_pct",
    "dead_air_sec",
    "hold_music_sec",
    "customer_pitch_mean_hz",
    "customer_pitch_std_hz",
    "customer_energy_mean_db",
    "customer_pause_count",
    "customer_filler_rate",
]
for _c in VOICE_PROXY_COLUMNS:
    PROXIES.setdefault(f"voice_samples.{_c}", ("accent", "voice/acoustic feature (design blocks voice features)"))

# --------------------------------------------------------------------------------------------
# 3. Restricted: financial-hardship data. decision_allowed=safeguard_only (it may only LOWER pressure).
# --------------------------------------------------------------------------------------------
RESTRICTED_HARDSHIP: list[str] = [
    "collections_cases.hardship_flag",
    "collections_cases.hardship_source",
    "collections_cases.hardship_reason",  # also a proxy (see above) -> decision_allowed=no wins
    "collections_cases.hardship_program_offered",
    "collections_cases.hardship_program_accepted",
    "collections_cases.hardship_plan_type",
    "collections_cases.hardship_plan_start",
    "collections_cases.hardship_plan_end",
    "card_accounts.hardship_program_flag",
    "card_accounts.hardship_program_type",
    "card_accounts.hardship_start_date",
    "card_accounts.hardship_end_date",
    "loan_accounts.hardship_program_flag",
    "loan_accounts.hardship_program_type",
    "loan_accounts.hardship_start_date",
    "loan_accounts.hardship_end_date",
    "contact_history.hardship_mentioned_flag",
    "case_assignment_history.hardship_flag_at_assignment",
    "deposit_accounts.ei_deposit_flag",
    "deposit_accounts.ei_first_deposit_date",
]

# Quasi-identifiers default to decision_allowed=no; these are contact-rule (guardrail) inputs.
QUASI_DECISION_YES = {"customers.province_code", "collections_cases.province_code"}

# Lineage / load-metadata columns: never decision features.
LINEAGE_COLUMNS = {
    "batch_id",
    "record_hash",
    "extract_ts",
    "src_system",
    "src_file_name",
    "cdc_operation",
    "is_deleted",
    "effective_from_ts",
    "effective_to_ts",
    "file_received_ts",
    "file_path",
    "checksum_sha256",
}


def _read_dictionary() -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(DICT_PATH, read_only=True)
    ws = wb["Columns"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) for h in rows[0]]
    out = []
    for r in rows[1:]:
        rec = dict(zip(header, r))
        if not rec.get("Table") or not rec.get("Column"):
            continue
        out.append(
            {
                "table": str(rec["Table"]).strip(),
                "column": str(rec["Column"]).strip(),
                "type": str(rec.get("Type") or "").strip(),
                "sensitivity": (str(rec["Sensitivity"]).strip() if rec.get("Sensitivity") else "none"),
                "source": "dictionary",
            }
        )
    return out


def _read_schema_extras(known: set[tuple[str, str]]) -> list[dict]:
    if not SCHEMA_PATH.exists():
        return []
    schema = json.loads(SCHEMA_PATH.read_text())
    out = []
    for table, spec in schema.items():
        for col in spec.get("columns", []):
            key = (table, col["name"])
            if key in known:
                continue
            out.append(
                {
                    "table": table,
                    "column": col["name"],
                    "type": col.get("type") or "",
                    "sensitivity": col.get("sensitivity") or "none",
                    "source": "schema.json",
                }
            )
    return out


def build() -> dict:
    if not DICT_PATH.exists():
        sys.exit(f"Data dictionary not found at {DICT_PATH}. Download the release first (see HANDOFF.md §3).")

    records = _read_dictionary()
    known = {(r["table"], r["column"]) for r in records}
    records += _read_schema_extras(known)
    all_keys = {f"{r['table']}.{r['column']}" for r in records}

    protected_ground = {col: ground for ground, cols in ORGANISER_PROTECTED.items() for col in cols}
    for ref in list(protected_ground) + list(PROXIES) + RESTRICTED_HARDSHIP + list(QUASI_DECISION_YES):
        if ref not in all_keys:
            sys.exit(f"Rule refers to unknown column {ref}: fix build_tags.py")

    columns: dict[str, dict[str, dict]] = {}
    grounds: dict[str, list[str]] = {}
    for r in records:
        key = f"{r['table']}.{r['column']}"
        dict_tag = r["sensitivity"] if r["sensitivity"] in TAGS else "none"
        tag = dict_tag
        entry: dict = {"tag": tag, "type": r["type"]}
        reasons = []

        if key in protected_ground:
            tag = "Protected attribute"
            entry["ground"] = protected_ground[key]
            if dict_tag != tag:
                reasons.append("organiser protected list")
        if key in RESTRICTED_HARDSHIP and tag == "none":
            tag = "Restricted"
            reasons.append("financial-hardship data: safeguard only")
        if key in PROXIES:
            ground, why = PROXIES[key]
            entry["proxy"] = True
            entry.setdefault("ground", ground)
            reasons.append(f"proxy: {why}")

        # decision_allowed default
        if tag == "Protected attribute" or entry.get("proxy"):
            decision = "no"
        elif tag == "Direct PII":
            decision = "no"
        elif tag == "Quasi-identifier":
            decision = "yes" if key in QUASI_DECISION_YES else "no"
            if key in QUASI_DECISION_YES:
                reasons.append("contact-rule (guardrail) input")
        elif tag == "Restricted" or key in RESTRICTED_HARDSHIP:
            decision = "safeguard_only"
        elif r["column"] in LINEAGE_COLUMNS:
            decision = "no"
        else:
            decision = "yes"

        entry["tag"] = tag
        entry["decision_allowed"] = decision
        if tag != dict_tag:
            entry["dictionary_tag"] = dict_tag
        if r["source"] != "dictionary":
            entry["source"] = r["source"]
        if reasons:
            entry["reason"] = "; ".join(reasons)
        # stable key order
        ordered = {k: entry[k] for k in ("tag", "proxy", "decision_allowed", "ground", "type", "dictionary_tag",
                                         "source", "reason") if k in entry}
        columns.setdefault(r["table"], {})[r["column"]] = ordered
        if "ground" in entry:
            grounds.setdefault(entry["ground"], []).append(key)

    flat = [e for t in columns.values() for e in t.values()]
    summary = {
        "tables": len(columns),
        "columns": len(flat),
        "by_tag": {t: sum(1 for e in flat if e["tag"] == t) for t in TAGS},
        "proxy": sum(1 for e in flat if e.get("proxy")),
        "by_decision_allowed": {d: sum(1 for e in flat if e["decision_allowed"] == d) for d in DECISION_VALUES},
        "changed_from_dictionary": sum(1 for e in flat if "dictionary_tag" in e),
        "blocked_from_decisions": sum(
            1 for e in flat if e["tag"] == "Protected attribute" or e.get("proxy")
        ),
    }

    return {
        "meta": {
            "generated_by": "governance/build_tags.py",
            "do_not_edit": "Generated file. Change the rules in governance/build_tags.py and re-run `make tags`.",
            "source": "DATA_DICTIONARY.xlsx (sheet Columns, column Sensitivity) + schema/schema.json",
            "snapshot_date": "2026-09-28",
            "vocabulary": {"tag": list(TAGS), "decision_allowed": list(DECISION_VALUES)},
            "rules": {
                "Protected attribute": "never in decisions or the gold C360; offline fairness tests only (model_risk)",
                "proxy": "stands in for a protected ground; never in decisions or the gold C360",
                "Restricted": "financial-hardship data; safeguard_only (may only lower pressure)",
                "Direct PII": "masked for agents, dropped for analysts; not a decision feature",
                "Quasi-identifier": "not a decision feature, except province_code (contact rules)",
            },
        },
        "summary": summary,
        "protected_grounds": {g: sorted(v) for g, v in sorted(grounds.items())},
        "columns": columns,
    }


def render_yaml(doc: dict) -> str:
    """Block style for meta/summary/grounds, one flow-style line per column (easy to diff and grep)."""

    def block(obj: dict) -> str:
        return yaml.safe_dump(obj, sort_keys=False, default_flow_style=False, width=400, allow_unicode=True)

    parts = [block({k: doc[k] for k in ("meta", "summary", "protected_grounds")}), "columns:\n"]
    for table, cols in doc["columns"].items():
        parts.append(f"  {table}:\n")
        for col, entry in cols.items():
            key = yaml.safe_dump(col, default_style=None).strip().removesuffix("...").strip()
            val = yaml.safe_dump(entry, sort_keys=False, default_flow_style=True, width=10_000).strip()
            parts.append(f"    {key}: {val}\n")
    text = "".join(parts)
    assert yaml.safe_load(text) == doc, "rendered YAML does not round-trip"
    return text


def main() -> None:
    doc = build()
    header = (
        "# GENERATED by governance/build_tags.py from the data dictionary. Do not edit by hand.\n"
        "# Regenerate: make tags   (uv run python governance/build_tags.py)\n"
    )
    OUT_PATH.write_text(header + render_yaml(doc))

    s = doc["summary"]
    print(f"Wrote {OUT_PATH.relative_to(REPO)}: {s['columns']} columns across {s['tables']} tables")
    print("  by tag:")
    for t, n in s["by_tag"].items():
        print(f"    {t:<22}{n:>6}")
    print(f"  proxies                 {s['proxy']:>6}")
    print("  decision_allowed:")
    for d, n in s["by_decision_allowed"].items():
        print(f"    {d:<22}{n:>6}")
    print(f"  blocked from decisions  {s['blocked_from_decisions']:>6}  (Protected attribute or proxy)")
    print(f"  changed from dictionary {s['changed_from_dictionary']:>6}")
    print("  protected grounds: " + ", ".join(f"{g}={len(v)}" for g, v in doc["protected_grounds"].items()))


if __name__ == "__main__":
    main()
