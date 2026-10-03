"""CI blocker: no protected attribute or proxy in decisions or in the gold C360.

Runs without the dataset (column_tags.yaml and the contract are committed). Dictionary-coverage tests skip
when maple_data/ is absent. The feature-list test skips until Layer 3 writes features/feature_list.yaml.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from governance.checks import check_contract, check_feature_list, check_schema_columns, load_feature_list
from governance.tags import DECISION_VALUES, TAGS, column_entries, is_blocked, load_tags, lookup

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / "maple_data" / "maple_collections_release"
DICTIONARY = RELEASE / "DATA_DICTIONARY.xlsx"
SCHEMA_JSON = RELEASE / "schema" / "schema.json"
CONTRACT = REPO / "contracts" / "c360_customer.yaml"
FEATURE_LIST = REPO / "features" / "feature_list.yaml"
GOLD_C360 = REPO / "data" / "gold" / "c360_customer.parquet"

# The organisers' protected list (HANDOFF.md §2), each mapped to the dataset columns that carry it.
ORGANISER_PROTECTED = {
    "gender": ["customers.gender_code"],
    "marital status": ["customers.marital_status"],
    "citizenship": ["customers.citizenship_status"],
    "household": ["customers.household_size", "customers.dependants_count"],
    "newcomer": ["customers.newcomer_program_flag", "customers.newcomer_arrival_date"],
    "accessibility": ["customers.accessibility_needs_flag", "customers.accessibility_type"],
    "vulnerability": [
        "customers.vulnerability_flag",
        "customers.vulnerability_type",
        "customers.vulnerability_review_date",
        "collections_cases.vulnerable_customer_flag",
        "contact_history.vulnerability_disclosed_flag",
    ],
    "accent": ["voice_samples.customer_accent_region"],
    "child benefit": ["deposit_accounts.ccb_deposit_flag"],
}

# Our proxies (design p.4 + HANDOFF.md §2): must be blocked from decisions.
OUR_PROXIES = [
    "customers.age",
    "customers.age_band",
    "geo_reference.fsa_income_index",
    "customers.urban_rural",
    "geo_reference.urban_rural",
    "customers.fsa",
    "transactions.benefit_type",
    "voice_samples.customer_pitch_mean_hz",
    "voice_samples.customer_energy_mean_db",
    "voice_samples.speaking_rate_wpm_customer",
    "collections_cases.hardship_reason",
]


# ----------------------------------------------------------------------------------- tag file


def test_tag_file_is_well_formed():
    doc = load_tags()
    entries = column_entries()
    assert len(entries) > 1000
    for key, e in entries.items():
        assert e["tag"] in TAGS, key
        assert e["decision_allowed"] in DECISION_VALUES, key
        if is_blocked(e):
            assert e["decision_allowed"] == "no", f"{key} is protected/proxy but decision_allowed={e['decision_allowed']}"
        if e["tag"] == "Direct PII":
            assert e["decision_allowed"] == "no", key
    assert doc["summary"]["columns"] == len(entries)


@pytest.mark.parametrize("ground,cols", ORGANISER_PROTECTED.items())
def test_organiser_protected_list_is_tagged_protected(ground, cols):
    entries = column_entries()
    for c in cols:
        assert c in entries, f"{c} missing from column_tags.yaml"
        assert entries[c]["tag"] == "Protected attribute", f"{ground}: {c} is {entries[c]['tag']}"
        assert entries[c]["decision_allowed"] == "no"


@pytest.mark.parametrize("col", OUR_PROXIES)
def test_our_proxies_are_blocked(col):
    e = column_entries()[col]
    assert is_blocked(e), f"{col} must be tagged proxy or Protected attribute"
    assert e["decision_allowed"] == "no"


def test_hardship_data_is_safeguard_only():
    entries = column_entries()
    for c in ["collections_cases.hardship_flag", "collections_cases.hardship_source",
              "loan_accounts.hardship_program_flag", "contact_history.hardship_mentioned_flag"]:
        assert entries[c]["tag"] == "Restricted"
        assert entries[c]["decision_allowed"] == "safeguard_only"


@pytest.mark.skipif(not DICTIONARY.exists(), reason="dataset not downloaded (maple_data/ absent)")
def test_tags_cover_every_dictionary_column():
    import openpyxl

    ws = openpyxl.load_workbook(DICTIONARY, read_only=True)["Columns"]
    rows = list(ws.iter_rows(values_only=True))[1:]
    dict_cols = {f"{r[0]}.{r[1]}": (r[6] or "none") for r in rows if r[0] and r[1]}
    entries = column_entries()
    missing = sorted(set(dict_cols) - set(entries))
    assert not missing, f"{len(missing)} dictionary columns untagged, e.g. {missing[:5]}: run `make tags`"
    # we may only tighten the dictionary's tags, never loosen them
    for key, dict_tag in dict_cols.items():
        e = entries[key]
        if dict_tag == "Protected attribute":
            assert e["tag"] == "Protected attribute", key
        if dict_tag == "Direct PII":
            assert e["tag"] == "Direct PII", key


@pytest.mark.skipif(not SCHEMA_JSON.exists(), reason="dataset not downloaded (maple_data/ absent)")
def test_tags_cover_schema_json():
    schema = json.loads(SCHEMA_JSON.read_text())
    entries = column_entries()
    missing = [f"{t}.{c['name']}" for t, s in schema.items() for c in s["columns"] if f"{t}.{c['name']}" not in entries]
    assert not missing, missing[:5]


# ----------------------------------------------------------------------------------- gold C360


def test_gold_contract_has_no_protected_or_proxy_columns():
    contract = yaml.safe_load(CONTRACT.read_text())
    violations = check_contract(contract)
    assert not violations, "\n".join(map(str, violations))


def test_gold_contract_excludes_vulnerability_and_accessibility():
    contract = yaml.safe_load(CONTRACT.read_text())
    names = {c["name"] for c in contract["schema"]["columns"]}
    banned = {"vulnerability_flag", "vulnerability_type", "vulnerability_review_date", "vulnerable_customer_flag",
              "accessibility_needs_flag", "accessibility_type", "gender_code", "marital_status", "citizenship_status",
              "household_size", "dependants_count", "newcomer_program_flag", "age", "age_band", "fsa",
              "fsa_income_index", "urban_rural", "ccb_deposit_flag", "hardship_reason"}
    assert not names & banned, names & banned


def test_gold_contract_shape():
    c = yaml.safe_load(CONTRACT.read_text())
    for key in ("contract_id", "version", "owners", "dataset", "refresh", "schema", "quality_rules",
                "allowed_uses", "prohibited_uses", "support_and_change"):
        assert key in c, f"contract missing {key}"
    ids = [r["id"] for r in c["quality_rules"]]
    for q in [f"Q{i}" for i in range(1, 9)]:
        assert q in ids
    pk = [col["name"] for col in c["schema"]["columns"] if col.get("primary_key")]
    assert pk == ["golden_customer_id", "as_of_date"]
    for col in c["schema"]["columns"]:
        assert col.get("definition"), col["name"]
        assert col.get("sensitivity") in TAGS, col["name"]


def test_gold_contract_sources_are_real_release_columns():
    entries = column_entries()
    tables = {k.split(".")[0] for k in entries}
    derived = {"identity_crosswalk", "steward_decisions", "text_insights"}
    c = yaml.safe_load(CONTRACT.read_text())
    bad = []
    for col in c["schema"]["columns"]:
        for ref in col.get("sources") or []:
            t = ref.split(".")[0]
            if t in derived:
                continue
            if t not in tables or ref not in entries:
                bad.append(f"{col['name']}: {ref}")
    assert not bad, bad


@pytest.mark.skipif(not GOLD_C360.exists(), reason="gold c360_customer not built yet")
def test_built_gold_c360_has_no_blocked_columns():
    import duckdb

    cols = [r[0] for r in duckdb.sql("DESCRIBE SELECT * FROM read_parquet('" + str(GOLD_C360).replace("'", "''") + "')").fetchall()]
    violations = check_schema_columns("c360_customer", cols)
    assert not violations, "\n".join(map(str, violations))


# ----------------------------------------------------------------------------------- feature list


@pytest.mark.skipif(not FEATURE_LIST.exists(), reason="features/feature_list.yaml not written yet (Layer 3)")
def test_feature_list_has_no_protected_or_proxy_features():
    feats = load_feature_list(FEATURE_LIST)
    assert feats, "feature_list.yaml is empty"
    violations = check_feature_list(feats)
    assert not violations, "\n".join(map(str, violations))


# ----------------------------------------------------------------------------------- the checker itself


def test_checker_catches_bad_features():
    bad = [
        {"feature_name": "age_band", "source": "customers.age_band", "decision_allowed": "yes"},
        {"feature_name": "geo_income", "source": ["geo_reference.fsa_income_index"], "decision_allowed": True},
        {"feature_name": "vuln", "source": "customers.vulnerability_flag", "decision_allowed": "safeguard_only"},
        {"feature_name": "hardship_any", "source": "collections_cases.hardship_flag", "decision_allowed": "yes"},
        {"feature_name": "voice_pitch", "source": "voice_samples.customer_pitch_mean_hz", "decision_allowed": "yes"},
        {"feature_name": "postal", "source": "customers.postal_code", "decision_allowed": "yes"},
        {"feature_name": "kids", "source": "deposit_accounts.ccb_deposit_flag", "decision_allowed": "yes"},
        {"feature_name": "x", "source": "loan_accounts.dpd", "decision_allowed": "maybe"},
    ]
    rules = {(v.subject, v.rule) for v in check_feature_list(bad)}
    assert ("age_band", "F1") in rules and ("age_band", "F2") in rules
    assert ("geo_income", "F2") in rules
    assert ("vuln", "F2") in rules
    assert ("hardship_any", "F3") in rules
    assert ("voice_pitch", "F2") in rules
    assert ("postal", "F4") in rules
    assert ("kids", "F2") in rules
    assert ("x", "F5") in rules


def test_checker_accepts_good_features():
    good = [
        {"feature_name": "worst_dpd", "source": ["card_accounts.dpd", "loan_accounts.dpd"], "decision_allowed": "yes"},
        {"feature_name": "payroll_delay_days", "source": "deposit_accounts.payroll_delay_days", "decision_allowed": "yes"},
        {"feature_name": "bureau_score", "source": "external.risk_score", "decision_allowed": "yes"},
        {"feature_name": "hardship_text_flag", "family": "text", "source": "agent_notes.note_text",
         "decision_allowed": "safeguard_only"},
        {"feature_name": "hardship_coded", "source": "collections_cases.hardship_flag",
         "decision_allowed": "safeguard_only"},
        {"feature_name": "gender_for_fairness", "source": "customers.gender_code", "decision_allowed": "no"},
    ]
    assert check_feature_list(good) == []


def test_checker_catches_bad_contract():
    bad = {"dataset": {"name": "c360_customer"}, "schema": {"columns": [
        {"name": "golden_customer_id", "sensitivity": "none"},
        {"name": "vulnerability_flag", "sensitivity": "Restricted"},
        {"name": "geo_score", "sensitivity": "none", "sources": ["geo_reference.fsa_income_index"]},
    ]}}
    cols = {v.column for v in check_contract(bad)}
    assert {"vulnerability_flag", "geo_score"} <= cols


def test_lookup_resolves_silver_and_derived_names():
    assert lookup("silver_customers", "gender_code")["tag"] == "Protected attribute"
    assert lookup("some_gold_table", "age_band")["proxy"] is True
    assert is_blocked(lookup(None, "customer_is_newcomer"))
    assert lookup("case_360", "worst_dpd")["decision_allowed"] == "yes"
