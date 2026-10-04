"""Layer 3 feature registry: governance, feature_list.yaml in sync, and point-in-time correctness on synthetic data.

Runs without the dataset (CI): the point-in-time tests build tiny in-memory source tables.
"""

from __future__ import annotations

import re

import duckdb
import yaml

from features import config
from features import definitions as d
from governance.checks import check_feature_list, load_feature_list


def test_feature_names_unique_and_sql_returns_them():
    names = d.feature_names()
    assert len(names) == len(set(names)), "duplicate feature names"
    for v in d.REGISTRY:
        assert "{spine}" in v.sql, v.name
        for f in v.features:
            assert re.search(rf"\b{f.name}\b", v.sql) or f.name in {"product", "case_open_reason"}, (v.name, f.name)
            assert f.decision_allowed in ("yes", "safeguard_only", "no")
            assert f.source, f.name


def test_feature_list_yaml_in_sync_with_registry():
    doc = yaml.safe_load(config.FEATURE_LIST_YAML.read_text())
    assert [f["feature_name"] for f in doc["features"]] == d.feature_names(), \
        "features/feature_list.yaml is stale: run `uv run python -m features.build --steps list`"
    assert doc == d.feature_list_doc() | {"meta": doc["meta"]}


def test_feature_list_passes_governance():
    assert check_feature_list(load_feature_list(config.FEATURE_LIST_YAML)) == []


def test_hardship_features_are_safeguard_only():
    for v, f in d.all_features():
        if "hardship" in f.name or "distress" in f.name:
            assert f.decision_allowed == "safeguard_only", f.name
    assert not set(d.decision_features()) & {f.name for _, f in d.all_features()
                                             if f.decision_allowed != "yes"}


def test_no_protected_or_proxy_column_in_sql():
    banned = ["benefit_type", "language_used", "interpreter_used", "vulnerab", "age_band", "date_of_birth",
              "fsa_", "urban_rural", "gender", "marital", "citizenship", "newcomer", "accessib", "salutation",
              "hardship_reason", "employment_status", "income_source", "asr_confidence", "wer_estimate",
              "code_switch", "voice_", "postal"]
    for v in d.REGISTRY:
        sql = v.sql.lower()
        for b in banned:
            # hardship_reason inside text_insights is the extractor's own field, not the case column
            if b == "hardship_reason" and v.name == "text":
                continue
            assert not re.search(rf"\b{b}", sql), (v.name, b)


# ------------------------------------------------------------------------------- point-in-time on synthetic data
def _con_with_spine() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("""CREATE TABLE spine AS SELECT * FROM (VALUES
        ('C1', DATE '2026-06-01', 'G1', 'CRM1', 'A1', DATE '2026-06-01'),
        ('C2', DATE '2026-09-28', 'G1', 'CRM1', 'A1', DATE '2026-09-01'))
        t(case_id, as_of_date, golden_customer_id, crm_customer_id, primary_account_id, case_open_date)""")
    con.execute("CREATE TABLE src_case360 AS SELECT * FROM (VALUES ('C0', 'G1'), ('C1', 'G1'), ('C2', 'G1')) "
                "t(case_id, golden_customer_id)")
    return con


def test_promises_point_in_time():
    con = _con_with_spine()
    con.execute("""CREATE TABLE src_ptp AS SELECT * FROM (VALUES
        -- broken before C1's as_of -> counts for both
        ('C0', TIMESTAMP '2026-03-01 10:00', DATE '2026-03-10', 100.0, 'broken', TIMESTAMP '2026-03-15', 0.5),
        -- created before C1's as_of but resolved after it -> OPEN at C1, kept at C2
        ('C0', TIMESTAMP '2026-05-25 10:00', DATE '2026-06-05', 50.0, 'kept', TIMESTAMP '2026-06-05', 0.4),
        -- created on C1's as_of date -> invisible to C1 (strictly before), visible to C2
        ('C1', TIMESTAMP '2026-06-01 09:00', DATE '2026-06-20', 70.0, 'broken', TIMESTAMP '2026-06-25', 0.7))
        t(case_id, ptp_created_ts, ptp_due_date, ptp_amount, ptp_status, status_ts, ptp_to_overdue_ratio)""")
    d.compute_features(con, views=(d.PROMISES,))
    r = {row[0]: row for row in con.execute(
        "SELECT case_id, ptp_count_365d, ptp_kept_count, prior_broken_ptp_count, ptp_open_count, ptp_open_amount, "
        "ptp_kept_ratio FROM features").fetchall()}
    assert r["C1"][1:] == (2.0, 0.0, 1.0, 1.0, 50.0, 0.0)
    assert r["C2"][1:5] == (3.0, 1.0, 2.0, 0.0)
    assert abs(r["C2"][6] - 1 / 3) < 1e-9


def test_contactability_point_in_time_and_settling():
    con = _con_with_spine()
    con.execute("""CREATE TABLE src_ce AS SELECT * FROM (VALUES
        ('G1', TIMESTAMP '2026-05-30 10:00', 'call', 'outbound', true, 10, NULL::VARCHAR, false, false),
        ('G1', TIMESTAMP '2026-06-01 08:00', 'call', 'outbound', true, 10, NULL, false, false),   -- on as_of: excluded
        ('G1', TIMESTAMP '2026-05-31 10:00', 'sms', 'outbound', false, 18, 'PL1', true, true))    -- < 7 days: unsettled
        t(golden_customer_id, contact_ts_utc, channel, direction, rpc_flag, contact_hour_local_corrected, payment_link_id,
          link_clicked_flag, link_payment_flag)""")
    for col, typ in [("sms_delivered_flag", "BOOLEAN"), ("sms_reply_flag", "BOOLEAN"),
                     ("email_delivered_flag", "BOOLEAN"), ("email_clicked_flag", "BOOLEAN"),
                     ("payment_taken_flag", "BOOLEAN"), ("payment_amount", "DOUBLE"),
                     ("dispute_raised_flag", "BOOLEAN"), ("complaint_raised_flag", "BOOLEAN"),
                     ("cease_request_flag", "BOOLEAN"), ("hardship_mentioned_flag", "BOOLEAN"),
                     ("callback_requested_flag", "BOOLEAN"), ("outcome_code_corrected", "VARCHAR"),
                     ("outcome_inconsistency", "VARCHAR")]:
        con.execute(f"ALTER TABLE src_ce ADD COLUMN {col} {typ}")
    d.compute_features(con, views=(d.CONTACTABILITY,))
    r = dict(con.execute("SELECT case_id, struct_pack(o7 := contacts_out_7d, calls := call_attempts_90d, "
                         "links := payment_links_sent_365d, rpc := days_since_rpc, n_rpc := rpc_count_365d) "
                         "FROM features").fetchall())
    assert r["C1"] == {"o7": 2.0, "calls": 1.0, "links": 0.0, "rpc": 2.0, "n_rpc": 1.0}
    # at 2026-09-28: both calls are > 90 days old, all three are within 365 days and the link has settled
    assert r["C2"] == {"o7": 0.0, "calls": 0.0, "links": 1.0, "rpc": 119.0, "n_rpc": 2.0}


def test_contactability_uses_corrected_outcomes_and_skips_ambiguous_lm():
    con = _con_with_spine()
    con.execute("""CREATE TABLE src_ce AS SELECT * FROM (VALUES
        ('G1', TIMESTAMP '2026-05-20 10:00', 'call', 'outbound', true, 10, 'PTP', NULL::VARCHAR),
        ('G1', TIMESTAMP '2026-05-21 10:00', 'call', 'outbound', false, 10, 'LM', 'left_message_but_answered'),
        ('G1', TIMESTAMP '2026-05-22 10:00', 'call', 'outbound', false, 20, 'NA', NULL))
        t(golden_customer_id, contact_ts_utc, channel, direction, rpc_flag, contact_hour_local_corrected,
          outcome_code_corrected, outcome_inconsistency)""")
    for col, typ in [("payment_link_id", "VARCHAR"), ("link_clicked_flag", "BOOLEAN"), ("link_payment_flag", "BOOLEAN"),
                     ("sms_delivered_flag", "BOOLEAN"), ("sms_reply_flag", "BOOLEAN"),
                     ("email_delivered_flag", "BOOLEAN"), ("email_clicked_flag", "BOOLEAN"),
                     ("payment_taken_flag", "BOOLEAN"), ("payment_amount", "DOUBLE"),
                     ("dispute_raised_flag", "BOOLEAN"), ("complaint_raised_flag", "BOOLEAN"),
                     ("cease_request_flag", "BOOLEAN"), ("hardship_mentioned_flag", "BOOLEAN"),
                     ("callback_requested_flag", "BOOLEAN")]:
        con.execute(f"ALTER TABLE src_ce ADD COLUMN {col} {typ}")
    d.compute_features(con, views=(d.CONTACTABILITY,))
    r = con.execute("SELECT call_rpc_rate_90d, call_rpc_rate_daytime_365d, call_rpc_rate_evening_365d, ptp_on_contact_90d "
                    "FROM features WHERE case_id = 'C1'").fetchone()
    assert r == (0.5, 1.0, 0.0, 1.0)  # the ambiguous LM call is in neither numerator nor denominator
