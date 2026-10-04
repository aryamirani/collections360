"""DQ register entries for cross-field, cross-source and text checks, and the gold repairs they drive.

Every number comes from a query over silver (`data/silver`), gold (`data/gold`), identity or Layer 3 output; nothing is
typed in. Entries are appended after the identity-standardisation rows, so the ids of the existing entries do not move.
`dq.register.main` evaluates them; `python -m dq.report --extended-only` refreshes just these rows in the register.
Each entry's source_hint starts with SOURCE_PREFIX, which is how a refresh finds them.

Checks (issue -> handling):
- contact_history.contact_ts_local computed in the head-office zone -> gold contact_events.contact_ts_local_corrected
- contact_history.outcome_code inconsistent with rpc / promise / dial result / linked text -> outcome_code_corrected + flag
- agent_notes.note_text accents lost to U+FFFD -> repaired before text extraction (features/text_repair.py)
- customers.province_code legacy codes -> ISO in gold; postal_code_raw O/0 swaps; email case + validity; city spelling
- charge-offs without a date (cards, loans, cases) -> gold case_360 flag + imputation from monthly snapshots
- card statement history missing in the earliest files; salutation casing; rounded declared income
- payroll descriptor vs CRM employer, payroll frequency vs CRM pay frequency
- record_source = migration_2019 format-issue rate vs the other sources
"""

from __future__ import annotations

import pandas as pd

from ingest.common import GOLD, REPO, SILVER, sql_str

SOURCE_PREFIX = "dq/extended_checks.py"
ISO = "('AB','BC','MB','NB','NL','NS','NT','NU','ON','PE','QC','SK','YT')"
SALUTATIONS = "('Mr.','Ms.','Mrs.','Dr.','Mx.','M.','Mme')"
EMAIL_OK = "regexp_full_match(lower(trim({c})), '[^@\\s]+@[^@\\s]+\\.[^@\\s]+')"
POSTAL_RX = "'[A-Z][0-9][A-Z][0-9][A-Z][0-9]'"


def s(t: str) -> str:
    return f"read_parquet({sql_str((SILVER / f'{t}.parquet').as_posix())})"


def g(t: str) -> str:
    return f"read_parquet({sql_str((GOLD / f'{t}.parquet').as_posix())})"


def ident(t: str) -> str:
    return f"read_parquet({sql_str((REPO / 'data' / 'identity' / f'{t}.parquet').as_posix())})"


TEXT_INSIGHTS = f"read_parquet({sql_str((REPO / 'data' / 'features' / 'text_insights.parquet').as_posix())})"
LOCAL_FIX = "(contact_ts_utc AT TIME ZONE 'UTC' AT TIME ZONE customer_time_zone)::TIMESTAMP"
LOCAL_HQ = "(contact_ts_utc AT TIME ZONE 'UTC' AT TIME ZONE 'America/Toronto')::TIMESTAMP"


def _swap(c: str) -> str:
    p = f"regexp_replace(upper({c}), '[^A-Z0-9]', '', 'g')"
    return " || ".join(f"replace(substr({p}, {i}, 1), '{'0' if i % 2 else 'O'}', '{'O' if i % 2 else '0'}')" for i in range(1, 7))


def prepare(con) -> None:
    """Identity macros, the accent-repair statistics of every damaged note, and the payroll employer match."""
    from identity.standardise import EMPLOYER_SUFFIXES, MACROS, STREET_STOPWORDS, _sql_list

    con.execute(MACROS.replace("__STREET_STOP__", _sql_list(STREET_STOPWORDS)).replace("__EMP_SUFFIX__", _sql_list(EMPLOYER_SUFFIXES)))

    # accent repair (same function Layer 3 runs before extraction)
    from features.text_repair import TextRepairer

    rep = TextRepairer.from_notes(con, sql_str((SILVER / "agent_notes.parquet").as_posix()))
    rows = con.execute(f"SELECT note_id, note_language, note_text FROM {s('agent_notes')} WHERE contains(note_text, chr(65533))").fetchall()
    st = []
    for nid, lang, txt in rows:
        r = rep.repair(txt)
        st.append({"note_id": nid, "lang": lang, "tokens": r.tokens, "from_vocabulary": r.from_vocabulary,
                   "standalone": r.standalone, "unresolved": r.unresolved, "left_damaged": "�" in r.text})
    con.register("dq_repair_df", pd.DataFrame(st, columns=["note_id", "lang", "tokens", "from_vocabulary", "standalone",
                                                           "unresolved", "left_damaged"]))
    con.execute("CREATE OR REPLACE TEMP TABLE dq_note_repair AS SELECT * FROM dq_repair_df")

    # payroll descriptor vs the linked customer's employer (same normaliser and matcher as the Layer 3 feature)
    from rapidfuzz import fuzz

    from features.payroll import DESCRIPTOR_NORM, scores

    pairs = con.execute(f"""
        SELECT d.deposit_account_id, d.payroll_descriptor_raw, d.payroll_frequency_detected, c.employer_name, c.pay_frequency,
               {DESCRIPTOR_NORM.format(c='d.payroll_descriptor_raw')} AS dn,
               employer_norm(c.employer_name) AS en
        FROM {s('deposit_accounts')} d
        LEFT JOIN {ident('account_crosswalk')} a ON a.account_id = d.deposit_account_id
        LEFT JOIN {ident('golden_summary')} gs ON gs.golden_customer_id = a.golden_customer_id
        LEFT JOIN (SELECT * FROM {s('customers')} QUALIFY row_number() OVER (PARTITION BY crm_customer_id ORDER BY extract_ts DESC) = 1) c
               ON c.crm_customer_id = gs.primary_crm_customer_id
        WHERE d.payroll_descriptor_raw IS NOT NULL""").df()
    pairs["score"] = scores(pairs.dn.tolist(), pairs.en.tolist())
    pairs["naive_score"] = [None if not isinstance(a, str) or not isinstance(b, str) else fuzz.token_set_ratio(a, b)
                            for a, b in zip(pairs.dn, pairs.en)]
    con.register("dq_payroll_df", pairs)
    con.execute("CREATE OR REPLACE TEMP TABLE dq_payroll AS SELECT * FROM dq_payroll_df")


def _rate(con, sql: str) -> float:
    return float(con.execute(sql).fetchone()[0] or 0)


def checks(con) -> list[dict]:
    out: list[dict] = []

    def add(table, column, issue_type, description, rows_sql, extra, handling, detected_by, hint, total_sql=None):
        out.append({"table": table, "column": column, "issue_type": issue_type, "description": description,
                    "rows_sql": rows_sql, "extra_sql": extra, "handling": handling, "detected_by": detected_by,
                    "total_sql": total_sql or f"SELECT count(*) FROM {s(table.split(' ')[0])}",
                    "source_hint": f"{SOURCE_PREFIX}; {hint}"})

    ch = s("contact_history")
    ce = g("contact_events")
    # 1 time zone
    add("contact_history", "contact_ts_local", "wrong_time_zone",
        "contact_ts_local does not equal contact_ts_utc converted to the customer's own zone (customer_time_zone). "
        "Almost all of these rows equal the time in America/Toronto (the bank's head-office zone) instead; the rest "
        "are on daylight-saving changeover weekends. contact_hour_local already holds the correct local hour.",
        f"SELECT count(*) FROM {ch} WHERE customer_time_zone IS NOT NULL AND contact_ts_local <> {LOCAL_FIX}",
        {"local_time_equals_america_toronto": f"SELECT count(*) FROM {ch} WHERE contact_ts_local <> {LOCAL_FIX} AND contact_ts_local = {LOCAL_HQ}",
         "other_offset_dst_changeover": f"SELECT count(*) FROM {ch} WHERE contact_ts_local <> {LOCAL_FIX} AND contact_ts_local <> {LOCAL_HQ}",
         "contact_hour_local_wrong": f"SELECT count(*) FROM {ch} WHERE customer_time_zone IS NOT NULL AND contact_hour_local <> hour({LOCAL_FIX})",
         "gold_rows_tz_bug_flag": f"SELECT count(*) FROM {ce} WHERE tz_bug_flag"},
        "Gold contact_events adds contact_ts_local_corrected and contact_hour_local_corrected (recomputed from UTC in "
        "customer_time_zone) and tz_bug_flag; the source column is kept. Silver and the benchmark path are unchanged.",
        "time-zone recomputation", "contact_ts_utc vs customer_time_zone")
    # 2 outcome codes
    rpcnp = "outcome_code = 'RPC-NP' AND ptp_made_flag"
    ptpno = "outcome_code = 'PTP' AND NOT coalesce(ptp_made_flag, false) AND dial_result = 'answered'"
    add("contact_history", "outcome_code", "inconsistent_value",
        "Outcome code contradicts the contact's own fields: RPC-NP (right party, no promise) with a promise made "
        "(ptp_made_flag, and a ptp_id on every such row), and PTP with no promise made on an answered call (no "
        "ptp_id). PTP with no RPC, a promise and no dial result is digital self-serve and is not counted.",
        f"SELECT count(*) FROM {ch} WHERE ({rpcnp}) OR ({ptpno})",
        {"rpc_np_with_promise": f"SELECT count(*) FROM {ch} WHERE {rpcnp}",
         "rpc_np_with_promise_and_ptp_id": f"SELECT count(*) FROM {ch} WHERE {rpcnp} AND ptp_id IS NOT NULL",
         "ptp_without_promise_answered": f"SELECT count(*) FROM {ch} WHERE {ptpno}",
         "ptp_without_promise_with_ptp_id": f"SELECT count(*) FROM {ch} WHERE {ptpno} AND ptp_id IS NOT NULL",
         "ptp_digital_self_serve_not_flagged": f"SELECT count(*) FROM {ch} WHERE outcome_code = 'PTP' AND NOT rpc_flag AND ptp_made_flag AND dial_result IS NULL",
         "gold_rows_corrected": f"SELECT count(*) FROM {ce} WHERE outcome_code_corrected IS DISTINCT FROM outcome_code"},
        "Gold contact_events.outcome_code_corrected: RPC-NP with a promise -> PTP, PTP without a promise -> RPC-NP "
        "(outcome_inconsistent_flag, outcome_inconsistency); outcome_code is kept as delivered.",
        "cross-field rule", "outcome_code vs rpc_flag / ptp_made_flag / ptp_id / dial_result")
    add("contact_history", "outcome_code", "ambiguous_value",
        "LM (left message) on a call whose dial_result is 'answered': either a message was left with someone who "
        "answered, or the call was miscoded. The fields cannot tell which.",
        f"SELECT count(*) FROM {ch} WHERE outcome_code = 'LM' AND dial_result = 'answered'",
        {"lm_total": f"SELECT count(*) FROM {ch} WHERE outcome_code = 'LM'",
         "gold_rows_flagged": f"SELECT count(*) FROM {ce} WHERE outcome_inconsistency = 'left_message_but_answered'"},
        "Flag only (gold outcome_inconsistency = left_message_but_answered); the code is not changed.",
        "cross-field rule", "outcome_code vs dial_result")
    add("contact_history", "outcome_code", "inconsistent_value",
        "RTP (refused to pay) contacts whose own agent note or call transcript (contact_history.note_id / "
        "transcript_id -> Layer 3 text_insights) states a concrete hardship cause: likely HARD (hardship disclosed).",
        f"SELECT count(*) FROM {ce} WHERE outcome_inconsistency = 'refused_but_text_states_hardship'",
        {"rtp_total": f"SELECT count(*) FROM {ch} WHERE outcome_code = 'RTP'",
         "rtp_with_linked_note_or_transcript": f"SELECT count(*) FROM {ch} WHERE outcome_code = 'RTP' AND (note_id IS NOT NULL OR transcript_id IS NOT NULL)"},
        "Flag only (gold outcome_inconsistency = refused_but_text_states_hardship) for review; the hardship "
        "safeguard already reads the text flag. The code is not changed.",
        "cross-source check", "contact_history.outcome_code vs text_insights.hardship_flag")
    # 3 accents
    an = s("agent_notes")
    add("agent_notes", "note_text", "encoding_loss",
        "Accented letters lost in an encoding round-trip and replaced by U+FFFD (e.g. 'parl� au client', "
        "'n'a pas �t� appliqu�', 'apr�s'), almost all in French notes.",
        f"SELECT count(*) FROM {an} WHERE contains(note_text, chr(65533))",
        {"french_notes": "SELECT count(*) FROM dq_note_repair WHERE lang = 'FR'",
         "damaged_words": "SELECT sum(tokens) FROM dq_note_repair",
         "repaired_from_vocabulary": "SELECT sum(from_vocabulary) FROM dq_note_repair",
         "standalone_a": "SELECT sum(standalone) FROM dq_note_repair",
         "unresolved_fallback_e": "SELECT sum(unresolved) FROM dq_note_repair",
         "notes_still_damaged": "SELECT count(*) FROM dq_note_repair WHERE left_damaged",
         "text_insights_rows_repaired": f"SELECT count(*) FROM {TEXT_INSIGHTS} WHERE text_repaired"},
        "Repaired before Layer 3 text extraction (features/text_repair.py): each U+FFFD takes the accented letter that "
        "makes the most frequent word in the clean notes; a lone U+FFFD is 'à'; no match falls back to 'é' "
        "(unresolved). text_insights.text_repaired marks the notes; silver keeps the delivered text.",
        "vocabulary repair", "note_text contains U+FFFD")
    # 4 province
    cu = s("customers")
    legacy = [r[0] for r in con.execute(f"SELECT province_code FROM {cu} WHERE province_code IS NOT NULL AND province_code NOT IN {ISO} GROUP BY 1 ORDER BY count(*) DESC").fetchall()]
    add("customers", "province_code", "non_standard_code",
        "Province codes outside the ISO 3166-2:CA list: legacy abbreviations and spelled-out names (" +
        ", ".join(f"'{v}'" for v in legacy) + ").",
        f"SELECT count(*) FROM {cu} WHERE province_code IS NOT NULL AND province_code NOT IN {ISO}",
        {**{f"value_{v}": f"SELECT count(*) FROM {cu} WHERE province_code = {sql_str(v)}" for v in legacy},
         "gold_rows_mapped": f"SELECT count(*) FROM {g('c360_customer')} WHERE list_contains(dq_issues, 'province_legacy_code_mapped')",
         "gold_rows_outside_iso": f"SELECT count(*) FROM {g('c360_customer')} WHERE province_code IS NOT NULL AND province_code NOT IN {ISO}"},
        "Mapped to ISO in gold c360_customer.province_code (dbt macro province_iso; dq_issues "
        "province_legacy_code_mapped); contract rule Q11 checks the list. Layer 4 also normalises internally.",
        "code-list check", "province_code vs ISO 3166-2:CA")
    # 5 postal O/0
    bad = f"postal_code_raw IS NOT NULL AND NOT regexp_full_match(regexp_replace(upper(postal_code_raw), '[^A-Z0-9]', '', 'g'), {POSTAL_RX})"
    fix = f"regexp_full_match({_swap('postal_code_raw')}, {POSTAL_RX})"
    add("customers", "postal_code_raw", "character_swap",
        "Postal codes that break the A1A 1A1 pattern only because letter O and digit 0 are swapped (e.g. 'GOP 5B6' "
        "for G0P 5B6, 'N2R2RO' for N2R 2R0).",
        f"SELECT count(*) FROM {cu} WHERE {bad} AND {fix}",
        {"invalid_raw_postal_codes": f"SELECT count(*) FROM {cu} WHERE {bad}",
         "clean_postal_code_column_agrees": f"SELECT count(*) FROM {cu} WHERE {bad} AND {fix} AND replace(postal_code, ' ', '') = {_swap('postal_code_raw')}",
         "gold_rows_gaining_valid_postal": f"SELECT count(*) FROM {g('c360_customer')} WHERE list_contains(dq_issues, 'postal_O0_repaired')"},
        "Letters at positions 1/3/5 and digits at 2/4/6 are swapped back (dbt macro postal_repair). Gold takes the "
        "CRM clean postal_code column first, which already holds the repaired value, so the repair is the fallback "
        "when that column is empty.",
        "pattern repair", "postal_code_raw vs A1A 1A1")
    # 6 email
    ok = EMAIL_OK.format(c="email")
    add("customers", "email", "mixed_case",
        "Email addresses keyed in capitals (e.g. 'ESEXTON@EXAMPLE.NET').",
        f"SELECT count(*) FROM {cu} WHERE email IS NOT NULL AND email <> lower(email)",
        {"gold_rows_upper_case": f"SELECT count(*) FROM {g('c360_customer')} WHERE email <> lower(email)"},
        "Lower-cased in gold c360_customer.email (contract rule Q12).", "format rule", "email case")
    add("customers", "email", "invalid_value",
        "Email addresses that are not local@domain.tld, almost all with the '@' missing (e.g. 'gjacquesexample.ca').",
        f"SELECT count(*) FROM {cu} WHERE email IS NOT NULL AND NOT {ok}",
        {"missing_at_sign": f"SELECT count(*) FROM {cu} WHERE email IS NOT NULL AND email NOT LIKE '%@%'",
         "gold_rows_email_invalid_flag": f"SELECT count(*) FROM {g('c360_customer')} WHERE email_invalid_flag",
         "gold_invalid_with_email_consent": f"SELECT count(*) FROM {g('c360_customer')} WHERE email_invalid_flag AND consent_email"},
        "Gold survivorship prefers a valid address from another linked CRM record; otherwise gold email is null with "
        "email_invalid_flag (dq_issues email_invalid). The guardrail's has_email is then false, so the email channel "
        "is blocked even where consent_email is true.",
        "format rule", "email pattern")
    # 7 city
    key = "lower(regexp_replace(strip_accents(city), '[^A-Za-z]', '', 'g'))"
    canon = (f"(SELECT city, k, n, arg_max(city, n) OVER (PARTITION BY k) AS canon, count(*) OVER (PARTITION BY k) AS nv "
             f"FROM (SELECT city, {key} AS k, count(*) AS n FROM {cu} WHERE city IS NOT NULL GROUP BY 1, 2))")
    add("customers", "city", "spelling_variant",
        "The same city spelled several ways (Montreal / Montréal, Quebec / Québec, St Johns / St. John's, "
        "Trois-Rivieres / Trois-Rivières); key = letters only, accents removed, lower case.",
        f"SELECT coalesce(sum(n), 0) FROM {canon} WHERE city <> canon",
        {"keys_with_variants": f"SELECT count(DISTINCT k) FROM {canon} WHERE nv > 1",
         **{f"{k}_minority_spelling": f"SELECT coalesce(sum(n), 0) FROM {canon} WHERE k = '{k}' AND city <> canon"
            for k in ("montreal", "quebec", "stjohns", "troisrivieres")},
         "gold_rows_canonicalised": f"SELECT count(*) FROM {g('c360_customer')} WHERE list_contains(dq_issues, 'city_spelling_canonicalised')"},
        "Gold c360_customer.city (new; Quasi-identifier, decision_allowed no) takes the most frequent spelling per key.",
        "spelling normalisation", "city key = strip_accents + letters only")
    # 8 charge-off dates
    ams = s("account_monthly_snapshot")
    for t, idc in (("card_accounts", "card_account_id"), ("loan_accounts", "loan_id"), ("collections_cases", "primary_account_id")):
        wo = (f"(SELECT a.account_id, min(a.month_end_date) FILTER (WHERE a.write_off_flag) AS first_wo, min(a.month_end_date) AS first_snap "
              f"FROM {ams} a GROUP BY 1)")
        extra = {"charged_off_rows": f"SELECT count(*) FROM {s(t)} WHERE chargeoff_flag",
                 "imputable_from_snapshots": f"SELECT count(*) FROM {s(t)} x JOIN {wo} w ON w.account_id = x.{idc} "
                                             "WHERE x.chargeoff_flag AND x.chargeoff_date IS NULL AND w.first_wo > w.first_snap",
                 "written_off_before_snapshot_history": f"SELECT count(*) FROM {s(t)} x JOIN {wo} w ON w.account_id = x.{idc} "
                                                        "WHERE x.chargeoff_flag AND x.chargeoff_date IS NULL AND w.first_wo = w.first_snap"}
        if t == "collections_cases":
            extra["gold_case_360_imputed"] = f"SELECT count(chargeoff_date_imputed) FROM {g('case_360')}"
        add(t, "chargeoff_date", "missing_value",
            f"chargeoff_flag is true but chargeoff_date is empty ({t}).",
            f"SELECT count(*) FROM {s(t)} WHERE chargeoff_flag AND chargeoff_date IS NULL", extra,
            "Gold case_360 adds chargeoff_date, chargeoff_date_missing_flag and chargeoff_date_imputed (first month-end "
            "with write_off_flag in account_monthly_snapshot, only when an earlier non-written-off month-end exists; every "
            "known date falls in that window) with chargeoff_date_imputed_lineage. Charge-offs older than the snapshot "
            "history stay null." if t == "collections_cases" else
            "Flagged here; gold exposes charge-off dates on case_360 only (flag + imputation from account_monthly_snapshot).",
            "cross-field rule", "chargeoff_flag vs chargeoff_date; account_monthly_snapshot.write_off_flag")
    # 9 card statement history
    ca = s("card_accounts")
    alln = " AND ".join(f"stmt_balance_m{i:02d} IS NULL" for i in range(1, 13))
    months = [r[0] for r in con.execute(f"SELECT strftime(snapshot_date, '%Y-%m') m FROM {ca} WHERE {alln} GROUP BY 1 ORDER BY 1").fetchall()]
    add("card_accounts", "stmt_balance_m01..m12", "schema_drift",
        "The 12-month statement balance history is empty in the earliest card files (snapshot months " +
        ", ".join(months) + "): the columns were added to the extract later.",
        f"SELECT count(*) FROM {ca} WHERE {alln}",
        {f"snapshot_{m}": f"SELECT count(*) FROM {ca} WHERE {alln} AND strftime(snapshot_date, '%Y-%m') = '{m}'" for m in months},
        "Left missing (no imputation); the LightGBM features treat them as missing values.",
        "schema drift check", "stmt_balance_m01..m12 all null by snapshot month")
    # 10 salutation
    add("customers", "salutation", "mixed_case",
        "Salutations in non-canonical case or punctuation ('mr', 'MR.', 'ms', 'MRS.', 'mme', 'dr', ...); the canonical "
        "set is Mr., Ms., Mrs., Dr., Mx., M., Mme.",
        f"SELECT count(*) FROM {cu} WHERE salutation IS NOT NULL AND salutation NOT IN {SALUTATIONS}",
        {f"value_{v}": f"SELECT count(*) FROM {cu} WHERE salutation = {sql_str(v)}" for v in
         [r[0] for r in con.execute(f"SELECT salutation FROM {cu} WHERE salutation IS NOT NULL AND salutation NOT IN {SALUTATIONS} GROUP BY 1 ORDER BY count(*) DESC").fetchall()]},
        "Counted only. Salutation is a proxy column (it encodes gender and marital status), blocked from decisions "
        "and not carried in gold.",
        "format rule", "salutation vs canonical list; governance/column_tags.yaml proxy")
    # 11 income rounding
    import yaml

    fl = yaml.safe_load((REPO / "features" / "feature_list.yaml").read_text()) if (REPO / "features" / "feature_list.yaml").exists() else {}
    used = any("declared_annual_income" in str(f.get("source", "")) or f.get("feature_name") == "declared_annual_income"
               for f in (fl or {}).get("features", []))
    add("customers", "declared_annual_income", "low_precision",
        "Declared income is a whole multiple of 1,000 (rounded by the customer or at keying), so it carries little "
        "precision.",
        f"SELECT count(*) FROM {cu} WHERE declared_annual_income IS NOT NULL AND declared_annual_income % 1000 = 0",
        {"non_null_incomes": f"SELECT count(declared_annual_income) FROM {cu}"},
        "Flagged as low precision. " + ("It is a Layer 3 feature source: see the caveat in docs/handoff/layer3_features.md."
                                        if used else "It is not a decision feature (not in features/feature_list.yaml)."),
        "precision check", "declared_annual_income % 1000")
    # 12 payroll
    from features.payroll import THRESHOLD

    n_link = _rate(con, "SELECT count(*) FROM dq_payroll WHERE score IS NOT NULL")
    n_naive = _rate(con, f"SELECT count(*) FROM dq_payroll WHERE naive_score >= {THRESHOLD}")
    n_match = _rate(con, f"SELECT count(*) FROM dq_payroll WHERE score >= {THRESHOLD}")
    pct = lambda n: 100.0 * n / n_link if n_link else 0.0
    add("deposit_accounts", "payroll_descriptor_raw", "cross_source_mismatch",
        "Payroll deposit descriptors are truncated to 18 characters and abbreviated by the payer ('RIVERSIDE PROP MGM "
        "PAY' for Riverside Property Management (Kelowna)), so a plain fuzzy comparison with the linked customer's CRM "
        f"employer_name (account -> golden id -> primary CRM record) matches only {pct(n_naive):.1f}% of comparable "
        f"accounts (rapidfuzz token_set_ratio >= {THRESHOLD} after normalising case, accents, PAY/PAIE and legal "
        "suffixes Inc./Ltd./Ltée/Corp). Matching each descriptor word as an in-order abbreviation of an employer word "
        f"raises this to {pct(n_match):.3f}%; the rows counted here are the true mismatches left after that.",
        f"SELECT count(*) FROM dq_payroll WHERE score < {THRESHOLD}",
        {"accounts_with_payroll_descriptor": "SELECT count(*) FROM dq_payroll",
         "comparable_with_crm_employer": "SELECT count(*) FROM dq_payroll WHERE score IS NOT NULL",
         "matched_plain_fuzzy": f"SELECT count(*) FROM dq_payroll WHERE naive_score >= {THRESHOLD}",
         "matched_with_abbreviation_rule": f"SELECT count(*) FROM dq_payroll WHERE score >= {THRESHOLD}",
         "no_crm_employer_on_file": "SELECT count(*) FROM dq_payroll WHERE score IS NULL"},
        "Reported for review (an employer change or a stale CRM employer). Layer 3 exposes only the match flag "
        "(payroll_employer_match, from the payroll transactions before as_of, same matcher: features/payroll.py); "
        "employer_name itself never enters a decision.",
        "cross-source check", "deposit_accounts.payroll_descriptor_raw vs customers.employer_name (abbreviation rule + rapidfuzz)",
        total_sql=f"SELECT count(*) FROM {s('deposit_accounts')}")
    add("deposit_accounts", "payroll_frequency_detected", "cross_source_mismatch",
        "Pay frequency detected from deposits differs from the customer's CRM pay_frequency.",
        "SELECT count(*) FROM dq_payroll WHERE payroll_frequency_detected IS NOT NULL AND pay_frequency IS NOT NULL "
        "AND payroll_frequency_detected <> pay_frequency",
        {"comparable": "SELECT count(*) FROM dq_payroll WHERE payroll_frequency_detected IS NOT NULL AND pay_frequency IS NOT NULL",
         "crm_irregular": "SELECT count(*) FROM dq_payroll WHERE payroll_frequency_detected IS NOT NULL AND pay_frequency = 'irregular'"},
        "Reported; the deposit-detected frequency is the observed one and is what the cash-flow features use.",
        "cross-source check", "payroll_frequency_detected vs customers.pay_frequency",
        total_sql=f"SELECT count(*) FROM {s('deposit_accounts')}")
    # 13 migration_2019
    comps = {
        "postal_malformed": f"(postal_code_raw IS NOT NULL AND NOT regexp_full_match(regexp_replace(upper(postal_code_raw), '[^A-Z0-9]', '', 'g'), {POSTAL_RX}))",
        "phone_unparseable": "(primary_phone_raw IS NOT NULL AND NOT ph_masked(primary_phone_raw) AND ph10(primary_phone_raw) IS NULL)",
        "dob_ambiguous_dd_mm": "dob_amb(dob_raw)",
        "first_name_all_caps": "coalesce(first_name = upper(first_name) AND regexp_matches(first_name, '[A-Z]{2}'), false)",
        "full_name_last_comma_first": "coalesce(full_name_raw LIKE '%,%', false)",
        "province_legacy_code": f"coalesce(province_code NOT IN {ISO}, false)",
        "email_invalid": f"coalesce(NOT {ok}, false)",
    }
    issue = "(" + " OR ".join(comps.values()) + ")"
    mig = "record_source = 'migration_2019'"
    r = con.execute(f"SELECT {', '.join(f'avg(({c})::INT) FILTER (WHERE {mig}), avg(({c})::INT) FILTER (WHERE NOT ({mig}) OR record_source IS NULL)' for c in [issue, *comps.values()])} FROM {cu}").fetchone()
    pairs = [(r[2 * i] or 0.0, r[2 * i + 1] or 0.0) for i in range(len(comps) + 1)]
    fmt = lambda m, o: f"{100 * m:.1f}% vs {100 * o:.1f}% ({m / o:.1f}x)" if o else f"{100 * m:.1f}% vs 0%"
    add("customers", "record_source", "source_quality",
        "Records from the 2019 migration (record_source = migration_2019) compared with the other sources (branch, "
        "online, call centre), share of rows with each format issue, migration vs others: " +
        "; ".join(f"{k.replace('_', ' ')} {fmt(*pr)}" for k, pr in zip(comps, pairs[1:])) +
        f". Any of these: {fmt(*pairs[0])}. Name casing, 'Last, First' full names and legacy province codes are "
        "about twice as common in migrated records; postal, phone and DOB layouts are not.",
        f"SELECT count(*) FROM {cu} WHERE {mig} AND {issue}",
        {"migration_2019_rows": f"SELECT count(*) FROM {cu} WHERE {mig}",
         **{f"migration_{k}": f"SELECT count(*) FROM {cu} WHERE {mig} AND {c}" for k, c in comps.items()},
         "other_sources_rows": f"SELECT count(*) FROM {cu} WHERE NOT ({mig}) OR record_source IS NULL",
         "other_sources_with_issue": f"SELECT count(*) FROM {cu} WHERE (NOT ({mig}) OR record_source IS NULL) AND {issue}"},
        "Same standardisation as every source (identity: names, postal, phone, DOB; gold: province, email); the "
        "ratio is reported so data stewards can prioritise the migrated records.",
        "profiling by source", "customers.record_source")
    return out
