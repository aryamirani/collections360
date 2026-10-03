"""Step 1: one standardised party record per source customer key, across the five systems.

Output: data/identity/party_records.parquet (+ account_index.parquet used by exact links).

Systems and keys (README "Customer keys"):
  crm          customers.crm_customer_id                      (1 row per CRM record)
  cards        card_accounts.src_customer_ref                 (best/latest values over the ref's accounts)
  lending      loan_accounts.src_customer_ref                 (best/latest values over the ref's loans)
  core         10-digit CIF: deposit_accounts.src_customer_ref (zero-padded), external.bank_subject_ref,
               bureau_history.bank_subject_ref                 (merged per CIF)
  collections  collections_cases.coll_customer_ref             (no PII: linked by exact rules only)

Every system keeps names / DOB / phone / postal in its own format; this module maps them onto one
schema: given/family name keys (accents, case, punctuation removed, nickname variants), DOB parsed
from every format with a day/month ambiguity flag, phone E.164 (phonenumbers, region CA) plus a
mask-tolerant phone key, postal `A1A 1A1` + FSA, street number/name, normalised employer, email.
"""

from __future__ import annotations

import time

import jellyfish
import pandas as pd
import phonenumbers

from identity.config import connect, out_dir, q, raw
from identity.nicknames import nickname_pairs

STREET_STOPWORDS = [
    "RUE", "BOUL", "BOULEVARD", "BLVD", "CH", "CHEMIN", "AV", "AVE", "AVENUE", "ST", "STREET", "RD",
    "ROAD", "DR", "DRIVE", "CRES", "CRESCENT", "CRT", "CT", "COURT", "PL", "PLACE", "WAY", "LANE", "LN",
    "TERR", "TRAIL", "PKWY", "HWY", "RANG", "MONTEE", "CIR", "SQ", "DE", "DU", "DES", "LA", "LE", "E",
    "W", "N", "S", "EAST", "WEST", "NORTH", "SOUTH", "UNIT", "APT", "SUITE",
]
EMPLOYER_SUFFIXES = [
    "INC", "LTD", "CO", "CORP", "CORPORATION", "LIMITED", "LLC", "LLP", "INCORPORATED", "LTEE", "ENR",
    "COMPANY", "THE",
]

MACROS = r"""
CREATE OR REPLACE MACRO nclean(s) AS nullif(trim(regexp_replace(
    regexp_replace(upper(strip_accents(s)), '[^A-Z\- ,/]', '', 'g'), '\s+', ' ', 'g')), '');
CREATE OR REPLACE MACRO lkey(s) AS nullif(regexp_replace(s, '[^A-Z]', '', 'g'), '');
CREATE OR REPLACE MACRO first_tok(s) AS nullif(split_part(trim(s), ' ', 1), '');
CREATE OR REPLACE MACRO last_tok(s) AS nullif(regexp_extract(trim(s), '(\S+)$', 1), '');
CREATE OR REPLACE MACRO but_last(s) AS nullif(trim(regexp_replace(trim(s), '\s*\S+$', '')), '');
CREATE OR REPLACE MACRO but_first(s) AS nullif(trim(substr(trim(s), length(split_part(trim(s), ' ', 1)) + 2)), '');
CREATE OR REPLACE MACRO dob_parse(s) AS CAST(coalesce(
    try_strptime(trim(s), '%Y-%m-%d'), try_strptime(trim(s), '%Y/%m/%d'), try_strptime(trim(s), '%Y%m%d'),
    try_strptime(trim(s), '%d-%m-%Y'), try_strptime(trim(s), '%d/%m/%Y'), try_strptime(trim(s), '%m/%d/%Y'),
    try_strptime(trim(s), '%b %d %Y')) AS DATE);
-- True when the raw string is NN?NN?YYYY with both leading parts <= 12 and different
CREATE OR REPLACE MACRO dob_amb(s) AS coalesce(
    regexp_matches(trim(s), '^\d{2}[/\-]\d{2}[/\-]\d{4}$')
    AND TRY_CAST(substr(trim(s), 1, 2) AS INT) <= 12 AND TRY_CAST(substr(trim(s), 4, 2) AS INT) <= 12
    AND substr(trim(s), 1, 2) <> substr(trim(s), 4, 2), false);
CREATE OR REPLACE MACRO dob_key(d) AS CASE WHEN d IS NULL THEN NULL ELSE
    strftime(d, '%Y') || '-' || lpad(CAST(least(month(d), day(d)) AS VARCHAR), 2, '0') || '-'
    || lpad(CAST(greatest(month(d), day(d)) AS VARCHAR), 2, '0') END;
CREATE OR REPLACE MACRO ph_digits(s) AS regexp_replace(lower(s), '[^0-9x]', '', 'g');
CREATE OR REPLACE MACRO ph10(s) AS CASE
    WHEN ph_digits(s) LIKE '%x%' THEN NULL
    WHEN length(ph_digits(s)) = 11 AND left(ph_digits(s), 1) = '1' THEN substr(ph_digits(s), 2)
    WHEN length(ph_digits(s)) = 10 THEN ph_digits(s) END;
CREATE OR REPLACE MACRO ph_masked(s) AS coalesce(ph_digits(s) LIKE '%x%', false);
-- area code + exchange + last two digits: comparable between full and masked (519555xxx42) phones
CREATE OR REPLACE MACRO ph_key(s) AS CASE
    WHEN ph_masked(s) AND length(ph_digits(s)) = 11 THEN left(ph_digits(s), 6) || right(ph_digits(s), 2)
    WHEN ph10(s) IS NOT NULL THEN left(ph10(s), 6) || right(ph10(s), 2) END;
CREATE OR REPLACE MACRO pc_clean(s) AS regexp_replace(upper(s), '[^A-Z0-9]', '', 'g');
CREATE OR REPLACE MACRO pc_norm(s) AS CASE WHEN regexp_matches(pc_clean(s), '^[A-Z][0-9][A-Z][0-9][A-Z][0-9]$')
    THEN left(pc_clean(s), 3) || ' ' || right(pc_clean(s), 3) END;
-- "2045-5326 Bay Avenue" is unit-civic: the civic number is the part after the hyphen
CREATE OR REPLACE MACRO street_no(s) AS nullif(coalesce(nullif(regexp_extract(s, '^\s*\d+\s*-\s*(\d+)', 1), ''),
    regexp_extract(s, '^\s*(\d+)', 1)), '');
CREATE OR REPLACE MACRO street_key(s) AS lkey(list_filter(
    string_split(nclean(regexp_replace(regexp_replace(s, '^\s*\d+(\s*-\s*\d+)?[A-Za-z]?\s*', ''), ',.*$', '')), ' '),
    x -> x <> '' AND NOT list_contains(__STREET_STOP__, x))[1]);
CREATE OR REPLACE MACRO employer_norm(s) AS nullif(trim(array_to_string(list_filter(string_split(
    regexp_replace(regexp_replace(upper(strip_accents(regexp_replace(s, '\(.*?\)', '', 'g'))), '[^A-Z0-9 ]', ' ', 'g'),
        '\s+', ' ', 'g'), ' '),
    x -> x <> '' AND NOT list_contains(__EMP_SUFFIX__, x)), ' ')), '');
"""


def _sql_list(items: list[str]) -> str:
    return "[" + ", ".join(f"'{i}'" for i in items) + "]"


def mined_nicknames(con) -> list[tuple[str, str]]:
    """CRM records hold both first_name and preferred_name: every such pair is a nickname fact."""
    rows = con.execute(
        f"""
        SELECT lkey(nclean(preferred_name)) AS nick, lkey(first_tok(nclean(first_name))) AS formal, count(*) n
        FROM {raw('customers.csv')}
        WHERE preferred_name IS NOT NULL AND first_name IS NOT NULL
        GROUP BY ALL HAVING count(*) >= 5 AND nick <> formal
        """
    ).fetchall()
    return [(r[0], r[1]) for r in rows if r[0] and r[1]]


def build_nickname_table(con) -> None:
    pairs = {(lk(n), lk(f)) for n, f in nickname_pairs()}
    pairs |= set(mined_nicknames(con))
    df = pd.DataFrame(sorted(p for p in pairs if p[0] and p[1]), columns=["nick", "formal"])
    con.register("nick_df", df)
    con.execute(
        "CREATE OR REPLACE TABLE nick_map AS SELECT nick AS name_key, list(DISTINCT formal ORDER BY formal) AS formals "
        "FROM nick_df GROUP BY 1"
    )


def lk(s: str) -> str:
    return "".join(ch for ch in s.upper() if "A" <= ch <= "Z")


def _stage_sources(con) -> None:
    """Per-system staging tables with parsed (not yet aggregated) identity fields."""
    con.execute(
        f"""CREATE OR REPLACE TABLE compound_given AS SELECT nclean(first_name) AS name FROM {raw('customers.csv')}
            WHERE nclean(first_name) LIKE '% %' GROUP BY 1 HAVING count(*) >= 10"""
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE stg_crm AS
        SELECT
            'crm' AS system, crm_customer_id AS source_key, 'customers' AS source_tables,
            coalesce(full_name_raw, concat_ws(' ', first_name, middle_name, last_name)) AS name_raw,
            first_tok(nclean(first_name)) AS given_name,
            NULL::VARCHAR AS given_initial_raw,
            left(lkey(nclean(middle_name)), 1) AS middle_initial,
            nclean(last_name) AS family_name,
            lkey(first_tok(nclean(preferred_name))) AS pref_key,
            coalesce(TRY_CAST(date_of_birth AS DATE), dob_parse(dob_raw)) AS dob,
            coalesce(dob_raw, date_of_birth) AS dob_raw,
            dob_amb(dob_raw) AS dob_ambiguous,
            primary_phone_raw AS phone_raw,
            secondary_phone_raw AS phone2_raw,
            nullif(lower(trim(email)), '') AS email,
            coalesce(pc_norm(postal_code), pc_norm(postal_code_raw)) AS postal_code,
            NULL::VARCHAR AS postal_code2,
            street_no(address_line1) AS street_number,
            street_key(address_line1) AS street_key,
            upper(strip_accents(city)) AS city, province_code AS province,
            employer_name, employer_norm(employer_name) AS employer_norm,
            nullif(national_id_hash, '') AS national_id_hash,
            nullif(trim(duplicate_of_crm_id), '') AS duplicate_of_crm_id,
            TRY_CAST(record_created_ts AS TIMESTAMP) AS first_seen_ts,
            TRY_CAST(extract_ts AS TIMESTAMP) AS last_seen_ts,
            1 AS n_accounts,
            coalesce(is_deleted = 'true', false) AS is_deleted
        FROM {raw('customers.csv')}
        """
    )

    # Cards: three name layouts -- "GIVEN SURNAME", "SURNAME/GIVEN", "I. SURNAME" (embossed, max 21 chars)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE stg_cards_acct AS
        WITH c AS (SELECT *, nclean(cardholder_name_raw) AS n FROM {raw('card_accounts.csv')})
        SELECT
            src_customer_ref AS source_key, card_account_id AS account_id, cardholder_name_raw AS name_raw,
            CASE WHEN n LIKE '%/%' THEN first_tok(split_part(n, '/', 2))
                 WHEN regexp_matches(n, '^[A-Z] ') THEN NULL
                 ELSE first_tok(n) END AS given_name,
            CASE WHEN regexp_matches(n, '^[A-Z] ') THEN left(n, 1) END AS given_initial_raw,
            CASE WHEN n LIKE '%/%' THEN nullif(trim(split_part(n, '/', 1)), '')
                 WHEN regexp_matches(n, '^[A-Z] ') THEN nullif(trim(substr(n, 3)), '')
                 ELSE but_first(n) END AS family_name,
            dob_parse(cardholder_dob_raw) AS dob, cardholder_dob_raw AS dob_raw,
            dob_amb(cardholder_dob_raw) AS dob_ambiguous,
            cardholder_phone_raw AS phone_raw,
            pc_norm(cardholder_postal_raw) AS postal_code,
            TRY_CAST(open_date AS DATE) AS open_date, TRY_CAST(snapshot_date AS DATE) AS snapshot_date,
            nullif(autopay_source_account, '') AS autopay_source_account
        FROM c
        """
    )

    # Lending: mixed case = "Given Surname"; ALL CAPS = "SURNAME GIVEN"
    con.execute(
        rf"""
        CREATE OR REPLACE TABLE stg_lending_acct AS
        WITH l0 AS (SELECT *, nclean(borrower_name_raw) AS n,
                           borrower_name_raw = upper(borrower_name_raw) AS caps
                    FROM {raw('loan_accounts.csv')}),
        -- "SURNAME MARY GRACE": compound given names (mined from CRM first_name) must not be split
        l AS (SELECT l0.*, length(n) - length(replace(n, ' ', '')) >= 2
                           AND regexp_extract(n, '(\S+ \S+)$', 1) IN (SELECT name FROM compound_given) AS cmp FROM l0)
        SELECT
            src_customer_ref AS source_key, loan_id AS account_id, borrower_name_raw AS name_raw,
            CASE WHEN n NOT LIKE '% %' THEN NULL
                 WHEN caps AND cmp THEN first_tok(regexp_extract(n, '(\S+ \S+)$', 1))
                 WHEN caps THEN last_tok(n) ELSE first_tok(n) END AS given_name,
            NULL::VARCHAR AS given_initial_raw,
            CASE WHEN n NOT LIKE '% %' THEN n
                 WHEN caps AND cmp THEN nullif(trim(regexp_replace(n, '\s*\S+ \S+$', '')), '')
                 WHEN caps THEN but_last(n) ELSE but_first(n) END AS family_name,
            dob_parse(borrower_dob_raw) AS dob, borrower_dob_raw AS dob_raw,
            dob_amb(borrower_dob_raw) AS dob_ambiguous,
            borrower_phone_raw AS phone_raw,
            pc_norm(borrower_postal_raw) AS postal_code,
            TRY_CAST(origination_date AS DATE) AS open_date, TRY_CAST(snapshot_date AS DATE) AS snapshot_date,
            nullif(pad_source_account, '') AS pad_source_account,
            nullif(co_borrower_ref, '') AS co_borrower_ref
        FROM l
        """
    )

    # Deposits: "SURNAME I I" (initials only); CIF sometimes lost its leading zeros -> lpad to 10
    con.execute(
        rf"""
        CREATE OR REPLACE TABLE stg_core_acct AS
        WITH d AS (SELECT *, nclean(holder_name_raw) AS n FROM {raw('deposit_accounts.csv')})
        SELECT
            lpad(trim(src_customer_ref), 10, '0') AS source_key, src_customer_ref AS source_key_raw,
            deposit_account_id AS account_id, holder_name_raw AS name_raw,
            NULL::VARCHAR AS given_name,
            nullif(left(trim(regexp_extract(n, '((\s+[A-Z])+)$', 1)), 1), '') AS given_initial_raw,
            nullif(left(trim(substr(trim(regexp_extract(n, '((\s+[A-Z])+)$', 1)), 2)), 1), '') AS middle_initial,
            nullif(trim(regexp_replace(n, '(\s+[A-Z])+$', '')), '') AS family_name,
            dob_parse(holder_dob_raw) AS dob, holder_dob_raw AS dob_raw, dob_amb(holder_dob_raw) AS dob_ambiguous,
            holder_phone_raw AS phone_raw,
            pc_norm(holder_postal_raw) AS postal_code,
            TRY_CAST(open_date AS DATE) AS open_date, TRY_CAST(snapshot_date AS DATE) AS snapshot_date,
            coalesce(joint_account_flag = 'true', false) AS joint_account_flag,
            CASE WHEN nullif(joint_holder_ref, '') IS NOT NULL THEN lpad(trim(joint_holder_ref), 10, '0') END
                AS joint_holder_ref
        FROM d
        """
    )

    # Bureau: "SURNAME, GIVEN MIDDLE"; address "NUM STREET, CITY PR A1A1A1"
    con.execute(
        rf"""
        CREATE OR REPLACE TABLE stg_bureau AS
        WITH e AS (SELECT *, nclean(subject_name_reported) AS n FROM {raw('external.csv')})
        SELECT
            lpad(trim(bank_subject_ref), 10, '0') AS source_key, subject_name_reported AS name_raw,
            first_tok(trim(split_part(n, ',', 2))) AS given_name,
            left(lkey(split_part(trim(split_part(n, ',', 2)), ' ', 2)), 1) AS middle_initial,
            nullif(trim(split_part(n, ',', 1)), '') AS family_name,
            dob_parse(subject_dob_reported) AS dob, subject_dob_reported AS dob_raw,
            pc_norm(regexp_extract(upper(subject_address_reported), '([A-Z][0-9][A-Z]\s?[0-9][A-Z][0-9])\s*$', 1))
                AS postal_code,
            street_no(subject_address_reported) AS street_number,
            street_key(split_part(subject_address_reported, ',', 1)) AS street_key,
            nullif(trim(regexp_replace(split_part(upper(strip_accents(subject_address_reported)), ',', 2),
                '\s+[A-Z]{{2}}\s+[A-Z0-9]{{3}}\s?[A-Z0-9]{{3}}\s*$', '')), '') AS city,
            TRY_CAST(pull_date AS DATE) AS pull_date,
            TRY_CAST(file_since_date AS DATE) AS file_since_date,
            hit_status
        FROM e
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE stg_bureau_hist AS
        SELECT lpad(trim(CAST(bank_subject_ref AS VARCHAR)), 10, '0') AS source_key,
               count(*) AS n_pulls, max(CAST(pull_date AS DATE)) AS last_pull
        FROM {raw('bureau_history')} GROUP BY 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE stg_collections AS
        SELECT trim(coll_customer_ref) AS source_key, count(*) AS n_cases,
               min(TRY_CAST(case_open_date AS DATE)) AS first_case, max(TRY_CAST(case_open_date AS DATE)) AS last_case
        FROM {raw('collections_cases.csv')} WHERE nullif(trim(coll_customer_ref), '') IS NOT NULL GROUP BY 1
        """
    )


def _aggregate_accounts(con, stg: str, system: str, source_tables: str) -> None:
    """Collapse account rows to one record per customer ref: most informative name (full given name
    beats an initial), then latest snapshot; unmasked phone beats masked; latest non-null DOB/postal."""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE agg_{system} AS
        WITH a AS (
            SELECT *,
                (CASE WHEN given_name IS NOT NULL THEN '2' WHEN given_initial_raw IS NOT NULL THEN '1' ELSE '0' END)
                    || coalesce(CAST(snapshot_date AS VARCHAR), '') || account_id AS name_rank,
                (CASE WHEN ph10(phone_raw) IS NOT NULL THEN '2' WHEN ph_masked(phone_raw) THEN '1' ELSE '0' END)
                    || coalesce(CAST(snapshot_date AS VARCHAR), '') || account_id AS phone_rank,
                coalesce(CAST(snapshot_date AS VARCHAR), '') || account_id AS recency
            FROM {stg}
        )
        SELECT
            '{system}' AS system, source_key, '{source_tables}' AS source_tables,
            arg_max(name_raw, name_rank) FILTER (WHERE family_name IS NOT NULL) AS name_raw,
            arg_max(given_name, name_rank) FILTER (WHERE family_name IS NOT NULL) AS given_name,
            arg_max(given_initial_raw, name_rank) FILTER (WHERE family_name IS NOT NULL) AS given_initial_raw,
            {"arg_max(middle_initial, recency) FILTER (WHERE middle_initial IS NOT NULL)" if system == "core" else "NULL::VARCHAR"} AS middle_initial,
            arg_max(family_name, name_rank) FILTER (WHERE family_name IS NOT NULL) AS family_name,
            arg_max(dob, recency) FILTER (WHERE dob IS NOT NULL) AS dob,
            arg_max(dob_raw, recency) FILTER (WHERE dob IS NOT NULL) AS dob_raw,
            arg_max(dob_ambiguous, recency) FILTER (WHERE dob IS NOT NULL) AS dob_ambiguous,
            count(DISTINCT dob) AS n_distinct_dob,
            arg_max(phone_raw, phone_rank) FILTER (WHERE phone_raw IS NOT NULL) AS phone_raw,
            arg_max(postal_code, recency) FILTER (WHERE postal_code IS NOT NULL) AS postal_code,
            min(open_date) AS first_seen_date,
            max(snapshot_date) AS last_snapshot_date,
            count(*) AS n_accounts
        FROM a GROUP BY source_key
        """
    )


def _phone_e164(con) -> None:
    """E.164 via the phonenumbers library (region CA) on the distinct 10-digit numbers."""
    nums = con.execute(
        """
        SELECT DISTINCT p FROM (
            SELECT ph10(phone_raw) p FROM party_pre UNION ALL SELECT ph10(phone2_raw) FROM party_pre) WHERE p IS NOT NULL
        """
    ).fetchnumpy()["p"]
    e164, valid = [], []
    for n in nums:
        try:
            pn = phonenumbers.parse(n, "CA")
            e164.append(phonenumbers.format_number(pn, phonenumbers.PhoneNumberFormat.E164)
                        if phonenumbers.is_possible_number(pn) else None)
            valid.append(phonenumbers.is_valid_number(pn))
        except phonenumbers.NumberParseException:
            e164.append(None)
            valid.append(False)
    con.register("phone_df", pd.DataFrame({"p10": nums, "e164": e164, "valid": valid}))
    con.execute("CREATE OR REPLACE TABLE phone_map AS SELECT * FROM phone_df")


def _family_sdx(con) -> None:
    """Sound-alike surname code (Soundex of the letters-only family name) for blocking."""
    keys = con.execute("SELECT DISTINCT family_key FROM party_pre WHERE family_key IS NOT NULL").fetchnumpy()["family_key"]
    con.register("sdx_df", pd.DataFrame({"family_key": keys, "family_sdx": [jellyfish.soundex(k) for k in keys]}))
    con.execute("CREATE OR REPLACE TABLE sdx_map AS SELECT * FROM sdx_df")


def build(verbose: bool = True) -> dict:
    t0 = time.time()
    con = connect()
    con.execute(
        MACROS.replace("__STREET_STOP__", _sql_list(STREET_STOPWORDS)).replace(
            "__EMP_SUFFIX__", _sql_list(EMPLOYER_SUFFIXES)
        )
    )
    build_nickname_table(con)
    _stage_sources(con)
    if verbose:
        print(f"  staged sources in {time.time() - t0:.0f}s", flush=True)
    _aggregate_accounts(con, "stg_cards_acct", "cards", "card_accounts")
    _aggregate_accounts(con, "stg_lending_acct", "lending", "loan_accounts")
    _aggregate_accounts(con, "stg_core_acct", "core", "deposit_accounts")

    # Core banking: one record per CIF = bureau (full name, DOB, address) + deposits (phone, postal)
    con.execute(
        """
        CREATE OR REPLACE TABLE agg_core_full AS
        SELECT
            'core' AS system, coalesce(b.source_key, d.source_key) AS source_key,
            concat_ws(',', CASE WHEN d.source_key IS NOT NULL THEN 'deposit_accounts' END,
                      CASE WHEN b.source_key IS NOT NULL THEN 'external' END,
                      CASE WHEN h.source_key IS NOT NULL THEN 'bureau_history' END) AS source_tables,
            coalesce(b.name_raw, d.name_raw) AS name_raw,
            b.given_name,
            CASE WHEN b.given_name IS NULL THEN d.given_initial_raw END AS given_initial_raw,
            coalesce(b.middle_initial, d.middle_initial) AS middle_initial,
            coalesce(b.family_name, d.family_name) AS family_name,
            coalesce(b.dob, d.dob) AS dob, coalesce(b.dob_raw, d.dob_raw) AS dob_raw,
            CASE WHEN b.dob IS NOT NULL THEN false ELSE coalesce(d.dob_ambiguous, false) END AS dob_ambiguous,
            d.phone_raw,
            coalesce(d.postal_code, b.postal_code) AS postal_code,
            CASE WHEN d.postal_code IS NOT NULL AND b.postal_code <> d.postal_code THEN b.postal_code END AS postal_code2,
            b.street_number, b.street_key, b.city,
            d.first_seen_date, greatest(d.last_snapshot_date, b.pull_date, h.last_pull) AS last_snapshot_date,
            coalesce(d.n_accounts, 0) AS n_accounts
        FROM stg_bureau b
        FULL OUTER JOIN agg_core d ON d.source_key = b.source_key
        LEFT JOIN stg_bureau_hist h ON h.source_key = coalesce(b.source_key, d.source_key)
        """
    )
    # Bureau-history CIFs missing from external entirely (normally none) still get a record
    con.execute(
        """
        INSERT INTO agg_core_full (system, source_key, source_tables, last_snapshot_date, n_accounts)
        SELECT 'core', h.source_key, 'bureau_history', h.last_pull, 0
        FROM stg_bureau_hist h ANTI JOIN agg_core_full c ON c.source_key = h.source_key
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE party_pre AS
        SELECT system, source_key, source_tables, name_raw, given_name, given_initial_raw, middle_initial,
               family_name, pref_key, dob, dob_raw, dob_ambiguous, phone_raw, phone2_raw, email, postal_code,
               postal_code2, street_number, street_key, city, province, employer_name, employer_norm,
               national_id_hash, duplicate_of_crm_id, CAST(first_seen_ts AS DATE) AS first_seen_date,
               CAST(last_seen_ts AS DATE) AS last_snapshot_date, n_accounts, is_deleted
        FROM stg_crm
        UNION ALL BY NAME
        SELECT system, source_key, source_tables, name_raw, given_name, given_initial_raw, middle_initial,
               family_name, dob, dob_raw, dob_ambiguous, phone_raw, postal_code, first_seen_date,
               last_snapshot_date, n_accounts FROM agg_cards
        UNION ALL BY NAME
        SELECT system, source_key, source_tables, name_raw, given_name, given_initial_raw, middle_initial,
               family_name, dob, dob_raw, dob_ambiguous, phone_raw, postal_code, first_seen_date,
               last_snapshot_date, n_accounts FROM agg_lending
        UNION ALL BY NAME
        SELECT * FROM agg_core_full
        UNION ALL BY NAME
        SELECT 'collections' AS system, source_key, 'collections_cases' AS source_tables, first_case AS first_seen_date,
               last_case AS last_snapshot_date, n_cases AS n_accounts FROM stg_collections
        """
    )
    con.execute(
        "CREATE OR REPLACE TABLE party_pre2 AS SELECT *, lkey(nclean(family_name)) AS family_key FROM party_pre"
    )
    con.execute("DROP TABLE party_pre; ALTER TABLE party_pre2 RENAME TO party_pre")
    _phone_e164(con)
    _family_sdx(con)

    out = out_dir()
    con.execute(
        f"""
        COPY (
        WITH p AS (
            SELECT p.*,
                lkey(p.given_name) AS given_key,
                coalesce(left(lkey(p.given_name), 1), p.given_initial_raw) AS given_initial,
                ph10(p.phone_raw) AS phone10, ph_masked(p.phone_raw) AS phone_masked,
                ph_key(p.phone_raw) AS phone_key, ph10(p.phone2_raw) AS phone2_10
            FROM party_pre p
        )
        SELECT
            p.system || ':' || p.source_key AS record_id, p.system, p.source_key, p.source_tables, p.name_raw,
            p.given_name, p.given_key, p.given_initial, p.middle_initial, p.family_name, p.family_key,
            left(p.family_key, 1) AS family_initial, s.family_sdx,
            list_distinct(list_filter(list_concat(
                [p.given_key], coalesce(n1.formals, []), [p.pref_key], coalesce(n2.formals, [])), x -> x IS NOT NULL))
                AS given_variants,
            coalesce(n1.formals[1], p.given_key) AS given_canon,
            p.pref_key,
            p.dob, p.dob_raw, coalesce(p.dob_ambiguous, false) AS dob_ambiguous, dob_key(p.dob) AS dob_key,
            year(p.dob) AS dob_year,
            p.phone_raw, pm.e164 AS phone_e164, p.phone_key, p.phone_masked, pm.valid AS phone_valid,
            pm2.e164 AS phone2_e164,
            p.email, split_part(p.email, '@', 1) AS email_local,
            p.postal_code, left(p.postal_code, 3) AS fsa, p.postal_code2,
            p.street_number, p.street_key, p.city, p.province,
            p.employer_name, p.employer_norm,
            p.national_id_hash, p.duplicate_of_crm_id,
            p.first_seen_date, p.last_snapshot_date, p.n_accounts, coalesce(p.is_deleted, false) AS is_deleted
        FROM p
        LEFT JOIN nick_map n1 ON n1.name_key = p.given_key
        LEFT JOIN nick_map n2 ON n2.name_key = p.pref_key
        LEFT JOIN phone_map pm ON pm.p10 = p.phone10
        LEFT JOIN phone_map pm2 ON pm2.p10 = p.phone2_10
        LEFT JOIN sdx_map s ON s.family_key = p.family_key
        ) TO {q(out / 'party_records.parquet')} (FORMAT parquet, COMPRESSION zstd)
        """
    )

    # Account index: account -> owning customer ref, plus the account-level link columns
    con.execute(
        f"""
        COPY (
            SELECT 'cards' AS system, account_id, source_key, open_date, snapshot_date,
                   autopay_source_account AS linked_deposit_account, NULL::VARCHAR AS co_ref,
                   NULL::BOOLEAN AS joint_account_flag, NULL::VARCHAR AS joint_holder_ref
            FROM stg_cards_acct
            UNION ALL
            SELECT 'lending', account_id, source_key, open_date, snapshot_date, pad_source_account, co_borrower_ref,
                   NULL, NULL FROM stg_lending_acct
            UNION ALL
            SELECT 'core', account_id, source_key, open_date, snapshot_date, NULL, NULL,
                   joint_account_flag, joint_holder_ref FROM stg_core_acct
        ) TO {q(out / 'account_index.parquet')} (FORMAT parquet, COMPRESSION zstd)
        """
    )
    stats = dict(
        con.execute(
            f"SELECT system, count(*) FROM read_parquet({q(out / 'party_records.parquet')}) GROUP BY 1 ORDER BY 1"
        ).fetchall()
    )
    stats["cif_zero_stripped_rows"] = con.execute(
        "SELECT count(*) FROM stg_core_acct WHERE source_key <> trim(source_key_raw)"
    ).fetchone()[0]
    stats["seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(f"  party_records: {stats}", flush=True)
    con.close()
    return stats


if __name__ == "__main__":
    build()
