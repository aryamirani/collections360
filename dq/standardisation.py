"""DQ register entries for the standardisations our identity pipeline already performs.

`identity/standardise.py` maps phone, postal code and name layouts from five systems onto one schema. Those raw
variants are data-quality findings in their own right, so they are counted here (raw bronze columns, with the same
macros the identity code uses) and cross-checked against the standardised values in
`data/identity/party_records.parquet`. Every number comes from a query; nothing is typed in.

Entries carry detected_by = "identity standardisation". They are appended after the contract rules, so the ids of the
existing register entries do not move. `dq.register.main` evaluates them; `python -m dq.register --standardisation-only`
refreshes just these rows in an existing register.
"""

from __future__ import annotations

import pandas as pd
import phonenumbers

from identity.standardise import EMPLOYER_SUFFIXES, MACROS, STREET_STOPWORDS, _sql_list
from ingest.common import DQ_DIR, REPO, bronze_source, sql_str

DETECTED_BY = "identity standardisation"
PARTY = f"read_parquet({sql_str((REPO / 'data' / 'identity' / 'party_records.parquet').as_posix())})"

# (bronze table, raw phone column, identity system, party_records phone is this column)
PHONE_SOURCES = [
    ("customers", "primary_phone_raw", "crm", True),
    ("customers", "secondary_phone_raw", "crm", False),
    ("card_accounts", "cardholder_phone_raw", "cards", True),
    ("loan_accounts", "borrower_phone_raw", "lending", True),
    ("deposit_accounts", "holder_phone_raw", "core", True),
]
POSTAL_SOURCES = [
    ("customers", "postal_code_raw", "CRM keys the postal code by hand (the clean `postal_code` column is also loaded)"),
    ("card_accounts", "cardholder_postal_raw", "card embossing file"),
    ("loan_accounts", "borrower_postal_raw", "lending system"),
    ("deposit_accounts", "holder_postal_raw", "core banking"),
]

PHONE_CLASSES = ["masked", "country_code_prefix", "parentheses", "dots", "dashes", "plain_digits"]
POSTAL_CLASSES = ["malformed_pattern", "lowercase", "no_space", "other_spacing"]


def b(t: str) -> str:
    return bronze_source(t)


def phone_class(c: str) -> str:
    return (f"CASE WHEN {c} LIKE '%x%' THEN 'masked' WHEN {c} LIKE '+%' THEN 'country_code_prefix' "
            f"WHEN {c} LIKE '(%' THEN 'parentheses' WHEN {c} LIKE '%.%' THEN 'dots' WHEN {c} LIKE '%-%' THEN 'dashes' "
            f"ELSE 'plain_digits' END")


def postal_class(c: str) -> str:
    return (f"CASE WHEN NOT regexp_matches(upper(regexp_replace({c}, '[^A-Za-z0-9]', '', 'g')), "
            f"'^[A-Z][0-9][A-Z][0-9][A-Z][0-9]$') THEN 'malformed_pattern' WHEN regexp_matches({c}, '[a-z]') THEN 'lowercase' "
            f"WHEN {c} NOT LIKE '% %' THEN 'no_space' ELSE 'other_spacing' END")


NON_CANONICAL_POSTAL = "NOT regexp_full_match({c}, '[A-Z][0-9][A-Z] [0-9][A-Z][0-9]')"


def prepare(con) -> None:
    """Identity macros (ph10, ph_masked, pc_norm, nclean, ...) + the E.164 possibility of every distinct raw phone."""
    con.execute(MACROS.replace("__STREET_STOP__", _sql_list(STREET_STOPWORDS)).replace("__EMP_SUFFIX__", _sql_list(EMPLOYER_SUFFIXES)))
    parts = " UNION ".join(f"SELECT ph10({c}) p FROM {b(t)}" for t, c, _, _ in PHONE_SOURCES)
    nums = con.execute(f"SELECT p FROM ({parts}) WHERE p IS NOT NULL").fetchnumpy()["p"]
    possible = []
    for n in nums:
        try:
            possible.append(bool(phonenumbers.is_possible_number(phonenumbers.parse(n, "CA"))))  # same test as identity
        except phonenumbers.NumberParseException:
            possible.append(False)
    con.register("dq_phone_df", pd.DataFrame({"p10": nums, "possible": possible}))
    con.execute("CREATE OR REPLACE TEMP TABLE dq_phone_possible AS SELECT * FROM dq_phone_df")


def _phone_checks() -> list[dict]:
    out = []
    for t, c, system, in_party in PHONE_SOURCES:
        sysname = {"crm": "CRM", "cards": "Cards", "lending": "Lending", "core": "Core banking"}[system]
        extra = {f"variant_{k}": f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL AND NOT regexp_full_match({c}, '\\+1[0-9]{{10}}') AND ({phone_class(c)}) = '{k}'"
                 for k in PHONE_CLASSES}
        extra["non_null_phones"] = f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL"
        out.append(dict(
            table=t, column=c, issue_type="mixed_format", drop_zero_extras=True,
            description=f"{sysname} phone numbers are not in E.164 (+1XXXXXXXXXX). Formats seen in this column are listed in "
                        "the breakdown (dashes, dots, parentheses, '+1' with spaces, bare 10 digits, masked). The same "
                        "person's number therefore looks different in each system.",
            rows_sql=f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL AND NOT regexp_full_match({c}, '\\+1[0-9]{{10}}')",
            extra_sql=extra,
            handling="Normalised to E.164 (phonenumbers, region CA) as party_records.phone_e164. It feeds matching and the gold "
                     "phone fallback (no CRM record, or a low-confidence link takes the delinquent account's own phone); the "
                     "raw value stays in the source column.",
            detected_by=DETECTED_BY, source_hint="identity/standardise.py (ph10 + phonenumbers); not in ops_events",
        ))
        extra_u = {"digits_not_10_or_11": f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL AND NOT ph_masked({c}) AND ph10({c}) IS NULL",
                   "ten_digits_not_possible_number": f"SELECT count(*) FROM {b(t)} x JOIN dq_phone_possible m ON m.p10 = ph10(x.{c}) WHERE NOT m.possible"}
        if in_party:
            extra_u["party_records_without_e164"] = (f"SELECT count(*) FROM {PARTY} WHERE system = '{system}' AND phone_raw IS NOT NULL "
                                                     "AND phone_e164 IS NULL AND NOT coalesce(phone_masked, false)")
        out.append(dict(
            table=t, column=c, issue_type="unparseable_value", drop_zero_extras=True,
            description=f"{sysname} phone numbers that cannot be turned into a valid E.164 number: not 10 digits (or 11 with a "
                        "leading 1), or a 10-digit number that phonenumbers rejects as not possible for Canada. Masked card "
                        "numbers are counted separately.",
            rows_sql=(f"SELECT count(*) FROM {b(t)} x LEFT JOIN dq_phone_possible m ON m.p10 = ph10(x.{c}) "
                      f"WHERE x.{c} IS NOT NULL AND NOT ph_masked(x.{c}) AND (ph10(x.{c}) IS NULL OR NOT coalesce(m.possible, false))"),
            extra_sql=extra_u,
            handling="phone_e164 is NULL in party_records (phone_valid false), so the number is not used as a match key or a gold "
                     "contact phone. The record is still matched on name, DOB and postal code, and the raw value stays in the "
                     "source column. `party_records_without_e164` counts the standardised records (one per source customer key) "
                     "left without a number.",
            detected_by=DETECTED_BY, source_hint="identity/standardise.py (_phone_e164); not in ops_events",
        ))
    # masked card phones
    c = "cardholder_phone_raw"
    masked = lambda t, col: f"SELECT count(*) FROM {b(t)} WHERE {col} LIKE '%x%'"
    out.append(dict(
        table="card_accounts", column=c, issue_type="masked_value",
        description="Card-file phone numbers are partly masked: area code and exchange, `xxx`, then the last two digits "
                    "(e.g. 519555xxx42), so three digits are missing. No other source masks phones (see breakdown). A masked "
                    "number cannot be dialled, converted to E.164 or compared digit for digit with the full number in another system.",
        rows_sql=f"SELECT count(*) FROM {b('card_accounts')} WHERE regexp_full_match({c}, '[0-9]{{6}}x{{3}}[0-9]{{2}}')",
        extra_sql={
            "masked_other_pattern": f"SELECT count(*) FROM {b('card_accounts')} WHERE {c} LIKE '%x%' AND NOT regexp_full_match({c}, '[0-9]{{6}}x{{3}}[0-9]{{2}}')",
            "masked_in_customers_phones": f"SELECT count(*) FROM {b('customers')} WHERE primary_phone_raw LIKE '%x%' OR secondary_phone_raw LIKE '%x%'",
            "masked_in_loan_accounts": masked("loan_accounts", "borrower_phone_raw"),
            "masked_in_deposit_accounts": masked("deposit_accounts", "holder_phone_raw"),
            "cards_records_left_with_masked_phone_only": f"SELECT count(*) FROM {PARTY} WHERE system = 'cards' AND phone_masked",
        },
        handling="Never used as a contact phone. Identity builds a mask-tolerant phone_key (area code + exchange + last two "
                 "digits) so a masked card number can still be compared with a full number elsewhere, and when a card ref also "
                 "has an unmasked number on another account, that one wins. `cards_records_left_with_masked_phone_only` counts the "
                 "card customer keys with no full number at all.",
        detected_by=DETECTED_BY, source_hint="identity/standardise.py (ph_masked, ph_key); README: card phones masked",
    ))
    return out


def _postal_checks() -> list[dict]:
    out = []
    for t, c, note in POSTAL_SOURCES:
        extra = {k: f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL AND {NON_CANONICAL_POSTAL.format(c=c)} AND ({postal_class(c)}) = '{k}'"
                 for k in POSTAL_CLASSES}
        extra["non_null_postal_codes"] = f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL"
        out.append(dict(
            table=t, column=c, issue_type="mixed_format", drop_zero_extras=True,
            description=f"Postal codes not in the canonical `A1A 1A1` layout ({note}). Classes (exclusive, in this order): "
                        "malformed_pattern (not letter-digit-letter-digit-letter-digit once spaces and punctuation are "
                        "removed), lowercase, no_space (e.g. K1A0B1), other_spacing.",
            rows_sql=f"SELECT count(*) FROM {b(t)} WHERE {c} IS NOT NULL AND {NON_CANONICAL_POSTAL.format(c=c)}",
            extra_sql=extra,
            handling="Upper-cased and re-spaced to `A1A 1A1` by identity (pc_norm), with the FSA as its first three characters. A "
                     "malformed value normalises to NULL (for CRM the clean `postal_code` column is tried first). The raw value "
                     "stays in the source column.",
            detected_by=DETECTED_BY, source_hint="identity/standardise.py (pc_norm); not in ops_events",
        ))
    addr = "subject_address_reported"
    out.append(dict(
        table="external", column=addr, issue_type="mixed_format",
        description="The bureau holds the postal code only inside the free-text address (`NUM STREET, CITY PR A1A1A1`) and "
                    "without the space.",
        rows_sql=f"SELECT count(*) FROM {b('external')} WHERE regexp_matches(upper({addr}), '[A-Z][0-9][A-Z][0-9][A-Z][0-9]\\s*$')",
        extra_sql={"non_null_addresses": f"SELECT count({addr}) FROM {b('external')}"},
        handling="The trailing postal code is extracted and normalised to `A1A 1A1`; civic number, street name and city are "
                 "parsed from the same string.",
        detected_by=DETECTED_BY, source_hint="identity/standardise.py (stg_bureau); not in ops_events",
    ))
    return out


def _name_checks() -> list[dict]:
    out = []

    def add(t, c, desc, rows_sql, extra, handling):
        out.append(dict(table=t, column=c, issue_type="name_order", description=desc, rows_sql=rows_sql, extra_sql=extra,
                        handling=handling, detected_by=DETECTED_BY, source_hint="identity/standardise.py (name layouts); not in ops_events"))

    add("external", "subject_name_reported",
        "Bureau subject names are surname first: `SURNAME, GIVEN MIDDLE`.",
        f"SELECT count(*) FROM {b('external')} WHERE subject_name_reported LIKE '%,%'",
        {"non_null_names": f"SELECT count(subject_name_reported) FROM {b('external')}",
         "party_records_core_with_given_and_family": f"SELECT count(*) FROM {PARTY} WHERE system = 'core' AND name_raw LIKE '%,%' AND given_key IS NOT NULL AND family_key IS NOT NULL"},
        "Split on the comma into family name and given/middle name (given_key, family_key, middle_initial) before matching.")
    add("card_accounts", "cardholder_name_raw",
        "Card embossing names come in three layouts: `GIVEN SURNAME`, surname first as `SURNAME/GIVEN`, and `I. SURNAME` "
        "(initial only, truncated to 21 characters).",
        f"SELECT count(*) FROM {b('card_accounts')} WHERE cardholder_name_raw LIKE '%/%'",
        {"initial_then_surname": f"SELECT count(*) FROM {b('card_accounts')} WHERE regexp_matches(cardholder_name_raw, '^[A-Za-z]\\. ')",
         "non_null_names": f"SELECT count(cardholder_name_raw) FROM {b('card_accounts')}",
         "party_records_cards_with_given_and_family": f"SELECT count(*) FROM {PARTY} WHERE system = 'cards' AND name_raw LIKE '%/%' AND given_key IS NOT NULL AND family_key IS NOT NULL"},
        "The `SURNAME/GIVEN` layout is swapped into given and family name; an initial-only name keeps the initial "
        "(given_initial) and is matched on the initial.")
    add("loan_accounts", "borrower_name_raw",
        "Lending borrower names are `Given Surname` in mixed case but `SURNAME GIVEN` (surname first) when the source wrote "
        "them in capitals.",
        f"SELECT count(*) FROM {b('loan_accounts')} WHERE borrower_name_raw = upper(borrower_name_raw) AND borrower_name_raw LIKE '% %'",
        {"mixed_case_given_first": f"SELECT count(*) FROM {b('loan_accounts')} WHERE borrower_name_raw <> upper(borrower_name_raw)",
         "non_null_names": f"SELECT count(borrower_name_raw) FROM {b('loan_accounts')}"},
        "ALL-CAPS names are read as `SURNAME GIVEN` (compound given names mined from CRM are kept together); mixed-case "
        "names as `Given Surname`.")
    add("deposit_accounts", "holder_name_raw",
        "Deposit holder names are surname first with initials only: `SURNAME I I`.",
        f"SELECT count(*) FROM {b('deposit_accounts')} WHERE regexp_matches(holder_name_raw, '^\\S.* [A-Z]( [A-Z])?$')",
        {"non_null_names": f"SELECT count(holder_name_raw) FROM {b('deposit_accounts')}"},
        "Trailing initials become given_initial / middle_initial and the rest the family name; deposit names are matched "
        "on surname + initial, and the full given name comes from the bureau record of the same CIF.")
    add("customers", "full_name_raw",
        "CRM `full_name_raw` is sometimes keyed as `Last, First` instead of `First Middle Last` (the separate first_name / "
        "last_name columns are correct on these rows).",
        f"SELECT count(*) FROM {b('customers')} WHERE regexp_full_match(full_name_raw, '[^,]+, [^,]+')",
        {"non_null_full_names": f"SELECT count(full_name_raw) FROM {b('customers')}"},
        "Not used for matching or gold: given and family names are taken from first_name / last_name; full_name_raw is only "
        "carried as name_raw.")
    return out


def _case_checks() -> list[dict]:
    caps = lambda c: f"({c} = upper({c}) AND regexp_matches({c}, '[A-Z]{{2}}'))"
    return [dict(
        table="customers", column="first_name, last_name", issue_type="name_case",
        description="CRM first names keyed in ALL CAPS (e.g. PATRICK next to the mixed-case surname `St Laurent`); a name is "
                    "ALL CAPS when it has two or more letters and equals its upper-case form. No CRM last name is affected.",
        rows_sql=f"SELECT count(*) FROM {b('customers')} WHERE {caps('first_name')} OR {caps('last_name')}",
        extra_sql={"first_name_all_caps": f"SELECT count(*) FROM {b('customers')} WHERE {caps('first_name')}",
                   "last_name_all_caps": f"SELECT count(*) FROM {b('customers')} WHERE {caps('last_name')}",
                   "both_all_caps": f"SELECT count(*) FROM {b('customers')} WHERE {caps('first_name')} AND {caps('last_name')}"},
        handling="Case is ignored for matching (names are upper-cased and accent-stripped). In gold, every all-caps word of "
                 "full_name is proper-cased for display (Mc/Mac, O', hyphens and apostrophes handled), and the source values are "
                 "untouched and named by field_lineage.",
        detected_by=DETECTED_BY, source_hint="identity/standardise.py (nclean); dbt/models/gold/c360_customer.sql (proper_case)",
    )]


def checks() -> list[dict]:
    return _phone_checks() + _postal_checks() + _name_checks() + _case_checks()
