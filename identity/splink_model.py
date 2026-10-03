"""Step 3: probabilistic matching with Splink (DuckDB backend) across CRM, cards, lending and core banking.

Collections records carry no PII and are attached by exact rules only (identity/exact.py).

Blocking (union of tight rules, so ~3M records never meet a cartesian product):
    dob (day/month-swap tolerant key) + surname initial | dob key + given initial | phone key
    | soundex(surname) + FSA | email | canonical given + surname + birth year
Comparisons: surname (exact w/ TF, JW), given name (exact w/ TF, nickname, JW, initial-only), DOB (exact,
day/month swap, 1-char typo, same year), phone (E.164, mask-compatible key, secondary phone), postal (exact,
FSA), street (number + name), email, employer, CRM duplicate pointer (duplicate_of_crm_id is a feature only).
national_id_hash is NOT a feature: it is an exact rule and the CRM-CRM evaluation label.
Training: prior from deterministic rules, u by random sampling, m by EM on three blocking rules.

Output: <out>/match_pairs.parquet  (record_id_l, record_id_r, match_probability, match_weight, gamma_* levels)
        <out>/splink_model.json
"""

from __future__ import annotations

import json
import time

import splink.comparison_level_library as cll
import splink.comparison_library as cl
from splink import Linker, SettingsCreator, block_on
from splink.backends.duckdb import DuckDBAPI

from identity.config import connect, out_dir, q, settings

COLS = [
    "record_id", "system", "source_key", "given_key", "given_initial", "given_variants", "given_canon",
    "family_key", "family_initial", "family_sdx", "dob", "dob_key", "dob_year", "phone_e164", "phone2_e164",
    "phone_key", "phone_masked", "postal_code", "postal_code2", "fsa", "street_number", "street_key", "email",
    "email_local", "employer_norm", "duplicate_of_crm_id",
]

# gamma value -> label, per comparison (gamma -1 is always "null": one side missing)
LEVELS: dict[str, dict[int, str]] = {
    "family": {3: "exact", 2: "very similar (JW>=0.95)", 1: "similar (JW>=0.88)", 0: "different"},
    "given": {4: "exact", 3: "nickname match", 2: "similar (JW>=0.90)", 1: "initial only, agrees", 0: "different"},
    "dob": {4: "exact", 3: "day/month swapped", 2: "1-digit typo", 1: "same year only", 0: "different"},
    "phone": {3: "exact", 2: "masked number compatible", 1: "matches secondary phone", 0: "different"},
    "postal": {2: "exact", 1: "same FSA", 0: "different"},
    "street": {2: "same number + street", 1: "same civic number", 0: "different"},
    "email": {2: "exact", 1: "similar local part", 0: "different"},
    "employer": {2: "exact", 1: "similar (JW>=0.90)", 0: "different"},
    "dup_pointer": {1: "CRM duplicate pointer", 0: "no pointer"},
}


def _null(cond: str, label: str = "null") -> cll.CustomLevel:
    return cll.CustomLevel(cond, label).configure(is_null_level=True)


def comparisons() -> list:
    family = cl.CustomComparison(
        output_column_name="family",
        comparison_description="surname",
        comparison_levels=[
            _null("family_key_l IS NULL OR family_key_r IS NULL"),
            cll.ExactMatchLevel("family_key", term_frequency_adjustments=True),
            cll.JaroWinklerLevel("family_key", 0.95),
            cll.JaroWinklerLevel("family_key", 0.88),
            cll.ElseLevel(),
        ],
    )
    given = cl.CustomComparison(
        output_column_name="given",
        comparison_description="given name",
        comparison_levels=[
            _null("given_initial_l IS NULL OR given_initial_r IS NULL"),
            cll.ExactMatchLevel("given_key", term_frequency_adjustments=True),
            cll.CustomLevel("list_has_any(given_variants_l, given_variants_r)", "nickname"),
            cll.JaroWinklerLevel("given_key", 0.90),
            cll.CustomLevel(
                "(given_key_l IS NULL OR given_key_r IS NULL) AND given_initial_l = given_initial_r", "initial"
            ),
            cll.ElseLevel(),
        ],
    )
    dob = cl.CustomComparison(
        output_column_name="dob",
        comparison_description="date of birth",
        comparison_levels=[
            _null("dob_l IS NULL OR dob_r IS NULL"),
            cll.CustomLevel("dob_l = dob_r", "exact"),
            cll.CustomLevel("dob_key_l = dob_key_r", "day/month swap"),
            cll.CustomLevel("levenshtein(CAST(dob_l AS VARCHAR), CAST(dob_r AS VARCHAR)) <= 1", "1 typo"),
            cll.CustomLevel("dob_year_l = dob_year_r", "same year"),
            cll.ElseLevel(),
        ],
    )
    phone = cl.CustomComparison(
        output_column_name="phone",
        comparison_description="phone",
        comparison_levels=[
            _null("phone_key_l IS NULL OR phone_key_r IS NULL"),
            cll.CustomLevel("phone_e164_l = phone_e164_r", "exact"),
            cll.CustomLevel("(phone_masked_l OR phone_masked_r) AND phone_key_l = phone_key_r", "masked compatible"),
            cll.CustomLevel(
                "phone_e164_l = phone2_e164_r OR phone2_e164_l = phone_e164_r OR phone2_e164_l = phone2_e164_r",
                "secondary",
            ),
            cll.ElseLevel(),
        ],
    )
    postal = cl.CustomComparison(
        output_column_name="postal",
        comparison_description="postal code",
        comparison_levels=[
            _null("postal_code_l IS NULL OR postal_code_r IS NULL"),
            cll.CustomLevel(
                "postal_code_l = postal_code_r OR postal_code_l = postal_code2_r OR postal_code2_l = postal_code_r",
                "exact",
            ),
            cll.CustomLevel("fsa_l = fsa_r", "same FSA"),
            cll.ElseLevel(),
        ],
    )
    street = cl.CustomComparison(
        output_column_name="street",
        comparison_description="street address",
        comparison_levels=[
            _null("street_number_l IS NULL OR street_number_r IS NULL"),
            cll.CustomLevel("street_number_l = street_number_r AND street_key_l = street_key_r", "number+street"),
            cll.CustomLevel("street_number_l = street_number_r", "number"),
            cll.ElseLevel(),
        ],
    )
    email = cl.CustomComparison(
        output_column_name="email",
        comparison_description="email",
        comparison_levels=[
            _null("email_l IS NULL OR email_r IS NULL"),
            cll.ExactMatchLevel("email"),
            cll.CustomLevel("jaro_winkler_similarity(email_local_l, email_local_r) >= 0.88", "similar local part"),
            cll.ElseLevel(),
        ],
    )
    employer = cl.CustomComparison(
        output_column_name="employer",
        comparison_description="employer",
        comparison_levels=[
            _null("employer_norm_l IS NULL OR employer_norm_r IS NULL"),
            cll.ExactMatchLevel("employer_norm"),
            cll.JaroWinklerLevel("employer_norm", 0.90),
            cll.ElseLevel(),
        ],
    )
    dup = cl.CustomComparison(
        output_column_name="dup_pointer",
        comparison_description="CRM duplicate_of_crm_id pointer (hint)",
        comparison_levels=[
            cll.CustomLevel(
                "system_l = 'crm' AND system_r = 'crm' AND "
                "(duplicate_of_crm_id_l = source_key_r OR duplicate_of_crm_id_r = source_key_l)",
                "pointer",
            ),
            cll.ElseLevel(),
        ],
    )
    return [family, given, dob, phone, postal, street, email, employer, dup]


BLOCKING = [
    block_on("dob_key", "family_initial"),
    block_on("dob_key", "given_initial"),
    block_on("phone_key"),
    block_on("family_sdx", "fsa"),
    block_on("email"),
    block_on("given_canon", "family_key", "dob_year"),
]


# u for levels that random sampling essentially never observes (left untrained otherwise)
RARE_U = {("phone", "secondary"): 1e-6, ("dup_pointer", "pointer"): 1e-8}
MIN_WEIGHT = -12.0  # floor on any non-null level's match weight (log2 m/u)


def clamp_model(model: dict) -> dict:
    """Guard against degenerate EM estimates (e.g. m -> 0 on a level that is rare among blocked pairs, which
    would let one field veto every other agreement): fill rare u values, floor each level's weight at MIN_WEIGHT."""
    for c in model["comparisons"]:
        for lv in c["comparison_levels"]:
            if lv.get("is_null_level"):
                continue
            key = (c["output_column_name"], lv.get("label_for_charts"))
            if lv.get("u_probability") is None and key in RARE_U:
                lv["u_probability"] = RARE_U[key]
            m, u = lv.get("m_probability"), lv.get("u_probability")
            if m is not None and u:
                lv["m_probability"] = max(m, u * 2**MIN_WEIGHT)
    return model


def make_input(con, sample: int | None) -> int:
    """Create table party_in (PII systems only). With --sample N: all records in a random set of FSAs
    that together hold >= N CRM records, so each sampled person keeps their records from every system."""
    pr = q(out_dir() / "party_records.parquet")
    where = "system <> 'collections' AND (family_key IS NOT NULL OR dob IS NOT NULL)"
    if sample:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE sample_fsa AS
            WITH f AS (SELECT fsa, count(*) n FROM read_parquet({pr}) WHERE system = 'crm' AND fsa IS NOT NULL GROUP BY 1),
                 c AS (SELECT fsa, sum(n) OVER (ORDER BY hash(fsa || 'seed42')) AS cum FROM f)
            SELECT fsa FROM c WHERE cum - 0 <= {int(sample)} OR cum = (SELECT min(cum) FROM c)
            """
        )
        where += " AND fsa IN (SELECT fsa FROM sample_fsa)"
    con.execute(f"CREATE OR REPLACE TABLE party_in AS SELECT {', '.join(COLS)} FROM read_parquet({pr}) WHERE {where}")
    n = con.execute("SELECT count(*) FROM party_in").fetchone()[0]
    if sample:
        con.execute(
            f"""COPY (SELECT record_id FROM party_in UNION ALL
                      SELECT 'collections:' || source_key FROM read_parquet({pr}) c
                      WHERE c.system = 'collections' AND 'crm:' || c.source_key IN (SELECT record_id FROM party_in))
                TO {q(out_dir(sample) / 'sample_records.parquet')} (FORMAT parquet)"""
        )
    return n


def run(sample: int | None = None, verbose: bool = True) -> dict:
    t0 = time.time()
    cfg = settings()
    out = out_dir(sample)
    con = connect()
    n = make_input(con, sample)
    if verbose:
        print(f"  splink input: {n:,} records", flush=True)

    db_api = DuckDBAPI(con)
    sdf = db_api.register("party_in", dataset_display_name="party_records")
    st = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="record_id",
        comparisons=comparisons(),
        blocking_rules_to_generate_predictions=BLOCKING,
        probability_two_random_records_match=cfg["splink"]["probability_two_random_records_match"],
        retain_matching_columns=True,
        retain_intermediate_calculation_columns=False,
        additional_columns_to_retain=["system", "source_key"],
        max_iterations=20,
    )
    linker = Linker(sdf, st, log_level="WARNING" if not verbose else "INFO")

    # Prior: share of pairs that are matches, from strict deterministic rules with an assumed recall
    linker.training.estimate_probability_two_random_records_match(
        [
            block_on("dob", "family_key", "given_key"),
            block_on("phone_e164", "family_key", "dob"),
            block_on("dob", "family_key", "given_initial", "postal_code"),
        ],
        recall=0.8,
    )
    t1 = time.time()
    linker.training.estimate_u_using_random_sampling(
        max_pairs=cfg["splink"]["u_max_pairs"] if not sample else 5e6, seed=cfg["splink"]["u_seed"]
    )
    t2 = time.time()
    em_max = cfg["splink"]["em_max_pairs"]
    for br in [block_on("dob_key", "family_initial"), block_on("family_key", "given_initial"), block_on("phone_key")]:
        linker.training.estimate_parameters_using_expectation_maximisation(
            br, estimate_without_term_frequencies=True, max_pairs=em_max
        )
    t3 = time.time()
    linker.misc.save_model_to_json((out / "splink_model_raw.json").as_posix(), overwrite=True)
    model = clamp_model(json.loads((out / "splink_model_raw.json").read_text()))
    (out / "splink_model.json").write_text(json.dumps(model, indent=2))
    linker = Linker(sdf, model, log_level="WARNING")

    floor = cfg["thresholds"]["predict_floor"]
    pred = linker.inference.predict(threshold_match_probability=floor)
    t4 = time.time()
    gam = ", ".join(f"gamma_{c}" for c in LEVELS)
    con.execute(
        f"""COPY (SELECT record_id_l, record_id_r, system_l, system_r, match_probability, match_weight, {gam}
                  FROM {pred.physical_name})
            TO {q(out / 'match_pairs.parquet')} (FORMAT parquet, COMPRESSION zstd)"""
    )
    stats = {
        "input_records": n,
        "pairs_kept": con.execute(f"SELECT count(*) FROM {pred.physical_name}").fetchone()[0],
        "prior": linker._settings_obj._probability_two_random_records_match,
        "sec_prior": round(t1 - t0, 1),
        "sec_u": round(t2 - t1, 1),
        "sec_em": round(t3 - t2, 1),
        "sec_predict": round(t4 - t3, 1),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "splink_run.json").write_text(json.dumps(stats, indent=2, default=str))
    if verbose:
        print(f"  splink: {stats}", flush=True)
    con.close()
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    run(ap.parse_args().sample)
