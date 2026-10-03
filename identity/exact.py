"""Step 2: deterministic (exact) links between party records, each tagged with a rule name.

Output: data/identity/exact_links.parquet
    record_id_l, record_id_r, rule, decision ('link' | 'steward' | 'relationship'), evidence

Rules
  coll_ref_crm            collections.coll_customer_ref is a CRM id copied at case open -> that CRM record
  coll_primary_account    case primary_account_id -> the card / loan / deposit ref that owns the account.
                          Verified against the CRM record of the case (DOB, surname or phone must agree);
                          unverified -> steward. Orphan refs (not in CRM, no PII) link on the account alone.
  national_id_hash        two CRM records with the same national_id_hash
  pad_deposit             loan pad_source_account (same-bank chequing) -> CIF of that deposit account
  autopay_deposit         card autopay_source_account -> CIF of that deposit account
                          Both PAD rules are verified (DOB / surname+initial / phone). An unverified PAD from a
                          joint account is a *relationship* (joint holder), not a merge; otherwise steward.
  (CIF)                   deposit_accounts / external / bureau_history share the 10-digit CIF and are merged
                          into one `core` party record in standardise.py (zero-stripped CIFs re-padded).

duplicate_of_crm_id is NOT an exact link: it is a feature in the Splink model (identity/splink_model.py).

Relationships (data/identity/relationships.parquet): joint_holder_ref that resolves to a known CIF, loan
co_borrower_ref that resolves to a known borrower ref, and unverified PADs from joint accounts.
"""

from __future__ import annotations

import time

from identity.config import connect, out_dir, q, raw

# Agreement test used to verify account-based links (l, r are party_records aliases)
AGREE = """(
    (l.dob IS NOT NULL AND r.dob IS NOT NULL AND (l.dob = r.dob OR (l.dob_key = r.dob_key)))
    OR (l.family_key = r.family_key AND l.given_initial = r.given_initial)
    OR (l.phone_key IS NOT NULL AND l.phone_key = r.phone_key)
)"""


def build(verbose: bool = True) -> dict:
    t0 = time.time()
    out = out_dir()
    con = connect()
    con.execute(f"CREATE VIEW pr AS SELECT * FROM read_parquet({q(out / 'party_records.parquet')})")
    con.execute(f"CREATE VIEW acct AS SELECT * FROM read_parquet({q(out / 'account_index.parquet')})")
    con.execute(
        f"""CREATE TABLE cases AS SELECT trim(coll_customer_ref) AS coll_ref, trim(primary_account_id) AS account_id,
            case_id FROM {raw('collections_cases.csv')} WHERE nullif(trim(coll_customer_ref), '') IS NOT NULL"""
    )
    con.execute(
        """
        CREATE TABLE links (record_id_l VARCHAR, record_id_r VARCHAR, rule VARCHAR, decision VARCHAR, evidence VARCHAR)
        """
    )

    # 1. collections ref -> CRM
    con.execute(
        """
        INSERT INTO links
        SELECT c.record_id, k.record_id, 'coll_ref_crm', 'link', 'coll_customer_ref = crm_customer_id'
        FROM pr c JOIN pr k ON k.system = 'crm' AND k.source_key = c.source_key
        WHERE c.system = 'collections'
        """
    )

    # 2. case primary account -> owning account ref (verified against the case's CRM record when there is one)
    con.execute(
        f"""
        INSERT INTO links
        WITH ca AS (
            SELECT DISTINCT 'collections:' || cs.coll_ref AS coll_rid, cs.coll_ref, a.system || ':' || a.source_key AS acct_rid,
                   first(cs.account_id) OVER (PARTITION BY cs.coll_ref, a.system, a.source_key) AS account_id
            FROM cases cs JOIN acct a ON a.account_id = cs.account_id
        )
        SELECT ca.coll_rid, ca.acct_rid,
               CASE WHEN l.record_id IS NULL THEN 'coll_primary_account_orphan' ELSE 'coll_primary_account' END,
               CASE WHEN l.record_id IS NULL OR {AGREE} THEN 'link' ELSE 'steward' END,
               'case primary_account_id ' || ca.account_id ||
               CASE WHEN l.record_id IS NULL THEN ' (case ref not in CRM)'
                    WHEN {AGREE} THEN ' (verified vs CRM)' ELSE ' (PII disagrees with CRM record)' END
        FROM ca
        JOIN pr r ON r.record_id = ca.acct_rid
        LEFT JOIN pr l ON l.system = 'crm' AND l.source_key = ca.coll_ref
        """
    )

    # 3. national_id_hash shared by CRM records (all members of a hash group link to its first member)
    con.execute(
        """
        INSERT INTO links
        WITH g AS (
            SELECT record_id, national_id_hash,
                   first(record_id ORDER BY first_seen_date, record_id) OVER (PARTITION BY national_id_hash) AS head
            FROM pr WHERE system = 'crm' AND national_id_hash IS NOT NULL
        )
        SELECT record_id, head, 'national_id_hash', 'link', 'same national_id_hash' FROM g WHERE record_id <> head
        """
    )

    # 4/5. PAD / autopay source account -> deposit holder's CIF
    con.execute(
        f"""
        INSERT INTO links
        WITH pads AS (
            SELECT DISTINCT a.system || ':' || a.source_key AS src_rid, a.linked_deposit_account AS dep_acct,
                   CASE a.system WHEN 'lending' THEN 'pad_deposit' ELSE 'autopay_deposit' END AS rule
            FROM acct a WHERE a.system IN ('lending', 'cards') AND a.linked_deposit_account IS NOT NULL
        ), j AS (
            SELECT p.*, 'core:' || d.source_key AS dep_rid, d.joint_account_flag
            FROM pads p JOIN acct d ON d.system = 'core' AND d.account_id = p.dep_acct
        )
        SELECT j.src_rid, j.dep_rid,
               CASE WHEN {AGREE} THEN j.rule WHEN j.joint_account_flag THEN j.rule || '_joint' ELSE j.rule END,
               CASE WHEN {AGREE} THEN 'link' WHEN j.joint_account_flag THEN 'relationship' ELSE 'steward' END,
               'pays from deposit account ' || j.dep_acct ||
               CASE WHEN {AGREE} THEN ' (holder verified)' WHEN j.joint_account_flag
                    THEN ' (joint account, holder differs: relationship)' ELSE ' (holder PII disagrees)' END
        FROM j JOIN pr l ON l.record_id = j.src_rid JOIN pr r ON r.record_id = j.dep_rid
        WHERE j.src_rid <> j.dep_rid
        """
    )

    # Relationships (never merges)
    con.execute(
        """
        CREATE TABLE rel AS
        SELECT DISTINCT 'core:' || a.source_key AS record_id_l, 'core:' || a.joint_holder_ref AS record_id_r,
               'joint_holder' AS relationship, 'deposit account ' || a.account_id AS evidence
        FROM acct a JOIN pr p ON p.record_id = 'core:' || a.joint_holder_ref
        WHERE a.system = 'core' AND a.joint_holder_ref IS NOT NULL AND a.joint_holder_ref <> a.source_key
        UNION ALL
        SELECT DISTINCT 'lending:' || a.source_key, 'lending:' || a.co_ref, 'co_borrower', 'loan ' || a.account_id
        FROM acct a JOIN pr p ON p.record_id = 'lending:' || a.co_ref
        WHERE a.system = 'lending' AND a.co_ref IS NOT NULL AND a.co_ref <> a.source_key
        UNION ALL
        SELECT record_id_l, record_id_r, 'joint_account_payer', evidence FROM links WHERE decision = 'relationship'
        """
    )
    # Collapse duplicates (same pair + rule from several accounts / cases)
    con.execute(
        f"""COPY (SELECT least(record_id_l, record_id_r) AS record_id_l, greatest(record_id_l, record_id_r) AS record_id_r,
                  rule, decision, min(evidence) AS evidence
                  FROM links WHERE decision <> 'relationship' GROUP BY ALL)
            TO {q(out / 'exact_links.parquet')} (FORMAT parquet)"""
    )
    con.execute(f"COPY rel TO {q(out / 'relationships.parquet')} (FORMAT parquet)")
    stats = {
        f"{r[0]}|{r[1]}": r[2]
        for r in con.execute(
            f"SELECT rule, decision, count(*) FROM read_parquet({q(out / 'exact_links.parquet')}) GROUP BY ALL ORDER BY 1"
        ).fetchall()
    }
    stats.update(
        {f"rel|{r[0]}": r[1] for r in con.execute("SELECT relationship, count(*) FROM rel GROUP BY 1").fetchall()}
    )
    stats["seconds"] = round(time.time() - t0, 1)
    if verbose:
        for k, v in stats.items():
            print(f"  {k}: {v}", flush=True)
    con.close()
    return stats


if __name__ == "__main__":
    build()
