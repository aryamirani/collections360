# Layer 1: identity resolution (customer ID matching across the five systems)

Owner: Arya. Code: `identity/`. Outputs: `data/identity/` (gitignored). Status: **built and run on the full data** (see §5 for numbers).

## 1. What it does

It links every customer key in the five source systems to one `golden_customer_id`, with a match confidence, a rule name and a timestamp on every link. Matching is precision-first: a wrong merge means calling the wrong person about a debt.

| System | Key (`source_key`) | Records | Notes |
|---|---|---:|---|
| `crm` | `customers.crm_customer_id` | 1,020,000 | ~18.5k people have 2 CRM records |
| `cards` | `card_accounts.src_customer_ref` | 550,000 | best values over the ref's accounts (full name beats initial, unmasked phone beats `519555xxx42`) |
| `lending` | `loan_accounts.src_customer_ref` | 340,000 | `Given Surname` vs `SURNAME GIVEN` (all caps) |
| `core` | 10-digit CIF from `deposit_accounts.src_customer_ref` (lpad 10: 156,837 deposit rows had lost leading zeros), `external.bank_subject_ref` and `bureau_history.bank_subject_ref` | 1,000,000 | deposit, bureau and bureau history are merged per CIF |
| `collections` | `collections_cases.coll_customer_ref` (contact_history / promises_to_pay / agent_notes `crm_customer_id` are all within this set) | 288,426 | no PII. 10,361 refs are not in CRM. |

## 2. How to run

```bash
uv run python -m identity.run --sample 50000      # dev: ~50k CRM people (FSA sample), ~15 s after standardise
uv run python -m identity.run                     # full: see §5 for runtime
uv run python -m identity.run --skip-standardise  # reuse party_records / exact links already on disk
# single steps: python -m identity.{standardise|exact|splink_model|cluster|evaluate} [--sample N]
```

The thresholds and guards are in `identity/config.yaml`, and DuckDB is capped at 3 GB / 3 threads (temp files go in `data/tmp/identity`). A sample run writes to `data/identity/_sample_<N>/`, a full run to `data/identity/`.

## 3. Pipeline

1. **`standardise.py` → `party_records.parquet`** (one row per source key). It reads the raw CSV/Parquet files directly with all columns as text (it does not depend on bronze or silver).
   - **Names:** accents, case and punctuation are removed. The parser knows each system's layout: card `GIVEN SURNAME` / `SURNAME/GIVEN` / `I. SURNAME` (21-character emboss truncation), loan mixed case vs `SURNAME GIVEN`, deposit `SURNAME I I`, bureau `SURNAME, GIVEN MIDDLE`. The outputs are `given_key`, `given_initial`, `family_key` (letters only, so `O'Brien` = `OBRIEN` and `St-Laurent` = `STLAURENT`), Soundex(surname), and `given_variants`. `given_variants` comes from the nickname map in `nicknames.py` plus the first_name ↔ preferred_name pairs that CRM itself records (DAN→DANIEL, PEGGY→MARGARET, J-P→JEAN-PHILIPPE, ...).
   - **DOB:** parsed from every format (ISO, `YYYY/MM/DD`, `YYYYMMDD`, `DD-MM-YYYY`, `DD/MM` vs `MM/DD`, `Mon DD YYYY`). `dob_ambiguous` is set when a raw value like `07/01/1969` could be read either way. `dob_key` = year plus the sorted (month, day), so swapped dates block together.
   - **Phone:** E.164 via `phonenumbers` (CA) plus `phone_valid`. `phone_key` = area code + exchange + last 2 digits, so masked card phones (`519555xxx42`) can be compared.
   - **Other fields:** postal code `A1A 1A1` + FSA (bureau postal parsed from the address string), civic number + street name (unit-civic `2045-5326 Bay Ave` handled), email, and employer normalised (city in brackets and legal suffixes dropped). `national_id_hash` and `duplicate_of_crm_id` are carried through.
   - **`account_index.parquet`:** account_id → (system, source_key), plus the PAD/autopay deposit account, co-borrower and joint-holder references.
2. **`exact.py` → `exact_links.parquet`** (rule, decision, evidence) and `relationships.parquet`:
   - **`coll_ref_crm`:** a collections ref equals a CRM id.
   - **`national_id_hash`:** CRM records sharing a national_id_hash.
   - **`pad_deposit`:** loan `pad_source_account`, mapped to the CIF of that deposit account.
   - **`autopay_deposit`:** card `autopay_source_account`, mapped the same way.
   - **`coll_primary_account`:** the case's primary account, mapped to the card/loan/deposit ref that owns it. This link is verified against the case's CRM record. Orphan collections refs link on the account alone (`coll_primary_account_orphan`).
   - **Verification:** an account-based link (PAD, autopay, primary account) needs agreement on DOB (or a day/month swap), on surname + given initial, or on phone. If none agrees, the link goes to the steward. An unverified PAD from a joint account becomes a `joint_account_payer` *relationship*, not a merge.
   - **`duplicate_of_crm_id` is not a link.** It is a Splink feature.
   - **Relationships:** `joint_holder_ref` values that resolve to a known CIF (`joint_holder`), and `co_borrower_ref` values that resolve to a known borrower (`co_borrower`).
3. **`splink_model.py` → `match_pairs.parquet`** (Splink 5.0, DuckDB backend, `dedupe_only` over crm + cards + lending + core).
   - **Blocking:** `dob_key + surname initial` | `dob_key + given initial` | `phone_key` | `soundex(surname) + FSA` | `email` | `canonical given + surname + birth year`.
   - **Comparisons:**
     - surname: exact (TF-adjusted), JW ≥ 0.95, JW ≥ 0.88
     - given name: exact (TF), nickname, JW ≥ 0.90, initial-only agreement
     - DOB: exact, day/month swap, 1-character typo, same year
     - phone: E.164, mask-compatible key, secondary phone
     - postal: exact, FSA
     - street: number + name, number
     - email: exact, similar local part
     - employer: exact, JW ≥ 0.90
     - CRM duplicate pointer
   - **Training:** the prior comes from deterministic rules (recall 0.8). u is estimated by random sampling (2e7 pairs). m is estimated by EM on three blocking rules (`dob_key+surname initial`, `surname+given initial`, `phone_key`). After training, each level's weight is floored at −12 (`clamp_model`), so that one degenerate EM estimate cannot veto all the other evidence. The trained model is saved as `splink_model.json` (the raw version is `splink_model_raw.json`).
4. **`cluster.py`:**
   - **Edges:** exact links (p = 1.0) and Splink pairs with p ≥ 0.95, unless a guard fires. The guards are:
     - `given_name_conflict`: both given names are known and disagree (not nickname, JW < 0.90, initials differ). In practice these are relatives sharing surname, DOB/phone or address.
     - `dob_conflict`: the DOBs differ beyond a swap or typo.
     - `known_relationship`.
   - **Clusters:** connected components (scipy). If a cluster holds two CRM records with different `national_id_hash`, its probabilistic edges are dropped, sent to the steward (`national_id_conflict`), and the components are recomputed.
   - **Golden id:** `golden_customer_id = 'GC-' + md5(anchor record_id)[:12]`, where the anchor is the oldest record (`first_seen_date`, then CRM first). The id is stable while the anchor stays in the cluster.
5. **`evaluate.py` → `eval.json`:** see §5.

## 4. Outputs (`data/identity/`)

| File | Grain | Columns |
|---|---|---|
| `party_records.parquet` | source key | `record_id` (`system:source_key`), `system`, `source_key`, `source_tables`, `name_raw`, `given_name/key/initial`, `middle_initial`, `family_name/key/initial/sdx`, `given_variants`, `given_canon`, `pref_key`, `dob`, `dob_raw`, `dob_ambiguous`, `dob_key`, `dob_year`, `phone_raw`, `phone_e164`, `phone_key`, `phone_masked`, `phone_valid`, `phone2_e164`, `email`, `email_local`, `postal_code`, `fsa`, `postal_code2`, `street_number`, `street_key`, `city`, `province`, `employer_name/norm`, `national_id_hash`, `duplicate_of_crm_id`, `first_seen_date`, `last_snapshot_date`, `n_accounts`, `is_deleted` |
| `identity_crosswalk.parquet` | source key | **`golden_customer_id`, `system`, `source_key`**, `record_id`, `match_prob` (best auto-link edge into the cluster; exact = 1.0, singleton = 1.0), `rule` (`splink`, `coll_ref_crm`, `national_id_hash`, `pad_deposit`, `autopay_deposit`, `coll_primary_account[_orphan]`, `singleton`; null = anchor reached only by others), `is_anchor`, `linked_at` |
| `account_crosswalk.parquet` | account | `account_id`, `system`, `source_key`, `golden_customer_id` (card, loan and deposit accounts; joins `account_monthly_snapshot`, `transactions`, etc.) |
| `golden_summary.parquet` | golden id | `golden_customer_id`, `n_records`, `n_systems`, `systems`, `n_crm/core/cards/lending/collections`, `crm_customer_ids` (oldest first), `primary_crm_customer_id`, `min_match_confidence`, `national_id_conflict`, `anchor_record_id`, `n_open_steward_items` |
| `match_pairs.parquet` | scored pair (p ≥ 0.30) | `record_id_l/r`, `system_l/r`, `match_probability`, `match_weight`, `gamma_<field>` (levels: see `LEVELS` in `splink_model.py`; −1 = not comparable) |
| `steward_queue.parquet` | pair to review | `steward_item_id`, records, systems and golden ids on both sides, `match_probability`, `rule`, `reason` (`review_band`, `given_name_conflict`, `dob_conflict`, `national_id_conflict`, `unverified_<rule>`), `level_<field>` + `level_<field>_label`, deterministic **`what_differs`** text, side-by-side name/dob/phone/postal, `status`='open', `steward_decision`, `llm_note` (empty, for the optional LLM note) |
| `link_log.parquet` | every candidate edge | records, golden ids, `match_probability`, `rule`, `guard`, `evidence`, `decision` (`auto_link`, `steward:*`, `no_link`), `linked_at` |
| `exact_links.parquet`, `relationships.parquet`, `possible_relatives.parquet` | edges | exact rule links (`decision` link/steward), non-merge relationships (joint holder, co-borrower), likely relatives (blocked high-probability pairs) |
| `truth_clusters.parquet` | record | evaluation labels (`truth_id`). **Never use these as a feature.** |
| `eval.json`, `run_timings.json`, `splink_run.json`, `splink_model.json` | | metrics, timings, model |

**Joining to the CRM-keyed tables** (contact_history, promises_to_pay, agent_notes, model_scores, ...): use `crosswalk WHERE system = 'crm' AND source_key = crm_customer_id`. For account-keyed tables, use `account_crosswalk`. For bureau tables, use `system = 'core' AND source_key = lpad(bank_subject_ref, 10, '0')`.

## 5. Evaluation

**Ground truth found in the data** (`evaluate.build_truth`). It is held out from every matching step:
- `account_monthly_snapshot (account_id, crm_customer_id)` and `salary_credit_history (deposit_account_id, crm_customer_id)`. The *modal* CRM id per account is used, because single snapshots carry corrupted ids (e.g. `MEM-4403` for `MEM-4400`). This ties card, loan and deposit refs to CRM records.
- `national_id_hash` shared by two CRM records. Splink never sees it, so the Splink-only CRM-CRM numbers are held out. The final clusters do use it as an exact rule, so their `crm-crm` pair metrics are circular.
- The truth is itself a little noisy. Most of the residual "false positives" we inspected agree on name, DOB, phone and postal code, so measured precision is a lower bound.

**Full run, 3 Oct** (2,326,614 labelled records in the evaluation universe; collections excluded). Runtime: 424.5 s total (standardise 85.3s, exact 3.5s, splink 184.1s, cluster 58.1s, evaluate 93.6s).

**Gate:** auto-link precision at p ≥ 0.95 = **99.9610%** (target 99.5%): PASS. Splink blocking recall (true pairs scored at p ≥ 0.30): 99.7830%.

| threshold | final clusters P | R | F1 | clusters w/o primary-account bridge P | R | Splink alone P | R | Splink + guards P | R |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 99.9480% | 99.7030% | 99.8260% | 99.9510% | 99.6770% | 98.3530% | 99.7810% | 99.9430% | 99.7440% |
| 0.6 | 99.9500% | 99.7100% | 99.8300% | 99.9530% | 99.6850% | 98.3610% | 99.7800% | 99.9480% | 99.7430% |
| 0.7 | 99.9530% | 99.7170% | 99.8350% | 99.9560% | 99.6960% | 98.3650% | 99.7790% | 99.9500% | 99.7410% |
| 0.8 | 99.9600% | 99.7320% | 99.8460% | 99.9620% | 99.7150% | 98.3700% | 99.7760% | 99.9520% | 99.7380% |
| 0.9 | 99.9610% | 99.7370% | 99.8490% | 99.9630% | 99.7200% | 98.3750% | 99.7740% | 99.9540% | 99.7360% |
| 0.95 | 99.9610% | 99.7390% | 99.8500% | 99.9630% | 99.7230% | 98.3780% | 99.7730% | 99.9550% | 99.7350% |
| 0.98 | 99.9620% | 99.7450% | 99.8530% | 99.9640% | 99.7310% | 98.3860% | 99.7680% | 99.9570% | 99.7310% |
| 0.99 | 99.9620% | 99.7480% | 99.8550% | 99.9640% | 99.7340% | 98.3940% | 99.7650% | 99.9580% | 99.7280% |
| 0.995 | 99.9630% | 99.7470% | 99.8550% | 99.9660% | 99.7330% | 98.4030% | 99.7540% | 99.9580% | 99.7170% |
| 0.999 | 99.9630% | 99.7420% | 99.8530% | 99.9660% | 99.7250% | 98.5370% | 99.7270% | 99.9580% | 99.6910% |

Pairwise metrics. A pair is two records of the same person. Splink alone means pair scores only, with no exact links and no guards. Its low raw precision comes from relatives (same surname, DOB or phone, different given name), which the given-name guard blocks. A blocked pair whose given initials also differ becomes a `possible_relative` relationship (`possible_relatives.parquet`, ~42k pairs), not a steward item. A blocked pair with the same initial goes to the steward.

**Per system pair at the auto-link threshold (final clusters):**

| systems | precision | recall | predicted pairs | true pairs |
|---|---|---|---|---|
| cards-cards | 0.0000% | 0.0000% | 12 | 222 |
| cards-core | 99.9360% | 99.7120% | 203,854 | 204,311 |
| cards-crm | 99.9710% | 99.7890% | 496,777 | 497,684 |
| cards-lending | 99.9000% | 99.7000% | 131,475 | 131,739 |
| core-core | 0.0000% | 0.0000% | 8 | 236 |
| core-crm | 99.9900% | 99.8470% | 580,700 | 581,528 |
| core-lending | 99.9370% | 99.7840% | 168,578 | 168,836 |
| crm-crm | 99.8270% | 97.3590% | 18,539 | 19,009 |
| crm-lending | 99.9590% | 99.7910% | 308,607 | 309,129 |
| lending-lending | 0.0000% | 0.0000% | 2 | 99 |

`crm-crm` is circular, because national_id_hash is both an exact rule and a label. CRM-CRM recall (97.4%) is the weakest pair: national-ID-conflict splits and given-name guards send some true duplicates to the steward. The `cards-cards`, `core-core` and `lending-lending` rows (~550 "true" pairs, 0% found) are two refs in one system that the snapshot maps to the same CRM id. Most look like truth noise (a corrupted modal CRM id), and we deliberately do not merge them without PII evidence.

**Exact rules (precision vs truth, labelled links only):** `autopay_deposit|link` 99.9690% (n=36,015); `national_id_hash|link` 100.0000% (n=18,496); `pad_deposit|link` 99.9580% (n=98,955). `duplicate_of_crm_id` pointer precision vs national_id_hash: 1.0 (n=5,518).

**Clusters:** 3,198,426 records → **1,017,474 golden ids**. By number of systems: 1: 17,719, 2: 251,395, 3: 403,298, 4: 281,599, 5: 63,463. The largest cluster has 9 records. Of the 17,719 single-system golden ids, 16,975 are core CIFs, and 16,433 of those carry no name at all (bureau `no_hit` subjects with no deposit account), so they cannot be matched.

**Steward queue:** 6,103 pairs (given_name_conflict 2,357, national_id_conflict 1,405, dob_conflict 998, review_band 742, unverified_coll_primary_account 601).

## 6. Known gaps / next steps

- **Steward queue:** `llm_note` is empty. If wanted, fill it with an LLM "what differs" note from `what_differs` + side-by-side values (Haiku, batch). Steward decisions (`steward_decision`) are not yet fed back as labels.
- **Guards:** the `given_name_conflict` guard caught 44k high-probability pairs. 30,249 of them are labelled as different people and 51 as the same, and those 51 were all compound given names (`SURNAME MARY GRACE`), now parsed correctly. Pairs whose initials also differ are relationships (`possible_relative`), which is useful for third-party-disclosure checks. Only same-initial conflicts (2.4k) stay in the steward queue.
- **national_id conflicts:** when a cluster is split, all its probabilistic edges are dropped, including correct ones (a few per 50k). A finer split (min-cut on the lowest-probability edge) would keep them.
- **Cross-run stability:** golden ids are stable while the anchor (oldest record) stays in its cluster. There is no id-retirement / merge-history table yet, but `link_log` has every edge with a timestamp.
- **Survivorship and `gold.c360_customer`:** not built here. Join `identity_crosswalk` to silver, then pick the most recent verified value per field, and the most restrictive value for consents and protections.
- **Name parsing edge cases:** three-token loan/card names default to `given = first token` (`Mary Grace Andrada` → family `GRACE ANDRADA`). The surname JW and the other fields absorb this.
