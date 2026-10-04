"""Payroll employer match: does the employer paying the customer's salary match the employer declared in CRM?

    uv run python -m features.payroll      # -> data/features/payroll_employer_match.parquet

One row per (golden_customer_id, raw_description of a payroll credit): `matched` = the payroll descriptor
(truncated to 18 characters and abbreviated by the payer, e.g. 'RIVERSIDE PROP MGM PAY') and the declared CRM
employer_name agree after normalisation (DESCRIPTOR_NORM: trailing PAY / PAIE dropped, then identity `employer_norm`:
case, accents, punctuation, legal suffixes Inc./Ltd./Ltée/Corp, bracketed branch names). They agree when every
descriptor word abbreviates, in order, a word of the employer name, or else rapidfuzz token_set_ratio >= THRESHOLD.
Plus the declared pay_frequency. The employer name itself is NOT stored: features read only the flag (customers.employer_name is a
quasi-identifier, decision_allowed no; it is used for the comparison only).

The feature view `payroll_match` (features/definitions.py) joins payroll credits strictly before as_of to this table,
so the payer side is point in time; the declared employer / pay frequency are the CRM values at the snapshot (CRM
keeps no history of them). The DQ register entry for the same comparison on deposit accounts is in
dq/extended_checks.py and uses the same normaliser and threshold.
"""

from __future__ import annotations

import time

import pandas as pd

from features import config
from features.config import sql_str

THRESHOLD = 85
# payroll descriptor -> comparable name (needs load_macros); {c} = the descriptor column
DESCRIPTOR_NORM = "employer_norm(regexp_replace(upper({c}), '\\s+(PAY|PAIE|PAYROLL|SALAIRE|SAL|DEP|DD)$', ''))"
OUT = "payroll_employer_match.parquet"


def path():
    return config.FEATURES_DIR / OUT


def load_macros(con) -> None:
    """identity/standardise.py macros (employer_norm, ...) on `con`."""
    from identity.standardise import EMPLOYER_SUFFIXES, MACROS, STREET_STOPWORDS, _sql_list

    con.execute(MACROS.replace("__STREET_STOP__", _sql_list(STREET_STOPWORDS))
                .replace("__EMP_SUFFIX__", _sql_list(EMPLOYER_SUFFIXES)))


def _subseq(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


def abbreviation_match(a: str, b: str) -> bool:
    """Every word of the (truncated / abbreviated) payer name is, in order, an abbreviation of a word of the declared
    name: same first letter and its letters appear in order (ENG ~ ENGINEERING, MGMT ~ MANAGEMENT, SVCS ~ SERVICES,
    ACCOUNTIN ~ ACCOUNTING). Extra declared words (GROUP, branch) are allowed."""
    words = b.split()
    i = 0
    for w in a.split():
        while i < len(words) and not (words[i][0] == w[0] and _subseq(w, words[i])):
            i += 1
        if i == len(words):
            return False
        i += 1
    return bool(a.split())


def scores(a: list, b: list) -> list[float | None]:
    """100 for an abbreviation match, else rapidfuzz token_set_ratio of the normalised names; None when either side
    is missing (cached per distinct pair)."""
    from rapidfuzz import fuzz

    cache: dict[tuple[str, str], float] = {}
    out: list[float | None] = []
    for x, y in zip(a, b):
        if not isinstance(x, str) or not isinstance(y, str) or not x or not y:
            out.append(None)
            continue
        k = (x, y)
        if k not in cache:
            cache[k] = 100.0 if abbreviation_match(x, y) else float(fuzz.token_set_ratio(x, y))
        out.append(cache[k])
    return out


def build(verbose: bool = True) -> dict:
    t0 = time.time()
    con = config.connect()
    load_macros(con)
    src = lambda p: f"read_parquet({sql_str(p.as_posix())})"
    df = con.execute(f"""
        WITH p AS (
            SELECT DISTINCT x.golden_customer_id, t.raw_description
            FROM {src(config.SILVER / 'transactions.parquet')} t
            JOIN {src(config.IDENTITY / 'account_crosswalk.parquet')} x ON x.account_id = t.account_id
            WHERE t.txn_type = 'payroll' AND t.raw_description IS NOT NULL
        ), c AS (
            SELECT crm_customer_id, employer_name, pay_frequency
            FROM {src(config.SILVER / 'customers.parquet')}
            QUALIFY row_number() OVER (PARTITION BY crm_customer_id ORDER BY coalesce(is_deleted, false),
                                       last_profile_update_ts DESC NULLS LAST) = 1
        )
        SELECT p.golden_customer_id, p.raw_description, c.pay_frequency AS declared_pay_frequency,
               {DESCRIPTOR_NORM.format(c='p.raw_description')} AS a, employer_norm(c.employer_name) AS b
        FROM p
        LEFT JOIN {src(config.IDENTITY / 'golden_summary.parquet')} gs USING (golden_customer_id)
        LEFT JOIN c ON c.crm_customer_id = gs.primary_crm_customer_id""").df()
    df["score"] = scores(df["a"].tolist(), df["b"].tolist())
    df["matched"] = df["score"].map(lambda v: None if pd.isna(v) else bool(v >= THRESHOLD)).astype("boolean")
    out = df[["golden_customer_id", "raw_description", "declared_pay_frequency", "score", "matched"]]
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    con.register("_pm", out)
    con.execute(f"COPY (SELECT * FROM _pm) TO {sql_str(path().as_posix())} (FORMAT PARQUET)")
    con.close()
    res = {"rows": len(out), "comparable": int(out["matched"].notna().sum()), "matched": int(out["matched"].fillna(False).sum()),
           "threshold": THRESHOLD, "seconds": round(time.time() - t0, 1)}
    res["match_rate"] = round(res["matched"] / res["comparable"], 4) if res["comparable"] else None
    if verbose:
        print(f"[payroll] wrote {path()}: {res}")
    return res


if __name__ == "__main__":
    build()
