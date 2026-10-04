"""Offline fairness check (model risk only): `make fairness` -> docs/fairness_report.md, data/models/fairness.json.

Protected attributes never enter a decision (governance CI). This check is the one place they are read, by the
`model_risk` role through its secure view (`governance.views.role_connection`, aggregate only, groups smaller than
`min_group_size` = 10 suppressed), to test whether decisions differ across protected groups anyway (through proxies
the tags missed, or through the data).

For the 96,000 open cases in the nightly plan, per group of each attribute: recommended pressure (mean, share >= 3
"collection call or stronger"), call share, hardship-safeguard share, supervisor-approval share, and the same for
the incumbent's recommendation. Gaps: largest minus smallest group mean pressure, and the disparate-impact ratio
of the high-pressure share and of the contacted share (smallest / largest over groups of 100+; flagged for review when
< 0.8, the four-fifths rule, and the difference is significant at p < 0.01). Model
performance by group: P(cure 30d) AUC and calibration on the test split.

Fairlearn is not used (not installed; the metrics are a few group-bys).
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from api.schemas import AS_OF_DATE
from models.registry import REPO, load_model, models_dir

REPORT = REPO / "docs" / "fairness_report.md"
ATTRIBUTES = {
    "gender_code": "gender",
    "age_band": "age band (proxy)",
    "marital_status": "marital status",
    "citizenship_status": "citizenship",
    "household_band": "household size",
    "newcomer_program_flag": "newcomer",
    "accessibility_needs_flag": "accessibility needs",
    "vulnerability_flag": "vulnerability",
}
DI_THRESHOLD = 0.8
MIN_GROUP_FOR_RATIO = 100


def _protected(gids: list[str]) -> pd.DataFrame:
    """Protected attributes per golden customer, read through the model_risk secure view (survivor CRM record)."""
    from governance.views import role_connection, role_policy, qliteral

    k = int(role_policy("model_risk").get("min_group_size") or 10)
    con = role_connection("model_risk", {"customers": (REPO / "data" / "silver" / "customers.parquet").as_posix()})
    try:
        con.execute("CREATE TEMP TABLE _g(golden_customer_id VARCHAR)")
        con.executemany("INSERT INTO _g VALUES (?)", [(g,) for g in gids])
        c360 = (REPO / "data" / "gold" / "c360_customer.parquet").as_posix()
        df = con.execute(f"""
            SELECT g.golden_customer_id, c.gender_code, c.age_band, c.marital_status, c.citizenship_status,
                   CASE WHEN c.household_size IS NULL THEN NULL WHEN c.household_size >= 4 THEN '4+'
                        ELSE CAST(c.household_size AS VARCHAR) END AS household_band,
                   c.newcomer_program_flag, c.accessibility_needs_flag, c.vulnerability_flag
            FROM read_parquet({qliteral(c360)}) g JOIN customers c ON c.crm_customer_id = g.survivor_crm_customer_id
            WHERE g.golden_customer_id IN (SELECT golden_customer_id FROM _g)""").df()
    finally:
        con.close()
    df.attrs["min_group_size"] = k
    return df


def _group_table(df: pd.DataFrame, attr: str, k: int) -> list[dict]:
    rows = []
    key = df[attr].astype(object).where(df[attr].notna(), "(missing)").astype(str)
    for val, g in df.groupby(key):
        if len(g) < k:
            rows.append({"group": "(suppressed: < k)", "n": None})
            continue
        rows.append({
            "group": str(val), "n": len(g),
            "mean_pressure": round(float(g["pressure"].mean()), 3),
            "high_pressure_share": round(float((g["pressure"] >= 3).mean()), 4),
            "high_pressure_n": int((g["pressure"] >= 3).sum()),
            "contact_share": round(float((g["channel"] != "none").mean()), 4),
            "call_share": round(float((g["channel"] == "call").mean()), 4),
            "hardship_safeguard_share": round(float(g["hardship_safeguard"].fillna(False).astype(bool).mean()), 4),
            "supervisor_share": round(float((g["requires_approval"] == "supervisor").mean()), 4),
            "incumbent_mean_pressure": round(float(g["incumbent_pressure"].mean()), 3)
            if g["incumbent_pressure"].notna().any() else None,
            "incumbent_high_pressure_share": round(float((g["incumbent_pressure"] >= 3).mean()), 4),
        })
    return rows


def _two_prop_p(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided p-value of a two-proportion z-test."""
    from math import erf, sqrt

    p = (x1 + x2) / (n1 + n2)
    se = sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0.0
    if se == 0:
        return 1.0
    z = abs(x1 / n1 - x2 / n2) / se
    return 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))


def _gaps(rows: list[dict]) -> dict:
    """Gaps over groups with at least MIN_GROUP_FOR_RATIO cases (missing values excluded). A ratio is flagged only
    when it is below the four-fifths threshold AND the smallest vs largest share differ significantly (p < 0.01):
    high-pressure recommendations are ~1% of the book, so small groups give noisy ratios."""
    ok = [r for r in rows if r.get("n") and r["n"] >= MIN_GROUP_FOR_RATIO and r["group"] != "(missing)"]
    if len(ok) < 2:
        return {}

    def ratio(key: str) -> tuple[float | None, float | None]:
        vals = [(r[key], r["n"]) for r in ok if r.get(key) is not None]
        if not vals or max(v for v, _ in vals) <= 0:
            return None, None
        lo, hi = min(vals), max(vals)
        pv = _two_prop_p(round(lo[0] * lo[1]), lo[1], round(hi[0] * hi[1]), hi[1])
        return round(lo[0] / hi[0], 3), round(pv, 4)

    mp = [r["mean_pressure"] for r in ok]
    ip = [r["incumbent_mean_pressure"] for r in ok if r["incumbent_mean_pressure"] is not None]
    by_hp = sorted(ok, key=lambda r: r["high_pressure_share"])
    lo_g, hi_g = by_hp[0], by_hp[-1]
    hp, hp_p = ratio("high_pressure_share")
    ihp, ihp_p = ratio("incumbent_high_pressure_share")
    cs, cs_p = ratio("contact_share")
    out = {"groups_compared": len(ok), "pressure_gap": round(max(mp) - min(mp), 3),
           "incumbent_pressure_gap": round(max(ip) - min(ip), 3) if ip else None,
           "high_pressure_di_ratio": hp, "high_pressure_p": hp_p,
           "incumbent_high_pressure_di_ratio": ihp, "incumbent_high_pressure_p": ihp_p,
           "contact_share_di_ratio": cs, "contact_share_p": cs_p,
           "least_high_pressure": f"{lo_g['group']} ({lo_g['high_pressure_share']:.2%}, hardship safeguard "
                                  f"{lo_g['hardship_safeguard_share']:.0%})",
           "most_high_pressure": f"{hi_g['group']} ({hi_g['high_pressure_share']:.2%}, hardship safeguard "
                                 f"{hi_g['hardship_safeguard_share']:.0%})"}
    out["flag"] = any(r is not None and r < DI_THRESHOLD and p is not None and p < 0.01
                      for r, p in ((hp, hp_p), (cs, cs_p)))
    return out


def decision_parity(as_of: date = AS_OF_DATE) -> dict:
    from decisioning.plan import full_plan

    plan = full_plan(as_of)
    if plan is None:
        return {"available": False, "note": "run `make nba` first"}
    prot = _protected(sorted(plan["golden_customer_id"].dropna().unique()))
    k = prot.attrs.get("min_group_size", 10)
    df = plan.merge(prot, on="golden_customer_id", how="left")
    res = {"available": True, "cases": len(df), "min_group_size": k, "attributes": {}}
    for attr, label in ATTRIBUTES.items():
        rows = _group_table(df, attr, k)
        res["attributes"][attr] = {"label": label, "groups": rows, "gaps": _gaps(rows)}
    return res


def model_parity() -> dict:
    """P(cure 30d) AUC and calibration by group on the test split."""
    from sklearn.metrics import roc_auc_score

    from features.offline import load_training_set

    model = load_model("cure_30d")
    if model is None:
        return {"available": False}
    df = load_training_set(splits=["test"])
    df = df[df["cure_30d"].notna()]
    df["p"] = model.predict(df)
    prot = _protected(sorted(df["golden_customer_id"].dropna().unique()))
    k = prot.attrs.get("min_group_size", 10)
    df = df.merge(prot, on="golden_customer_id", how="left")
    out = {"available": True, "rows": len(df), "attributes": {}}
    for attr in ("gender_code", "age_band", "newcomer_program_flag", "vulnerability_flag"):
        rows = []
        for val, g in df.groupby(df[attr].astype(str), dropna=False):
            if len(g) < max(k, 50):
                continue
            y = g["cure_30d"].astype(int).to_numpy()
            rows.append({"group": val, "n": len(g),
                         "auc": round(float(roc_auc_score(y, g["p"])), 4) if len(np.unique(y)) > 1 else None,
                         "mean_predicted": round(float(g["p"].mean()), 4), "observed": round(float(y.mean()), 4)})
        out["attributes"][attr] = rows
    return out


def write_report(res: dict) -> None:
    d, m = res["decisions"], res["model"]
    L = ["# Fairness report (offline, model risk)", "",
         ("Generated by `models/fairness.py` (`make fairness`). Protected attributes are read only here, by the "
         "`model_risk` role through its secure view, in aggregate (groups under "
         f"{d.get('min_group_size', 10)} suppressed). They never enter a decision: the governance CI blocks them and "
         "their proxies from every feature list."), ""]
    if d.get("available"):
        L += [f"## Decisions on today's book ({d['cases']:,} open cases)", "",
              ("Pressure is the action's 0-5 scale (`api.schemas.ACTION_CATALOGUE`). A disparate-impact (DI) ratio "
               "is the smallest group's share over the largest, for high-pressure (>= 3) recommendations and for "
               f"any customer contact, over groups of {MIN_GROUP_FOR_RATIO}+ cases; p (in brackets) is a "
               "two-proportion test of those two groups. Flagged when a ratio is below "
               f"{DI_THRESHOLD} and p < 0.01. High-pressure recommendations are about 1% of today's book (most cases "
               "wait, are routed, or get a digital or supportive action), so those ratios rest on small counts."),
              "",
              ("| attribute | pressure gap (ours) | pressure gap (incumbent) | high-pressure DI (ours) | "
               "high-pressure DI (incumbent) | contacted DI (ours) | flag |"), "|---|---:|---:|---:|---:|---:|---|"]
        for a in d["attributes"].values():
            g = a["gaps"]
            if not g:
                continue
            L.append(f"| {a['label']} | {g['pressure_gap']} | {g['incumbent_pressure_gap']} | "
                     f"{g['high_pressure_di_ratio']} ({g['high_pressure_p']}) | "
                     f"{g['incumbent_high_pressure_di_ratio']} ({g['incumbent_high_pressure_p']}) | "
                     f"{g['contact_share_di_ratio']} ({g['contact_share_p']}) | {'review' if g['flag'] else 'ok'} |")
        flagged = [a for a in d["attributes"].values() if a["gaps"] and a["gaps"]["flag"]]
        if flagged:
            L += ["", "**Flagged for review:**", ""]
            L += [f"- {a['label']}: least high pressure {a['gaps']['least_high_pressure']}; most "
                  f"{a['gaps']['most_high_pressure']}." for a in flagged]
            L += ["", ("Read the direction: where the group with the least pressure is the one with more financial "
                       "hardship, the gap comes from the hardship safeguard (it can only lower pressure), not from "
                       "the model ranking. Model risk reviews each flag; none of these attributes or their proxies "
                       "is a model input.")]
        L += ["", ("Hardship-safeguard shares differ by design wherever financial hardship is more common in a group: "
              "the safeguard lowers pressure, it never raises it. Groups below:"), ""]
        for a in d["attributes"].values():
            L += [f"**{a['label']}**", "", ("| group | n | mean pressure | high-pressure share | call share | "
                  "hardship safeguard | incumbent mean pressure |"), "|---|---:|---:|---:|---:|---:|---:|"]
            for r in a["groups"]:
                if not r.get("n"):
                    L.append(f"| {r['group']} | | | | | | |")
                    continue
                L.append(f"| {r['group']} | {r['n']:,} | {r['mean_pressure']} | {r['high_pressure_share']:.1%} | "
                         f"{r['call_share']:.1%} | {r['hardship_safeguard_share']:.1%} | "
                         f"{r['incumbent_mean_pressure']} |")
            L.append("")
    if m.get("available"):
        L += ["## P(cure within 30 days) by group (test split)", "", ("| attribute | group | n | AUC | mean predicted | "
              "observed |"), "|---|---|---:|---:|---:|---:|"]
        for attr, rows in m["attributes"].items():
            L += [f"| {ATTRIBUTES.get(attr, attr)} | {r['group']} | {r['n']:,} | {r['auc']} | {r['mean_predicted']:.3f} | "
                  f"{r['observed']:.3f} |" for r in rows]
        L.append("")
    REPORT.write_text("\n".join(L))


def run(verbose: bool = True) -> dict:
    res = {"decisions": decision_parity(), "model": model_parity()}
    out = models_dir() / "fairness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    write_report(res)
    if verbose and res["decisions"].get("available"):
        for attr, a in res["decisions"]["attributes"].items():
            print(f"[fairness] {attr:<26} {a['gaps']}")
        print(f"[fairness] wrote {REPORT}")
    return res


def main(argv: list[str] | None = None) -> dict:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == "__main__":
    main()
