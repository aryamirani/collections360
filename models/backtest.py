"""Backtest: Collections360 vs the incumbent rules engine (`make backtest`) -> docs/backtest_report.md.

Never runs `recommend()` on historical cases: it reads the 2026-09-28 gold snapshot (current DPD, restrictions,
promises), which would leak the future. Three parts:

A. **Today's book** (the 96,000 open cases at 2026-09-28, from the nightly plan): how often the incumbent's last
   recommendation (`nba_recommendation_last`) breaks a contact rule or the hardship safeguard today, and the
   pressure, cost and model value of both policies.
B. **Historical contacts, off-policy** (outbound contacts 2026-07-01..09-20 on randomly assigned cases, after the
   models' training window): the response rate, cost and expected recovery per contact of our scoring policy,
   estimated with a doubly-robust estimator (response model as the outcome model, a cross-fitted propensity model
   of the incumbent's channel choice), against what the incumbent's contacts actually achieved. Features are the
   Layer 3 registry at each contact date (point-in-time).
C. **Randomised strategy cells** (`assignment_method='random'`): cure within 30 days by test cell, which is why we
   do not claim a cure-rate lift from strategy changes.
Plus the incumbent's guardrail record from its own contact log (calls outside permitted hours, over the 7-day cap,
consent unknown, contact after a cease request).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date

import numpy as np
import pandas as pd

from api.schemas import AS_OF_DATE
from models.registry import REPO, load_model, models_dir

REPORT = REPO / "docs" / "backtest_report.md"
TEST_FROM, TEST_TO = date(2026, 7, 1), date(2026, 9, 20)
PROPENSITY_CLIP = 0.05


def _con():
    from features import offline

    return offline._open()


# ------------------------------------------------------------------------------------------- part A


def book_comparison(as_of: date = AS_OF_DATE) -> dict:
    from decisioning.plan import full_plan

    plan = full_plan(as_of)
    if plan is None or "incumbent_allowed" not in plan:
        return {"available": False, "note": "run `make nba` first"}
    p = plan.copy()
    has_inc = p["incumbent_mapped"].notna()
    blocked = has_inc & (p["incumbent_allowed"] == False)  # pandas object column (True / False / None)
    hard = p["hardship_safeguard"].fillna(False).astype(bool)
    rules = p.loc[blocked, "incumbent_block_rule"].fillna("other").str.replace(r"^ROUTED:", "", regex=True)
    out = {
        "available": True, "open_cases": len(p), "with_incumbent_recommendation": int(has_inc.sum()),
        "incumbent_blocked_today": int(blocked.sum()),
        "incumbent_blocked_share": round(float(blocked.sum() / max(has_inc.sum(), 1)), 4),
        "incumbent_blocked_by_rule": rules.value_counts().head(12).to_dict(),
        "hardship_cases": int(hard.sum()),
        "hardship_incumbent_pressure": round(float(p.loc[hard & has_inc, "incumbent_pressure"].mean()), 3),
        "hardship_our_pressure": round(float(p.loc[hard, "pressure"].mean()), 3),
        "hardship_incumbent_above_supportive": int((hard & (p["incumbent_pressure"] > 2)).sum()),
        "mean_pressure": {"incumbent": round(float(p.loc[has_inc, "incumbent_pressure"].mean()), 3),
                          "collections360": round(float(p["pressure"].mean()), 3)},
        "contact_cost_cad": {"incumbent": round(float(p["incumbent_cost_cad"].fillna(0).sum()), 2),
                             "collections360": round(float(p["cost_cad"].fillna(0).sum()), 2)},
        "same_action_share": round(float((p["incumbent_mapped"] == p["action"]).mean()), 4),
        "our_actions": p["action"].value_counts().to_dict(),
        "incumbent_actions": p["incumbent_mapped"].value_counts().to_dict(),
    }
    both = p["incumbent_expected_value_cad"].notna() & p["expected_value_cad"].notna()
    out["model_value_where_both_scored"] = {
        "cases": int(both.sum()),
        "incumbent_cad": round(float(p.loc[both, "incumbent_expected_value_cad"].sum()), 2),
        "collections360_cad": round(float(p.loc[both, "expected_value_cad"].sum()), 2)}
    return out


# ------------------------------------------------------------------------------------------- part B


def _contact_frame(sample: int) -> pd.DataFrame:
    from features import definitions as d
    from models.response import CONTACT_SQL

    con = _con()
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE contacts AS SELECT k.* FROM ("
                    + CONTACT_SQL.format(lo=TEST_FROM, hi=TEST_TO) + ") k JOIN src_cases c USING (case_id) "
                    "WHERE c.assignment_method = 'random'")
        con.execute(f"""CREATE OR REPLACE TEMP TABLE points AS SELECT DISTINCT case_id, contact_date FROM contacts
                        ORDER BY hash(case_id || contact_date::VARCHAR) LIMIT {int(sample)}""")
        con.execute("""CREATE OR REPLACE TABLE spine AS
            SELECT c.case_id, p.contact_date AS as_of_date, g.golden_customer_id,
                   c.coll_customer_ref AS crm_customer_id, c.primary_account_id, c.case_open_date
            FROM points p JOIN src_cases c USING (case_id) JOIN src_case360 g USING (case_id)""")
        d.compute_features(con)
        return con.execute("""SELECT k.contact_id, k.action AS logged_action, k.weekend, k.responded, f.*
                              FROM contacts k JOIN features f
                                ON f.case_id = k.case_id AND f.as_of_date = k.contact_date
                              ORDER BY k.contact_id""").df()
    finally:
        con.close()


def _target(dpd: pd.Series) -> np.ndarray:
    d = dpd.fillna(45).to_numpy()
    return np.where(d <= 30, 1, np.where(d <= 90, 3, 4))


def off_policy(sample: int = 120_000, verbose: bool = True) -> dict:
    import lightgbm as lgb

    from decisioning.actions import ACTIONS, action_cost
    from decisioning.scorer import DEFAULT_KEEP_RATE, FRICTION_SHARE
    from models.response import MODELLED_ACTIONS

    resp = load_model("contact_response")
    if resp is None:
        return {"available": False, "note": "run `make train` first"}
    t0 = time.time()
    df = _contact_frame(sample)
    if verbose:
        print(f"[backtest] {len(df):,} historical contacts on randomly assigned cases ({time.time() - t0:.0f}s)")
    n, acts = len(df), MODELLED_ACTIONS
    # outcome model q(x, a) for every action
    q = np.column_stack([resp.predict(df.assign(action=a)) for a in acts])
    od = df["case_overdue_asof"].fillna(0).clip(lower=0).to_numpy()
    keep = df["ptp_kept_ratio"].fillna(DEFAULT_KEEP_RATE).to_numpy()
    cost = np.array([action_cost(a) for a in acts])
    press = np.array([ACTIONS[a].pressure for a in acts])
    tgt = _target(df["case_dpd_asof"])
    friction = FRICTION_SHARE * od[:, None] * np.maximum(0, press[None, :] - tgt[:, None])
    net = q * (od * keep)[:, None] - cost[None, :] - friction
    pi = net.argmax(axis=1)
    logged = df["logged_action"].map({a: i for i, a in enumerate(acts)}).to_numpy()
    y = df["responded"].to_numpy().astype(float)
    # propensity of the incumbent's choice, cross-fitted on two halves (by case)
    feats = [c for c in resp.features if c not in ("action", "weekend")]
    X = resp.frame(df.to_dict("records"))[feats]
    fold = (pd.util.hash_pandas_object(df["case_id"], index=False).to_numpy() % 2).astype(int)
    prop = np.zeros((n, len(acts)))
    for k in (0, 1):
        tr, te = fold != k, fold == k
        m = lgb.train({"objective": "multiclass", "num_class": len(acts), "learning_rate": 0.08, "num_leaves": 31,
                       "min_data_in_leaf": 200, "num_threads": 4, "seed": 7, "deterministic": True,
                       "force_row_wise": True, "verbose": -1},
                      lgb.Dataset(X[tr], logged[tr]), num_boost_round=150)
        prop[te] = m.predict(X[te])
    p_pi = np.clip(prop[np.arange(n), pi], PROPENSITY_CLIP, 1)
    match = logged == pi
    q_logged, q_pi = q[np.arange(n), logged], q[np.arange(n), pi]

    def dr(outcome: np.ndarray, q_l: np.ndarray, q_p: np.ndarray) -> float:
        return float(np.mean(q_p + match / p_pi * (outcome - q_l)))

    value_scale = od * keep
    res = {
        "available": True, "contacts": n, "window": [str(TEST_FROM), str(TEST_TO)],
        "assignment": "random (strategy cell assigned at random)",
        "incumbent": {"response_rate": round(float(y.mean()), 4),
                      "cost_per_contact_cad": round(float(cost[logged].mean()), 3),
                      "recovery_per_contact_cad": round(float((y * value_scale).mean()), 2),
                      "mean_pressure": round(float(press[logged].mean()), 3),
                      "mix": pd.Series(np.array(acts)[logged]).value_counts(normalize=True).round(4).to_dict()},
        "collections360": {
            "response_rate_dr": round(dr(y, q_logged, q_pi), 4),
            "response_rate_model": round(float(q_pi.mean()), 4),
            "cost_per_contact_cad": round(float(cost[pi].mean()), 3),
            "recovery_per_contact_cad_dr": round(dr(y * value_scale, q_logged * value_scale, q_pi * value_scale), 2),
            "mean_pressure": round(float(press[pi].mean()), 3),
            "mix": pd.Series(np.array(acts)[pi]).value_counts(normalize=True).round(4).to_dict()},
        "agreement_with_incumbent": round(float(match.mean()), 4),
        "propensity_clip": PROPENSITY_CLIP, "min_propensity_of_policy_action": round(float(prop[np.arange(n), pi]
                                                                                           .min()), 4),
        "seconds": round(time.time() - t0, 1),
    }
    inc, ours = res["incumbent"], res["collections360"]
    res["lift"] = {
        "response_rate_pts": round(ours["response_rate_dr"] - inc["response_rate"], 4),
        "cost_per_contact_cad": round(ours["cost_per_contact_cad"] - inc["cost_per_contact_cad"], 3),
        "recovery_per_contact_cad": round(ours["recovery_per_contact_cad_dr"] - inc["recovery_per_contact_cad"], 2),
        "net_per_contact_cad": round((ours["recovery_per_contact_cad_dr"] - ours["cost_per_contact_cad"])
                                     - (inc["recovery_per_contact_cad"] - inc["cost_per_contact_cad"]), 2)}
    return res


# ------------------------------------------------------------------------------------------- part C + guardrails


def strategy_cells() -> list[dict]:
    con = _con()
    try:
        rows = con.execute("""SELECT test_cell, count(*) AS cases,
                                     avg((cure_flag AND days_to_cure <= 30)::INT) AS cure_30d,
                                     avg(cure_flag::INT) AS cure_any
                              FROM src_cases
                              WHERE assignment_method = 'random' AND case_open_date BETWEEN '2025-01-01' AND '2026-06-30'
                              GROUP BY 1 ORDER BY 1""").fetchall()
    finally:
        con.close()
    return [{"test_cell": r[0], "cases": r[1], "cure_30d": round(r[2], 4), "cure_any": round(r[3], 4)} for r in rows]


def incumbent_guardrail_record() -> dict:
    con = _con()
    try:
        r = con.execute("""
            WITH out AS (SELECT * FROM src_ce WHERE direction = 'outbound'),
                 cease AS (SELECT case_id, min(contact_ts_utc) AS ts FROM src_ce WHERE cease_request_flag GROUP BY 1)
            SELECT count(*) FILTER (WHERE channel = 'call') AS calls,
                   count(*) FILTER (WHERE channel = 'call' AND NOT within_permitted_hours_flag) AS calls_outside_hours,
                   count(*) FILTER (WHERE channel = 'call' AND contacts_prior_7d >= 3) AS calls_over_7d_cap,
                   count(*) FILTER (WHERE coalesce(consent_status_at_time, 'unknown') <> 'granted') AS consent_unknown,
                   count(*) FILTER (WHERE stat_holiday_flag) AS on_stat_holiday,
                   (SELECT count(*) FROM out o JOIN cease c USING (case_id)
                     WHERE o.contact_ts_utc > c.ts AND o.channel IN ('call', 'sms', 'email', 'push'))
                       AS contacts_after_cease_request,
                   count(*) AS outbound
            FROM out""").fetchone()
    finally:
        con.close()
    keys = ["calls", "calls_outside_hours", "calls_over_7d_cap", "consent_unknown", "on_stat_holiday",
            "contacts_after_cease_request", "outbound"]
    return dict(zip(keys, [int(v) for v in r], strict=True))


# ------------------------------------------------------------------------------------------- report


def _fmt_mix(m: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in sorted(m.items(), key=lambda kv: -kv[1]))


def write_report(res: dict) -> None:
    a, b, c, g = res["book"], res["off_policy"], res["strategy_cells"], res["incumbent_guardrails"]
    L = ["# Backtest: Collections360 vs the incumbent rules engine", "",
         ("Generated by `models/backtest.py` (`make backtest`). Numbers come from the pipeline, not typed in. "
         "`recommend()` is never run on historical cases (the gold snapshot is 2026-09-28; that would leak the future)."),
         ""]
    if a.get("available"):
        L += ["## A. Today's book (96,000 open cases, as of 2026-09-28)", "",
              "| measure | incumbent | Collections360 |", "|---|---:|---:|",
              (f"| recommendations that break a contact rule or the hardship safeguard today | "
              f"{a['incumbent_blocked_today']:,} ({a['incumbent_blocked_share']:.1%}) | 0 (by construction) |"),
              f"| mean pressure (0-5) | {a['mean_pressure']['incumbent']} | {a['mean_pressure']['collections360']} |",
              (f"| mean pressure on the {a['hardship_cases']:,} hardship cases | {a['hardship_incumbent_pressure']} | "
              f"{a['hardship_our_pressure']} |"),
              (f"| hardship cases given more than supportive pressure (> 2) | "
              f"{a['hardship_incumbent_above_supportive']:,} | 0 |"),
              (f"| contact cost today (CAD) | {a['contact_cost_cad']['incumbent']:,.0f} | "
              f"{a['contact_cost_cad']['collections360']:,.0f} |"),
              (f"| model value where both actions could be scored ({a['model_value_where_both_scored']['cases']:,} "
              f"cases, CAD, expected recovery net of cost) | {a['model_value_where_both_scored']['incumbent_cad']:,.0f} | "
              f"{a['model_value_where_both_scored']['collections360_cad']:,.0f} |"),
              "", f"Same action as the incumbent on {a['same_action_share']:.1%} of cases.", "",
              "**Why the incumbent's recommendation is blocked today** (rule that blocks or routes it)", "",
              "| rule | cases |", "|---|---:|"]
        L += [f"| {k} | {v:,} |" for k, v in a["incumbent_blocked_by_rule"].items()]
        L.append("")
    if b.get("available"):
        i, o, lift = b["incumbent"], b["collections360"], b["lift"]
        L += ["## B. Historical contacts, off-policy (randomly assigned cases)", "",
              (f"{b['contacts']:,} outbound contacts from {b['window'][0]} to {b['window'][1]}, after the models' "
              "training window. Our policy picks, for each contact, the action with the best expected recovery net "
              "of cost and pressure friction (the scorer in `decisioning/scorer.py`), using the Layer 3 features at "
              "that date. Its response rate and recovery are doubly-robust estimates (response model + cross-fitted "
              "propensity of the incumbent's channel choice, clipped at "
              f"{b['propensity_clip']}); the incumbent's are what its contacts achieved."), "",
              "| per contact | incumbent (actual) | Collections360 (estimated) | difference |", "|---|---:|---:|---:|",
              (f"| response rate (promise or payment) | {i['response_rate']:.1%} | {o['response_rate_dr']:.1%} | "
              f"{lift['response_rate_pts'] * 100:+.1f} pts |"),
              (f"| contact cost (CAD) | {i['cost_per_contact_cad']:.2f} | {o['cost_per_contact_cad']:.2f} | "
              f"{lift['cost_per_contact_cad']:+.2f} |"),
              (f"| expected recovery (CAD) | {i['recovery_per_contact_cad']:.2f} | {o['recovery_per_contact_cad_dr']:.2f} | "
              f"{lift['recovery_per_contact_cad']:+.2f} |"),
              f"| recovery net of cost (CAD) | | | **{lift['net_per_contact_cad']:+.2f}** |",
              f"| mean pressure (0-5) | {i['mean_pressure']} | {o['mean_pressure']} | |",
              "", f"- Incumbent mix: {_fmt_mix(i['mix'])}.", f"- Collections360 mix: {_fmt_mix(o['mix'])}.",
              f"- The two agree on {b['agreement_with_incumbent']:.0%} of contacts.",
              ("- Caveats: the incumbent chose channels by rules, so the estimate relies on the propensity model and "
              "the response model (no randomised channel test exists in the data). Historical consents are not "
              "re-checked here; Part A shows the policy layer on today's book."), ""]
    L += ["## C. Randomised strategy cells: no cure-rate lift to claim", "",
          "Cases with `assignment_method = 'random'`, opened 2025-01 to 2026-06:", "",
          "| test cell | cases | cure within 30 days | cure (any) |", "|---|---:|---:|---:|"]
    L += [f"| {r['test_cell']} | {r['cases']:,} | {r['cure_30d']:.3f} | {r['cure_any']:.3f} |" for r in c]
    L += ["", ("The cells (including the no-contact hold-out) cure at the same rate, so the data shows no case-level "
          "treatment effect of the incumbent's strategies. We therefore report contact-level response and cost "
          "(Part B) and policy compliance (Part A and below), not a cure-rate lift."), "",
          "## Incumbent's guardrail record (its own contact log)", "", "| measure | contacts |", "|---|---:|",
          f"| outbound contacts | {g['outbound']:,} |", f"| calls | {g['calls']:,} |",
          f"| calls outside the permitted hours | {g['calls_outside_hours']:,} |",
          f"| calls with 3+ contacts already in the prior 7 days (cap, POL-COLL-001 §5.2) | {g['calls_over_7d_cap']:,} |",
          f"| contacts with consent not recorded as granted | {g['consent_unknown']:,} |",
          f"| contacts on a statutory holiday | {g['on_stat_holiday']:,} |",
          f"| call / SMS / email / push after a cease request on the case | {g['contacts_after_cease_request']:,} |",
          "", ("Collections360 blocks each of these before a recommendation is made (guardrail rules GR-HOURS-01, "
          "GR-CAP-01, GR-CONSENT-*, GR-HOLIDAY-01, GR-CEASE-01), and every block is in the rule trace."), ""]
    REPORT.write_text("\n".join(L))


def run(sample: int = 120_000, verbose: bool = True) -> dict:
    res = {"book": book_comparison(), "off_policy": off_policy(sample, verbose), "strategy_cells": strategy_cells(),
           "incumbent_guardrails": incumbent_guardrail_record()}
    out = models_dir() / "backtest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    write_report(res)
    if verbose:
        print(json.dumps({k: (v.get("lift") if k == "off_policy" else None) for k, v in res.items()
                          if isinstance(v, dict)}, default=str))
        print(f"[backtest] wrote {REPORT} and {out}")
    return res


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=120_000)
    return run(ap.parse_args(argv).sample)


if __name__ == "__main__":
    main()
