"""Action-response model: P(the customer responds | action, case features) for each contact action.

    uv run python -m models.response              # -> data/models/contact_response/<version>/ (part of `make train`)

Why a second model: the randomised strategy cells (`collections_cases.test_cell`, `assignment_method='random'`)
show no measurable effect on cure (cure_30d 0.52-0.53 in every cell, the no-contact hold-out included), and
`strategy_code` is set by the case's final stage, so case-level outcomes cannot rank actions. Contacts can: every
outbound contact records what was tried and whether the customer responded on it.

Training rows: outbound call / SMS / email / push contacts in gold `contact_events` (letters record no response),
one per contact, sampled deterministically by (case_id, contact date).
- **Treatment** `action`: the NBA action the contact corresponds to: call before 17:00 local -> `call_daytime`,
  from 17:00 -> `call_evening`, SMS with a payment link -> `sms_payment_link`, SMS without -> `sms_reminder`,
  email -> `email_payment_link`, push -> `push_reminder`; plus `weekend`.
- **Features:** the Layer 3 decision features computed by the SAME registry at as_of = the contact date
  (`features.definitions.compute_features` over a spine of (case_id, contact date)), so serving reads the online
  store row of the case (as_of 2026-09-28) and nothing is re-implemented. Strictly point-in-time: a feature only
  sees events before the contact date.
- **Label** `responded`: a promise to pay was made or a payment was taken on the contact, or the payment link /
  app was used to pay after it.

This is an S-learner (one model, the action as a feature) on observational data: the incumbent chose channels by
rules, so effects are adjusted for the case features but not randomised. The scorer therefore uses it inside the
policy layer (guardrail, safeguard, monotone cap) and with a pressure friction, never on its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from models.registry import clear_cache, models_dir
from models.train import PARAMS, _data_hash, evaluate, model_features, prepare, top_features

NAME = "contact_response"
LABEL = "responded"
MODELLED_ACTIONS = ["call_daytime", "call_evening", "sms_payment_link", "sms_reminder", "email_payment_link",
                    "push_reminder"]
CONTEXT_FEATURES = ["action", "weekend"]
TRAIN_FROM = date(2025, 1, 1)
VALID_FROM = date(2026, 5, 1)
TEST_FROM = date(2026, 7, 1)
LAST_CONTACT = date(2026, 9, 20)  # link payments can land days after the message
DEFAULT_SAMPLE = 400_000

CONTACT_SQL = """
SELECT e.contact_id, e.case_id, e.contact_ts_utc::DATE AS contact_date,
       CASE WHEN e.channel = 'call' AND coalesce(e.contact_hour_local_corrected, 12) >= 17 THEN 'call_evening'
            WHEN e.channel = 'call' THEN 'call_daytime'
            WHEN e.channel = 'sms' AND e.payment_link_id IS NOT NULL THEN 'sms_payment_link'
            WHEN e.channel = 'sms' THEN 'sms_reminder'
            WHEN e.channel = 'email' THEN 'email_payment_link'
            WHEN e.channel = 'push' THEN 'push_reminder' END AS action,
       (dayofweek(e.contact_ts_local_corrected) IN (0, 6))::INT AS weekend,  -- customer-local (UTC -> customer_time_zone)
       (coalesce(e.ptp_made_flag, false) OR coalesce(e.payment_taken_flag, false)
        OR coalesce(e.link_payment_flag, false) OR coalesce(e.app_payment_after_contact_flag, false))::INT
           AS responded
FROM src_ce e
WHERE e.direction = 'outbound' AND e.channel IN ('call', 'sms', 'email', 'push') AND e.case_id IS NOT NULL
  AND e.contact_ts_utc::DATE BETWEEN DATE '{lo}' AND DATE '{hi}'
"""


def build_frame(sample: int = DEFAULT_SAMPLE, verbose: bool = True) -> pd.DataFrame:
    """Contacts + Layer 3 features at each contact date (same registry as the online store)."""
    from features import definitions as d
    from features import offline

    t0 = time.time()
    con = offline._open()
    con.execute("CREATE OR REPLACE TEMP TABLE contacts AS " + CONTACT_SQL.format(lo=TRAIN_FROM, hi=LAST_CONTACT))
    # deterministic sample of (case_id, contact date) decision points: stable hash order, no randomness
    con.execute(f"""CREATE OR REPLACE TEMP TABLE points AS
        SELECT DISTINCT case_id, contact_date FROM contacts
        ORDER BY hash(case_id || contact_date::VARCHAR) LIMIT {int(sample)}""")
    con.execute("""CREATE OR REPLACE TABLE spine AS
        SELECT c.case_id, p.contact_date AS as_of_date, g.golden_customer_id,
               c.coll_customer_ref AS crm_customer_id, c.primary_account_id, c.case_open_date
        FROM points p JOIN src_cases c USING (case_id) JOIN src_case360 g USING (case_id)""")
    n = con.execute("SELECT count(*) FROM spine").fetchone()[0]
    if verbose:
        print(f"[response] {n:,} decision points (case, contact date); computing Layer 3 features ...")
    d.compute_features(con)
    df = con.execute("""SELECT k.contact_id, k.action, k.weekend, k.responded, f.*
                        FROM contacts k JOIN features f ON f.case_id = k.case_id AND f.as_of_date = k.contact_date
                        ORDER BY k.contact_id""").df()
    con.close()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.date
    df["split"] = np.where(df["as_of_date"] < VALID_FROM, "train",
                           np.where(df["as_of_date"] < TEST_FROM, "valid", "test"))
    if verbose:
        print(f"[response] {len(df):,} contacts in {time.time() - t0:.0f}s; response rate {df[LABEL].mean():.3f}")
    return df


def train(sample: int = DEFAULT_SAMPLE, df: pd.DataFrame | None = None, make_current: bool = True,
          verbose: bool = True) -> dict:
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    from features import config as fconfig
    from features import offline

    t0 = time.time()
    base, cats = model_features()
    feats, cats = base + CONTEXT_FEATURES, cats + ["action"]
    if df is None:
        df = build_frame(sample, verbose)
    df = df.copy()
    df["case_open_date"] = df.get("as_of_date")
    tr, va, te = (df[df["split"] == s] for s in ("train", "valid", "test"))
    Xtr, categories = prepare(tr, feats, cats, {"action": MODELLED_ACTIONS})
    Xva, _ = prepare(va, feats, cats, categories)
    Xte, _ = prepare(te, feats, cats, categories)
    ytr, yva, yte = (x[LABEL].to_numpy().astype(int) for x in (tr, va, te))
    params = {**PARAMS, "min_data_in_leaf": 400}
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, categorical_feature=cats, reference=dtr, free_raw_data=False)
    booster = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["valid"],
                        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    raw_va, raw_te = (booster.predict(X, num_iteration=booster.best_iteration) for X in (Xva, Xte))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_va, yva)
    cal_x, cal_y = [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]
    pte = np.clip(np.interp(raw_te, cal_x, cal_y), 1e-4, 1 - 1e-4)

    by_action = []
    for a in MODELLED_ACTIONS:
        m = (te["action"] == a).to_numpy()
        if m.sum() == 0:
            continue
        ev = evaluate(yte[m], pte[m])
        by_action.append({"action": a, "n": ev["n"], "observed": ev["base_rate"],
                          "predicted": round(float(pte[m].mean()), 4), "auc": ev["auc"]})
    # counterfactual average: the same test cases under every action (what the scorer compares)
    cf = []
    sample_te = te.iloc[: min(len(te), 20000)]
    for a in MODELLED_ACTIONS:
        Xa, _ = prepare(sample_te.assign(action=a), feats, cats, categories)
        p = np.clip(np.interp(booster.predict(Xa, num_iteration=booster.best_iteration), cal_x, cal_y), 1e-4, 1)
        cf.append({"action": a, "mean_p_if_everyone": round(float(p.mean()), 4)})

    model_txt = booster.model_to_string(num_iteration=booster.best_iteration)
    version = f"{NAME}-lgbm-" + hashlib.sha256((model_txt + json.dumps([cal_x, cal_y])).encode()).hexdigest()[:10]
    out = models_dir() / NAME / version
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.txt").write_text(model_txt)
    meta = {
        "name": NAME, "version": version, "label": LABEL,
        "label_definition": "promise made or payment taken on the contact, or payment through its link / the app",
        "algorithm": "LightGBM binary S-learner (action as a feature) + isotonic calibration on valid",
        "params": params, "best_iteration": int(booster.best_iteration or booster.current_iteration()),
        "features": feats, "categorical": cats, "categories": categories,
        "actions": MODELLED_ACTIONS,
        "calibration": {"method": "isotonic", "fit_on": "valid", "x": cal_x, "y": cal_y},
        "splits": {"train": [str(TRAIN_FROM), str(VALID_FROM)], "valid": [str(VALID_FROM), str(TEST_FROM)],
                   "test": [str(TEST_FROM), str(LAST_CONTACT)]},
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "training_data_hash": _data_hash(df.rename(columns={LABEL: "cure_30d"}).assign(case_id=df["contact_id"])),
        "feature_set": {"version": fconfig.FEATURE_SET_VERSION, "registry_hash": offline.registry_hash()},
        "metrics": {"valid": evaluate(yva, np.clip(np.interp(raw_va, cal_x, cal_y), 1e-4, 1 - 1e-4)),
                    "test": evaluate(yte, pte), "test_by_action": by_action, "counterfactual_test": cf},
        "top_features": top_features(booster, Xte.iloc[: min(len(Xte), 20000)]),
        "sample": sample,
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if make_current:
        (models_dir() / NAME / "current.json").write_text(json.dumps({"version": version}, indent=2))
        from models.train import MODEL_CARD, current_meta, current_meta_version, write_model_card

        cure = current_meta("cure_30d")
        if cure and cure.get("model_generation") == 2:  # cure model v2 renders its own card (models/train_v2.py)
            from models import train_v2

            v1_meta = current_meta_version("cure_30d", cure.get("compared_with"))
            if v1_meta:
                train_v2.write_card(cure, v1_meta, v2_current=True)
        elif cure:
            write_model_card(cure, MODEL_CARD, response_meta=meta)
    clear_cache()
    if verbose:
        t = meta["metrics"]["test"]
        print(f"[response] {version}: {meta['best_iteration']} trees; test AUC {t['auc']} Brier {t['brier']} "
              f"(base {t['brier_base_rate']}) ECE {t['ece']}")
        for r in by_action:
            print(f"[response]   {r['action']:<20} n={r['n']:>7,} observed {r['observed']:.3f} "
                  f"predicted {r['predicted']:.3f} AUC {r['auc']}")
        print("[response]   if everyone got it: " + ", ".join(f"{r['action']} {r['mean_p_if_everyone']:.3f}"
                                                            for r in cf))
    return meta


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="decision points (case, contact date)")
    args = ap.parse_args(argv)
    return train(sample=args.sample)


if __name__ == "__main__":
    main()
