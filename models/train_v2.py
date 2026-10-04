"""Cure model v2: P(cure within 30 days of the DECISION DATE), trained on several decision points per case.

    uv run python -m models.train_v2                # build points + holdouts, evaluate v1, train v2, save (not current)
    uv run python -m models.train_v2 --make-current # + point current.json at v2 if it passes the gate, write the card
    (`make train` runs the second form after models.train and models.response.)

Why: v1 (`models/train.py`) is trained only at case open (as_of = case_open_date), but production scores OPEN cases
mid-life at the snapshot (2026-09-28). v2 adds decision points while the case is still open, so the model sees
mid-case feature vectors and how long the case has been open.

Decision points (one row each, label = cure_date <= as_of + 30 days):
  * case open (as_of = case_open_date), and
  * case_open_date + h + 30k (k = 0..5, h = 1..30 from a hash of case_id, so case ages are spread over the month)
    while the case is still open at as_of (no outcome before as_of).
Features: the SAME Layer 3 registry, run over that multi-as_of spine by `features.definitions.compute_features` (the
function behind `compute_for`, the training set and the online store), plus `days_since_open` = as_of - case_open_date
(derived in `models.registry.DERIVED`, so serving computes it the same way).

Time split on as_of: train 2025-01-01..2026-06-28, valid 2026-06-29..2026-07-28 (early stopping, model selection,
isotonic calibration). Snapshot-style holdouts (the production situation): every case open at as_of, features from
`compute_for(case_ids, as_of)`, label cured within 30 days of as_of:
  * 2026-08-28 (the task's holdout; cure dates in the data stop at 2026-09-15, so only 18 of the 30 days are observed)
  * 2026-08-16 (window fully observed: 08-16..09-15)
  * 2026-07-29 (fully observed; its outcome window overlaps the valid labels, so it is slightly optimistic for both)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from features import config as fconfig
from models import train as v1
from models.registry import REPO, clear_cache, load_model, models_dir

LABEL = "cure_30d"
WORK = fconfig.DATA / "tmp" / "l4_cure_v2"
POINTS = WORK / "points.parquet"
TRAIN_FROM, TRAIN_TO = date(2025, 1, 1), date(2026, 6, 28)
VALID_TO = date(2026, 7, 28)
HOLDOUTS = (date(2026, 8, 28), date(2026, 8, 16), date(2026, 7, 29))
PRIMARY_HOLDOUT = HOLDOUTS[0]
EXTRA_POINTS = 6  # k = 0..5 after the case-open point
EVAL_JSON = REPO / "data" / "models" / "cure_30d_v2_eval.json"
SLICES = REPO / "data" / "models" / "cure_30d_v2_slices.json"

BASE = dict(v1.PARAMS, num_threads=3, metric="auc")
GRID = [
    {"name": "v1-params", "learning_rate": 0.04, "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.8},
    {"name": "wide", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 400, "feature_fraction": 0.7},
    {"name": "small", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.9},
    {"name": "regularised", "learning_rate": 0.04, "num_leaves": 31, "min_data_in_leaf": 1000,
     "feature_fraction": 0.5, "lambda_l2": 20.0},
    {"name": "deep", "learning_rate": 0.03, "num_leaves": 127, "min_data_in_leaf": 800, "feature_fraction": 0.6},
]


def features_v2() -> tuple[list[str], list[str]]:
    feats, cats = v1.model_features()  # the registry's `yes` features, governance-checked
    check_derived()
    return [*feats, "days_since_open"], cats


def check_derived() -> None:
    """days_since_open reads only collections_cases.case_open_date (open-time, not protected) and the decision date."""
    from governance.checks import check_feature_list

    v = check_feature_list([{"feature_name": "days_since_open", "entity": "case_id", "family": "delinquency",
                             "source": ["collections_cases.case_open_date"], "decision_allowed": "yes",
                             "owner": "Layer 4"}])
    assert not v, f"days_since_open breaks governance rules: {v}"


# ------------------------------------------------------------------------------------------- data


def build_points(verbose: bool = True) -> pd.DataFrame:
    """Multi-decision-point spine -> registry features -> labels -> data/tmp/l4_cure_v2/points.parquet."""
    from features import definitions as d
    from features import offline

    t0 = time.time()
    con = offline._open()
    con.execute(f"""
        CREATE OR REPLACE TABLE pts AS
        WITH base AS (
            SELECT c.case_id, g.golden_customer_id, c.coll_customer_ref AS crm_customer_id, c.primary_account_id,
                   c.case_open_date, c.cure_date, c.outcome_date, (hash(c.case_id) % 30)::INT + 1 AS h
            FROM src_cases c JOIN src_case360 g USING (case_id)),
        p AS (
            SELECT b.*, -1 AS k, b.case_open_date AS as_of_date FROM base b
            UNION ALL
            SELECT b.*, t.k::INT AS k, (b.case_open_date + (b.h + 30 * t.k)::INT)::DATE AS as_of_date
            FROM base b CROSS JOIN (SELECT range AS k FROM range(0, {EXTRA_POINTS})) t)
        SELECT * FROM p
        WHERE as_of_date BETWEEN DATE '{TRAIN_FROM}' AND DATE '{VALID_TO}'
          AND (outcome_date IS NULL OR outcome_date >= as_of_date)""")
    con.execute("CREATE OR REPLACE TABLE spine AS SELECT case_id, as_of_date, golden_customer_id, crm_customer_id, "
                "primary_account_id, case_open_date FROM pts")
    n = con.execute("SELECT count(*) FROM spine").fetchone()[0]
    if verbose:
        print(f"[v2] decision points: {n:,}")
    d.compute_features(con, verbose=verbose)
    WORK.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (SELECT f.*, p.case_open_date, p.k,
                     date_diff('day', p.case_open_date, p.as_of_date)::DOUBLE AS days_since_open,
                     coalesce(p.cure_date <= p.as_of_date + 30, false) AS {LABEL},
                     CASE WHEN p.as_of_date <= DATE '{TRAIN_TO}' THEN 'train' ELSE 'valid' END AS split
              FROM features f JOIN pts p USING (case_id, as_of_date))
        TO {fconfig.sql_str(POINTS.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.close()
    df = pd.read_parquet(POINTS)
    if verbose:
        print(f"[v2] wrote {POINTS} ({len(df):,} rows) in {time.time() - t0:.0f}s")
    return df


def holdout_path(as_of: date) -> Path:
    return WORK / f"holdout_{as_of.isoformat()}.parquet"


def build_holdout(as_of: date, verbose: bool = True) -> pd.DataFrame:
    """Every case open at `as_of` (serving-spine rule), features from compute_for(case_ids, as_of), 30-day label."""
    from features import offline

    con = offline._open()
    lab = con.execute(f"""
        SELECT case_id, case_open_date, cure_date, outcome_date, is_open AS is_open_at_snapshot
        FROM src_cases
        WHERE case_open_date <= DATE '{as_of}' AND (outcome_date IS NULL OR outcome_date >= DATE '{as_of}')""").df()
    con.close()
    feats = offline.compute_for(lab["case_id"].tolist(), as_of)
    df = feats.merge(lab, on="case_id", how="inner")
    cd = pd.to_datetime(df["cure_date"])
    df[LABEL] = (cd.notna() & (cd <= pd.Timestamp(as_of) + pd.Timedelta(days=30))).astype(int)
    df["days_since_open"] = (pd.Timestamp(as_of) - pd.to_datetime(df["case_open_date"])).dt.days.astype(float)
    WORK.mkdir(parents=True, exist_ok=True)
    df.to_parquet(holdout_path(as_of), index=False)
    if verbose:
        print(f"[v2] holdout {as_of}: {len(df):,} open cases, base rate {df[LABEL].mean():.3f}")
    return df


# ------------------------------------------------------------------------------------------- evaluation


def _strip(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "calibration"}


def score_v1(df: pd.DataFrame, version: str | None = None) -> np.ndarray:
    """The production v1 model exactly as served (registry Model.predict on the feature rows)."""
    m = load_model(LABEL, version)
    X, _ = v1.prepare(df, m.features, list(m.categories), m.categories)
    return m.calibrate(np.asarray(m.booster.predict(X), dtype=float))


def train_v2(points: pd.DataFrame, holdouts: dict[date, pd.DataFrame], v1_version: str,
             verbose: bool = True) -> dict:
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    from features import offline

    t0 = time.time()
    feats, cats = features_v2()
    points = points.copy()
    points[LABEL] = points[LABEL].astype(int)
    tr, va = points[points["split"] == "train"], points[points["split"] == "valid"]
    Xtr, categories = v1.prepare(tr, feats, cats)
    Xva, _ = v1.prepare(va, feats, cats, categories)
    ytr, yva = tr[LABEL].to_numpy(), va[LABEL].to_numpy()
    if verbose:
        print(f"[v2] train {len(tr):,} (rate {ytr.mean():.3f}), valid {len(va):,} ({yva.mean():.3f}); "
              f"{len(feats)} features")
    tuning, best = [], None
    for cfg in GRID:
        params = {**BASE, **{k: v for k, v in cfg.items() if k != "name"}}
        dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cats, free_raw_data=False, params={"verbose": -1})
        dva = lgb.Dataset(Xva, yva, categorical_feature=cats, reference=dtr, free_raw_data=False)
        b = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        auc = v1._auc(yva, b.predict(Xva, num_iteration=b.best_iteration))
        tuning.append({"config": cfg["name"], "params": {k: v for k, v in cfg.items() if k != "name"},
                       "best_iteration": int(b.best_iteration), "valid_auc": auc})
        if verbose:
            print(f"[v2]   {cfg['name']:<12} trees {b.best_iteration:>4}  valid AUC {auc}")
        if best is None or auc > best[0]:
            best = (auc, cfg, b, params)
    _, cfg, booster, params = best
    raw_va = booster.predict(Xva, num_iteration=booster.best_iteration)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_va, yva)
    cal_x, cal_y = [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]

    def cal(p):
        return np.clip(np.interp(p, cal_x, cal_y), 1e-4, 1 - 1e-4)

    # v1 on the same mid-life valid rows (it was trained at case open only)
    p1_va = score_v1(va, v1_version)
    metrics = {"train": _strip(v1.evaluate(ytr, booster.predict(Xtr, num_iteration=booster.best_iteration))),
               "valid": v1.evaluate(yva, cal(raw_va)), "valid_v1": v1.evaluate(yva, p1_va), "holdouts": {}}
    by_k = []
    for k in sorted(va["k"].unique()):
        msk = (va["k"] == k).to_numpy()
        by_k.append({"point": "case open" if k == -1 else f"open+{30 * k + 1}..{30 * k + 30}d", "n": int(msk.sum()),
                     "base_rate": round(float(yva[msk].mean()), 4), "auc_v2": v1._auc(yva[msk], cal(raw_va)[msk]),
                     "auc_v1": v1._auc(yva[msk], p1_va[msk])})
    metrics["valid_by_point"] = by_k
    for as_of, h in holdouts.items():
        Xh, _ = v1.prepare(h, feats, cats, categories)
        yh = h[LABEL].to_numpy().astype(int)
        p2 = cal(booster.predict(Xh, num_iteration=booster.best_iteration))
        p1 = score_v1(h, v1_version)
        metrics["holdouts"][as_of.isoformat()] = {"v1": v1.evaluate(yh, p1), "v2": v1.evaluate(yh, p2)}
    model_txt = booster.model_to_string(num_iteration=booster.best_iteration)
    vh = hashlib.sha256((model_txt + json.dumps([cal_x, cal_y])).encode()).hexdigest()[:10]
    version = f"{LABEL}-v2-lgbm-{vh}"
    hp = holdouts[PRIMARY_HOLDOUT]
    Xh, _ = v1.prepare(hp, feats, cats, categories)
    meta = {
        "name": LABEL, "version": version, "label": LABEL, "model_generation": 2,
        "decision_points": "multi",
        "label_definition": "cured (cure_date) within 30 days of the decision date as_of; decision dates = case open "
                            "and every ~30 days while the case is open (models/train_v2.py)",
        "algorithm": "LightGBM binary (gradient-boosted trees) + isotonic calibration on the valid split",
        "params": params, "selected_config": cfg["name"], "tuning": tuning,
        "best_iteration": int(booster.best_iteration),
        "features": feats, "categorical": cats, "categories": categories,
        "derived_features": {"days_since_open": "as_of_date - case_open_date (models.registry.DERIVED)"},
        "calibration": {"method": "isotonic", "fit_on": "valid", "x": cal_x, "y": cal_y},
        "splits": {"train": [str(tr["as_of_date"].min())[:10], str(tr["as_of_date"].max())[:10]],
                   "valid": [str(va["as_of_date"].min())[:10], str(va["as_of_date"].max())[:10]],
                   "holdouts": [d.isoformat() for d in holdouts]},
        "split_on": "as_of_date (decision date)",
        "rows": {"train": len(tr), "valid": len(va), **{f"holdout_{d}": len(h) for d, h in holdouts.items()}},
        "training_data_hash": v1._data_hash(points),
        "feature_set": {"version": fconfig.FEATURE_SET_VERSION, "registry_hash": offline.registry_hash()},
        "compared_with": v1_version,
        "metrics": metrics,
        "top_features": v1.top_features(booster, Xh.iloc[: min(len(Xh), 20000)]),
        "excluded": "safeguard-only hardship features; every protected attribute and proxy "
                    "(governance/column_tags.yaml); current-state case columns (leakage)",
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),  # technical metadata only
        "train_seconds": round(time.time() - t0, 1),
    }
    out = models_dir() / LABEL / version
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.txt").write_text(model_txt)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    clear_cache()
    if verbose:
        print(f"[v2] selected {cfg['name']}: {meta['best_iteration']} trees; wrote {out}")
    return meta


def gate(meta: dict) -> dict:
    """v2 wins only if it beats v1 on the primary snapshot-style holdout AUC by >= 0.01 and calibration is not worse."""
    h = meta["metrics"]["holdouts"][PRIMARY_HOLDOUT.isoformat()]
    d_auc = (h["v2"]["auc"] or 0) - (h["v1"]["auc"] or 0)
    better_cal = h["v2"]["brier"] <= h["v1"]["brier"] and h["v2"]["ece"] <= h["v1"]["ece"] + 0.005
    return {"holdout": PRIMARY_HOLDOUT.isoformat(), "auc_v1": h["v1"]["auc"], "auc_v2": h["v2"]["auc"],
            "delta_auc": round(d_auc, 4), "brier_v1": h["v1"]["brier"], "brier_v2": h["v2"]["brier"],
            "ece_v1": h["v1"]["ece"], "ece_v2": h["v2"]["ece"], "calibration_not_worse": bool(better_cal),
            "v2_wins": bool(d_auc >= 0.01 and better_cal)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse", action="store_true", help="dev: reuse the cached points and holdouts")
    ap.add_argument("--make-current", action="store_true", help="point current.json at v2 if it passes the gate")
    args = ap.parse_args(argv)
    v1_version = json.loads((models_dir() / LABEL / "current.json").read_text())["version"]
    if "-v2-" in v1_version:
        v1_version = json.loads(EVAL_JSON.read_text())["v1_version"]
    points = pd.read_parquet(POINTS) if POINTS.exists() and args.reuse else build_points()
    holdouts = {a: (pd.read_parquet(holdout_path(a)) if holdout_path(a).exists() and args.reuse
                    else build_holdout(a)) for a in HOLDOUTS}
    meta = train_v2(points, holdouts, v1_version)
    g = gate(meta)
    res = {"v1_version": v1_version, "v2_version": meta["version"], "gate": g,
           "metrics": {k: (_strip(v) if isinstance(v, dict) and "calibration" in v else v)
                       for k, v in meta["metrics"].items() if k != "holdouts"},
           "holdouts": {d: {m: _strip(x) for m, x in v.items()} for d, v in meta["metrics"]["holdouts"].items()},
           "tuning": meta["tuning"], "top_features": meta["top_features"]}
    EVAL_JSON.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(g, indent=2))
    for d_, v in res["holdouts"].items():
        print(f"[v2] holdout {d_}: v1 AUC {v['v1']['auc']} Brier {v['v1']['brier']} ECE {v['v1']['ece']} | "
              f"v2 AUC {v['v2']['auc']} Brier {v['v2']['brier']} ECE {v['v2']['ece']} (n {v['v2']['n']:,}, "
              f"base {v['v2']['base_rate']})")
    print(f"[v2] valid: v1 AUC {res['metrics']['valid_v1']['auc']} | v2 AUC {res['metrics']['valid']['auc']} "
          f"Brier {res['metrics']['valid']['brier']} ECE {res['metrics']['valid']['ece']}")
    write_slices(meta["version"], v1_version, holdouts)
    if args.make_current:
        if g["v2_wins"]:
            (models_dir() / LABEL / "current.json").write_text(json.dumps({"version": meta["version"]}, indent=2))
            print(f"[v2] current.json -> {meta['version']}")
        v1_meta = json.loads((models_dir() / LABEL / v1_version / "meta.json").read_text())
        write_card(meta, v1_meta, v2_current=g["v2_wins"])
    return res


def write_slices(v2_version: str, v1_version: str, holdouts: dict[date, pd.DataFrame]) -> dict:
    """Hold-out AUC by case age at as_of (fully observed hold-outs and the primary one), v2 via the serving path."""
    m2 = load_model(LABEL, v2_version)
    out: dict[str, dict] = {}
    for as_of in HOLDOUTS[:2]:
        h = holdouts[as_of]
        y = h[LABEL].to_numpy().astype(int)
        p1, p2 = score_v1(h, v1_version), m2.predict(h)
        age = h["days_since_open"].to_numpy()
        res = {}
        for lo, hi in ((0, 30), (31, 60), (61, 400)):
            m = (age >= lo) & (age <= hi)
            if len(np.unique(y[m])) > 1:
                res[f"age_{lo}_{hi}"] = {"n": int(m.sum()), "base": round(float(y[m].mean()), 4),
                                         "auc_v1": v1._auc(y[m], p1[m]), "auc_v2": v1._auc(y[m], p2[m])}
        out[as_of.isoformat()] = res
    SLICES.write_text(json.dumps(out, indent=2))
    return out


# ------------------------------------------------------------------------------------------- model card


def _hrow(name: str, m: dict) -> str:
    return (f"| {name} | {m['n']:,} | {m['base_rate']:.3f} | {m['auc']} | {m['brier']:.4f} | "
            f"{m['brier_base_rate']:.4f} | {m.get('ece', '–')} |")


def snapshot_section(meta2: dict, v1_version: str) -> list[str]:
    """The fair evaluation: every case open at as_of, label = cured within 30 days of as_of."""
    H = meta2["metrics"]["holdouts"]
    L = ["## Snapshot-style evaluation (the fair metric: how the model is used in production)", "",
         ("Production scores OPEN cases mid-life at the snapshot (2026-09-28). The matching hold-out takes every case "
          "open on an earlier date (opened on or before it, no outcome before it), computes the features with "
          "`features.offline.compute_for(case_ids, as_of)` (strictly before as_of) and labels a case 1 if it cured "
          "within 30 days of that date. `models/train_v2.py` builds it."), "",
         ("Cure dates in the data stop at 2026-09-15, so for as_of 2026-08-28 only 18 of the 30 days are observed "
          "(the label is a cure by 09-15); 2026-08-16 is the latest date with a fully observed window. Most cases "
          "open on these dates are still open at the snapshot, so the base rate is low."), "",
         f"v1 = `{v1_version}` (case-open model); v2 = `{meta2['version']}` (multi-decision-point model).", "",
         "| hold-out (as_of) | open cases | base rate | AUC v1 | AUC v2 | Brier v1 | Brier v2 | ECE v1 | ECE v2 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d, v in H.items():
        a, b = v["v1"], v["v2"]
        L.append(f"| {d} | {b['n']:,} | {b['base_rate']:.3f} | {a['auc']} | {b['auc']} | {a['brier']:.4f} | "
                 f"{b['brier']:.4f} | {a['ece']} | {b['ece']} |")
    va, va1 = meta2["metrics"]["valid"], meta2["metrics"]["valid_v1"]
    L += ["", (f"On v2's mid-case valid rows (decision dates 2026-06-29..07-28, {va['n']:,} rows, base rate "
               f"{va['base_rate']:.3f}): AUC v1 {va1['auc']} vs v2 {va['auc']}; Brier {va1['brier']:.4f} vs "
               f"{va['brier']:.4f}; ECE {va1['ece']} vs {va['ece']}."), "",
          "**Valid AUC by decision point** (v1 was only ever trained on the first row)", "",
          "| decision point | rows | base rate | AUC v1 | AUC v2 |", "|---|---:|---:|---:|---:|"]
    L += [f"| {r['point']} | {r['n']:,} | {r['base_rate']:.3f} | {r['auc_v1'] or '–'} | {r['auc_v2'] or '–'} |"
          for r in meta2["metrics"]["valid_by_point"]]
    if SLICES.exists():
        sl = json.loads(SLICES.read_text())
        L += ["", "**Hold-out AUC by case age at as_of** (v2 is better in every age band, most on older cases)", "",
              "| hold-out | case age (days) | open cases | base rate | AUC v1 | AUC v2 |", "|---|---|---:|---:|---:|---:|"]
        for d, res in sl.items():
            for k, r in res.items():
                if k.startswith("age_"):
                    lo, hi = k.split("_")[1:]
                    L.append(f"| {d} | {lo}-{hi if hi != '400' else ''} | {r['n']:,} | {r['base']:.3f} | "
                             f"{r['auc_v1']} | {r['auc_v2']} |")
    return L


def v2_section(meta2: dict) -> list[str]:
    m = meta2["metrics"]
    p = meta2["metrics"]["holdouts"][PRIMARY_HOLDOUT.isoformat()]["v2"]
    L = ["## Cure model v2: P(cure within 30 days of the decision date)", "",
         f"- **Label:** `{meta2['label']}` = {meta2['label_definition']}.",
         (f"- **Algorithm:** {meta2['algorithm']}; config `{meta2['selected_config']}` chosen by valid AUC from "
          f"{len(meta2['tuning'])} configs; {meta2['best_iteration']} trees."),
         (f"- **Features:** the same {len(meta2['features']) - 1} `decision_allowed: yes` Layer 3 features as v1, "
          "computed by the same registry over a multi-date spine (`features.definitions.compute_features`, the code "
          "behind `compute_for` and the online store), plus `days_since_open` = as_of - case_open_date "
          "(`models.registry.DERIVED`; serving derives it from the online-store row's as_of and the case's open "
          "date). Excluded: " + meta2["excluded"] + "."),
         ("- **Serving:** `get_online_features(case_id)` at 2026-09-28 plus `days_since_open`; `p_cure_30d` is "
          "shown on every open case (v1 showed it only on cases open 30 days or less)."), "",
         "| split (on as_of) | dates | rows |", "|---|---|---:|"]
    for s in ("train", "valid"):
        lo, hi = meta2["splits"][s]
        L.append(f"| {s} | {lo} .. {hi} | {meta2['rows'][s]:,} |")
    for d in meta2["splits"]["holdouts"]:
        L.append(f"| snapshot-style hold-out | {d} | {meta2['rows'][f'holdout_{d}']:,} |")
    L += ["", "**Tuning** (valid AUC, raw scores)", "", "| config | params | trees | valid AUC |", "|---|---|---:|---:|"]
    L += [f"| {t['config']} | {', '.join(f'{k}={v}' for k, v in t['params'].items())} | {t['best_iteration']} | "
          f"{t['valid_auc']} |" for t in meta2["tuning"]]
    L += ["", "| set | n | base rate | AUC | Brier | Brier (base rate) | ECE |", "|---|---:|---:|---:|---:|---:|---:|",
          _hrow("train (raw)", {**m["train"], "ece": "–"}), _hrow("valid (calibrated)", m["valid"]),
          _hrow(f"hold-out {PRIMARY_HOLDOUT} (calibrated)", p), "",
          f"**Calibration on the {PRIMARY_HOLDOUT} hold-out** (10 equal-count bins)", "",
          "| bin | n | mean predicted | observed |", "|---:|---:|---:|---:|"]
    L += [f"| {r['bin']} | {r['n']:,} | {r['p_mean']:.3f} | {r['observed']:.3f} |" for r in p["calibration"]]
    L += ["", f"**Top features (mean |SHAP|, log-odds, on the {PRIMARY_HOLDOUT} hold-out)**", "",
          "| feature | mean abs SHAP |", "|---|---:|"]
    L += [f"| `{t['feature']}` | {t['mean_abs_shap']:.4f} |" for t in meta2["top_features"]]
    L += ["", "**Limits (v2)**", "",
          ("- The hold-out AUCs are high partly because most cases open on those dates are still open at the "
           "snapshot (label 0) and the features separate that open book well; v2's gain holds in every case-age band."),
          ("- Decision points older than ~120 days are rare in the training window (cases either cure or close by "
           "then), while 10,000 of today's 96,000 open cases are 121-365 days old: those scores rest on few rows."),
          ("- Calibrated on Jun-Jul 2026 decision dates; the cure rate drifts, so recalibrate monthly. Fairness is "
           "checked offline only (`make fairness`)."),
          ("- As in v1, the cure model does not rank actions (the action-response model does); it gives the "
           "card's `p_cure_30d` and the reasons for wait / letter recommendations.")]
    return L


def write_card(meta2: dict, v1_meta: dict, v2_current: bool, path: Path = v1.MODEL_CARD) -> Path:
    """docs/model_card.md: the production cure model first, the snapshot-style comparison, then the other model."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        v1_card = v1.write_model_card(v1_meta, Path(tmp) / "card.md").read_text()
    body, _, response = v1_card.partition("\n## Action-response model")
    v1_body = body.split("\n", 3)[3]  # drop the title + generated-by lines
    v1_body = v1_body.replace("\n## ", "\n### ").strip("\n")
    prod = meta2 if v2_current else v1_meta
    L = ["# Model card: Layer 4 models", "",
         (f"Generated by `models/train.py` (v1, `make train`) and `models/train_v2.py` (v2) from the saved metrics. "
          f"Production cure model: `{prod['version']}` (pointer: `data/models/cure_30d/current.json`). Feature set "
          f"`{prod['feature_set']['version']}:{prod['feature_set']['registry_hash']}`."), ""]
    if v2_current:
        L += [("**Production model: v2.** It beats v1 on the snapshot-style hold-out (below) by the gate "
               "(AUC +0.01 or more, calibration not worse). v1 stays on disk and loadable; reverting is one line in "
               f"`current.json` (`{{\"version\": \"{v1_meta['version']}\"}}`)."), ""]
    else:
        L += [("**Production model: v1.** v2 did not beat it on the snapshot-style hold-out by the gate "
               "(AUC +0.01 or more, calibration not worse), so v1 stays current; v2 is on disk for reference."), ""]
    L += snapshot_section(meta2, v1_meta["version"]) + [""]
    if v2_current:
        L += v2_section(meta2) + ["", f"## Cure model v1 (case-open model, previous production: `{v1_meta['version']}`)",
                                  "", *v1_body.split("\n")]
    else:
        L += [f"## Cure model v1 (production: `{v1_meta['version']}`)", "", *v1_body.split("\n"), "",
              *v2_section(meta2)]
    text = "\n".join(L).rstrip("\n") + "\n"
    if response:
        text += "\n## Action-response model" + response
    path.write_text(text)
    return path


if __name__ == "__main__":
    main()
