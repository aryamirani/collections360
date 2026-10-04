"""Train the Layer 4 models on Layer 3's point-in-time training set (`make train`).

    uv run python -m models.train                 # P(cure within 30 days) -> data/models/cure_30d/<version>/
    uv run python -m models.train --sample 20000  # quick dev run (does not become `current`)

Model: LightGBM binary classifier for `cure_30d` (cured within 30 days of case open) on the 101 `yes` decision
features of `features.definitions.decision_features()`. Safeguard-only (hardship) features and every protected
attribute or proxy are excluded: the feature list is checked against the registry and governance tags before
training, and a test re-checks the saved model.

Time split (Layer 3 splits on case_open_date): fit on `train` (2025-01..2026-04), early stopping and isotonic
calibration on `valid` (2026-05..06), report on `test` (2026-07..08-28). `pre_window` (thin history) and `immature`
(label not observable yet) are left out.

Outputs: model.txt + meta.json (features, categories, calibration thresholds, metrics, data hash), current.json, and
the model card `docs/model_card.md` rendered from the same metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models.registry import REPO, clear_cache, models_dir

LABEL = "cure_30d"
SEED = 20261004
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "cat_smooth": 20,
    "max_cat_to_onehot": 8,
    "num_threads": 4,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
MODEL_CARD = REPO / "docs" / "model_card.md"


# ------------------------------------------------------------------------------------------- feature checks


def model_features() -> tuple[list[str], list[str]]:
    """(features, categorical) the model may use: `yes` decision features only, governance-checked."""
    from features import definitions as d

    feats = d.decision_features()
    safeguard = set(d.decision_features(include_safeguard=True)) - set(feats)
    assert not safeguard & set(feats), "safeguard-only features must never rank actions"
    check_governance(feats)
    cats = [c for c in d.categorical_features() if c in feats]
    return feats, cats


def check_governance(feats: list[str]) -> None:
    """Every model feature is a registered `yes` feature, none reads a protected / proxy column (by name or by
    source), and none is named like one. Raises AssertionError otherwise."""
    from features import definitions as d
    from governance.checks import check_feature_list

    spec = {f.name: (v, f) for v, f in d.all_features()}
    entries = []
    for name in feats:
        assert name in spec, f"{name} is not a registered feature"
        v, f = spec[name]
        assert f.decision_allowed == "yes", f"{name} is {f.decision_allowed}, not a decision feature"
        entries.append({"feature_name": name, "entity": v.entity, "family": v.family, "source": list(f.source),
                        "decision_allowed": f.decision_allowed, "owner": v.owner,
                        "comparison_only": list(f.comparison_only)})
    violations = check_feature_list(entries)
    assert not violations, "model features break governance rules:\n" + "\n".join(map(str, violations))


# ------------------------------------------------------------------------------------------- metrics


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    return None if len(np.unique(y)) < 2 else round(float(roc_auc_score(y, p)), 4)


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return round(float(np.mean((p - y) ** 2)), 4)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Equal-count bins of predicted probability: mean predicted vs observed rate."""
    order = np.argsort(p, kind="stable")
    out = []
    for i, idx in enumerate(np.array_split(order, bins)):
        if len(idx) == 0:
            continue
        out.append({"bin": i + 1, "n": len(idx), "p_mean": round(float(p[idx].mean()), 4),
                    "observed": round(float(y[idx].mean()), 4)})
    return out


def ece(table: list[dict]) -> float:
    n = sum(r["n"] for r in table)
    return round(sum(r["n"] * abs(r["p_mean"] - r["observed"]) for r in table) / max(n, 1), 4)


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    tab = calibration_table(y, p)
    return {"n": len(y), "base_rate": round(float(y.mean()), 4), "auc": _auc(y, p), "brier": _brier(y, p),
            "brier_base_rate": _brier(y, np.full(len(y), y.mean())), "log_loss": _logloss(y, p),
            "ece": ece(tab), "calibration": tab}


# ------------------------------------------------------------------------------------------- training


def load_frame(sample: int | None = None) -> pd.DataFrame:
    from features.offline import load_training_set

    df = load_training_set(splits=["train", "valid", "test"])
    df = df[df[LABEL].notna()].copy()
    if sample:
        df = df.sort_values("case_id").iloc[:: max(1, len(df) // sample)].copy()
    df[LABEL] = df[LABEL].astype(bool).astype(int)
    return df


def prepare(df: pd.DataFrame, feats: list[str], cats: list[str],
            categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    X = pd.DataFrame(index=df.index)
    categories = dict(categories or {})
    for f in feats:
        if f in cats:
            col = df[f].astype(object).where(df[f].notna(), None)
            if f not in categories:
                categories[f] = sorted({str(v) for v in col.dropna().unique()})
            X[f] = pd.Categorical(col, categories=categories[f])
        else:
            X[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
    return X, categories


def _data_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(len(df)).encode())
    h.update(pd.util.hash_pandas_object(df[["case_id", LABEL]], index=False).values.tobytes())
    return h.hexdigest()[:12]


def top_features(model, X: pd.DataFrame, k: int = 15) -> list[dict]:
    contrib = np.asarray(model.predict(X, pred_contrib=True), dtype=float)[:, :-1]
    imp = np.abs(contrib).mean(axis=0)
    order = np.argsort(-imp)[:k]
    return [{"feature": X.columns[i], "mean_abs_shap": round(float(imp[i]), 4)} for i in order]


def train(sample: int | None = None, make_current: bool = True, verbose: bool = True,
          df: pd.DataFrame | None = None, card: Path | None = MODEL_CARD) -> dict:
    """Fit, calibrate, evaluate and save. `df` (tests) replaces the Layer 3 training set."""
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    from features import config as fconfig
    from features import offline

    t0 = time.time()
    feats, cats = model_features()
    if df is None:
        df = load_frame(sample)
    else:
        df = df[df[LABEL].notna()].copy()
        df[LABEL] = df[LABEL].astype(bool).astype(int)
    tr, va, te = (df[df["split"] == s] for s in ("train", "valid", "test"))
    Xtr, categories = prepare(tr, feats, cats)
    Xva, _ = prepare(va, feats, cats, categories)
    Xte, _ = prepare(te, feats, cats, categories)
    ytr, yva, yte = (x[LABEL].to_numpy() for x in (tr, va, te))
    if verbose:
        print(f"[train] {LABEL}: train {len(tr):,} (rate {ytr.mean():.3f}), valid {len(va):,} ({yva.mean():.3f}), "
              f"test {len(te):,} ({yte.mean():.3f}); {len(feats)} features ({len(cats)} categorical)")

    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, categorical_feature=cats, reference=dtr, free_raw_data=False)
    booster = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["valid"],
                        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    raw_va, raw_te, raw_tr = (booster.predict(X, num_iteration=booster.best_iteration) for X in (Xva, Xte, Xtr))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_va, yva)
    cal_x = [float(v) for v in iso.X_thresholds_]
    cal_y = [float(v) for v in iso.y_thresholds_]

    def cal(p):
        return np.clip(np.interp(p, cal_x, cal_y), 1e-4, 1 - 1e-4)

    metrics = {
        "train": {k: v for k, v in evaluate(ytr, raw_tr).items() if k != "calibration"},
        "valid_raw": evaluate(yva, raw_va),
        "valid": evaluate(yva, cal(raw_va)),
        "test_raw": evaluate(yte, raw_te),
        "test": evaluate(yte, cal(raw_te)),
    }
    # context for the base-rate shift (docs/handoff/layer3_features.md): test months hold many still-open cases
    pte = cal(raw_te)
    months = te["case_open_date"].astype(str).str[:7].to_numpy()
    metrics["test_by_open_month"] = [
        {"month": m, **{k: v for k, v in evaluate(yte[months == m], pte[months == m]).items() if k != "calibration"}}
        for m in sorted(set(months))]
    closed = ~te["is_open_at_snapshot"].astype(bool).to_numpy()
    metrics["test_closed_by_snapshot"] = {k: v for k, v in evaluate(yte[closed], pte[closed]).items()
                                          if k != "calibration"}
    rnd = (te["assignment_method"].astype(str) == "random").to_numpy()
    metrics["test_random_assignment"] = {k: v for k, v in evaluate(yte[rnd], pte[rnd]).items()
                                         if k != "calibration"}

    model_txt = booster.model_to_string(num_iteration=booster.best_iteration)
    version_hash = hashlib.sha256((model_txt + json.dumps([cal_x, cal_y])).encode()).hexdigest()[:10]
    version = f"{LABEL}-lgbm-{version_hash}"
    out = models_dir() / LABEL / version
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.txt").write_text(model_txt)
    meta = {
        "name": LABEL,
        "version": version,
        "label": LABEL,
        "label_definition": "cure_flag AND days_to_cure <= 30, from case open (features/spine.py)",
        "algorithm": "LightGBM binary (gradient-boosted trees) + isotonic calibration on the valid split",
        "params": PARAMS,
        "best_iteration": int(booster.best_iteration or booster.current_iteration()),
        "features": feats,
        "categorical": cats,
        "categories": categories,
        "calibration": {"method": "isotonic", "fit_on": "valid", "x": cal_x, "y": cal_y},
        "splits": {"train": [str(tr["case_open_date"].min())[:10], str(tr["case_open_date"].max())[:10]],
                   "valid": [str(va["case_open_date"].min())[:10], str(va["case_open_date"].max())[:10]],
                   "test": [str(te["case_open_date"].min())[:10], str(te["case_open_date"].max())[:10]]},
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "training_data_hash": _data_hash(df),
        "feature_set": {"version": fconfig.FEATURE_SET_VERSION, "registry_hash": offline.registry_hash()},
        "metrics": metrics,
        "top_features": top_features(booster, Xte.iloc[: min(len(Xte), 20000)]),
        "excluded": "safeguard-only hardship features; every protected attribute and proxy "
                    "(governance/column_tags.yaml); current-state case columns (leakage)",
        "sample": sample,
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),  # technical metadata only
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if make_current and not sample:
        (models_dir() / LABEL / "current.json").write_text(json.dumps({"version": version}, indent=2))
        if card is not None:
            write_model_card(meta, card)
    clear_cache()
    if verbose:
        t, v = metrics["test"], metrics["valid"]
        print(f"[train] {version}: {meta['best_iteration']} trees in {meta['train_seconds']}s")
        print(f"[train] valid AUC {v['auc']} Brier {v['brier']} (base {v['brier_base_rate']}) ECE {v['ece']}")
        print(f"[train] test  AUC {t['auc']} Brier {t['brier']} (base {t['brier_base_rate']}) ECE {t['ece']}")
        print(f"[train] test closed-by-snapshot AUC {metrics['test_closed_by_snapshot']['auc']}; "
              f"random-assignment AUC {metrics['test_random_assignment']['auc']}")
        print(f"[train] wrote {out}")
    return meta


# ------------------------------------------------------------------------------------------- model card


def _row(name: str, m: dict) -> str:
    return (f"| {name} | {m['n']:,} | {m['base_rate']:.3f} | {m['auc'] if m['auc'] is not None else '–'} | "
            f"{m['brier']:.4f} | {m['brier_base_rate']:.4f} | {m.get('ece', '–')} |")


def current_meta(name: str) -> dict | None:
    from models.registry import model_path

    p = model_path(name)
    return json.loads((p / "meta.json").read_text()) if p else None


def current_meta_version(name: str, version: str | None) -> dict | None:
    from models.registry import model_path

    p = model_path(name, version) if version else None
    return json.loads((p / "meta.json").read_text()) if p else None


def response_section(r: dict) -> list[str]:
    """Model card section for the action-response model (models/response.py)."""
    m = r["metrics"]
    lines = [
        "", "## Action-response model (ranks the actions)", "",
        f"Version `{r['version']}`. {r['algorithm']}; {r['best_iteration']} trees.",
        "",
        f"- **Label:** `{r['label']}` = {r['label_definition']}.",
        ("- **Rows:** outbound call / SMS / email / push contacts, with the same Layer 3 features computed at each "
         "contact date (strictly before it) plus the action and a weekend flag. Letters record no response and are "
         "not modelled."),
        ("- **Why not a cure uplift model:** the randomised strategy cells show no effect on cure in this data (cure "
         "within 30 days is 0.52-0.53 in every cell, the no-contact hold-out included), and `strategy_code` is fixed "
         "by the case's final stage, so case outcomes cannot rank actions. Contacts can."),
        ("- **Caveat:** observational (the incumbent chose channels by rules); effects are adjusted for the case "
         "features, not randomised. The scorer uses it only inside the policy layer and with a pressure friction."),
        "",
        "| split | rows |", "|---|---:|",
    ]
    lines += [f"| {k} ({r['splits'][k][0]} .. {r['splits'][k][1]}) | {v:,} |" for k, v in r["rows"].items()]
    lines += ["", "| set | n | base rate | AUC | Brier | Brier (base rate) | ECE |",
              "|---|---:|---:|---:|---:|---:|---:|", _row("valid (calibrated)", m["valid"]),
              _row("test (calibrated)", m["test"]), "", "**By action on test** (observed vs predicted response)", "",
              "| action | n | observed | predicted | AUC |", "|---|---:|---:|---:|---:|"]
    lines += [f"| `{a['action']}` | {a['n']:,} | {a['observed']:.3f} | {a['predicted']:.3f} | {a['auc']} |"
              for a in m["test_by_action"]]
    lines += ["", "**Same test cases under every action** (mean predicted response; what the scorer compares)", "",
              "| action | mean P(response) |", "|---|---:|"]
    lines += [f"| `{a['action']}` | {a['mean_p_if_everyone']:.3f} |" for a in m["counterfactual_test"]]
    lines += ["", "**Top features (mean |SHAP|, log-odds, on test)**", "", "| feature | mean abs SHAP |", "|---|---:|"]
    lines += [f"| `{t['feature']}` | {t['mean_abs_shap']:.4f} |" for t in r["top_features"][:12]]
    return lines


def write_model_card(meta: dict, path: Path = MODEL_CARD, response_meta: dict | None = None) -> Path:
    """Render docs/model_card.md from the saved metrics (cure model + the current action-response model)."""
    response_meta = response_meta or current_meta("contact_response")
    m = meta["metrics"]
    lines = [
        "# Model card: Layer 4 models",
        "",
        (f"Generated by `models/train.py` (`make train`) from the saved metrics. Model version `{meta['version']}`, "
         f"feature set `{meta['feature_set']['version']}:{meta['feature_set']['registry_hash']}`, training data "
         f"hash `{meta['training_data_hash']}`."),
        "",
        "## P(cure within 30 days): what it predicts and how it is used",
        "",
        f"- **Label:** `{meta['label']}` = {meta['label_definition']}.",
        f"- **Algorithm:** {meta['algorithm']}; {meta['best_iteration']} trees (early stopping on valid).",
        (f"- **Features:** {len(meta['features'])} `decision_allowed: yes` features from the Layer 3 registry "
         f"({len(meta['categorical'])} categorical). Excluded: {meta['excluded']}."),
        ("- **Use:** Layer 4 ranks the actions the guardrail and the hardship safeguard allow by expected value "
         "(`decisioning/scorer.py`). The model never overrides a policy rule, and hardship can only lower pressure."),
        ("- **Explanations:** per-decision TreeSHAP contributions (LightGBM `pred_contrib`) are turned into "
         "plain-English reasons (`decisioning/explain.py`)."),
        "",
        "## Time split",
        "",
        "| split | case_open_date | rows |",
        "|---|---|---:|",
    ]
    for s in ("train", "valid", "test"):
        lo, hi = meta["splits"][s]
        lines.append(f"| {s} | {lo} .. {hi} | {meta['rows'][s]:,} |")
    lines += [
        "",
        "## Results",
        "",
        "| set | n | base rate | AUC | Brier | Brier (base rate) | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _row("train (raw)", {**m["train"], "ece": "–"}),
        _row("valid (calibrated)", m["valid"]),
        _row("test (calibrated)", m["test"]),
        _row("test, closed by 28 Sep", {**m["test_closed_by_snapshot"], "ece": "–"}),
        _row("test, randomly assigned", {**m["test_random_assignment"], "ece": "–"}),
        "",
        ("**Read the test AUC with care.** Test cases opened in Jul–Aug 2026. Many of them are still open at the "
         "snapshot (so `cure_30d` = 0), and the features separate that open book well. The base rate falls from "
         f"{m['train']['base_rate']:.2f} in train to {m['test']['base_rate']:.2f} in test. The row for cases closed "
         "by 28 Sep is the more conservative number."),
        "",
        "**Test AUC by month of case open**",
        "",
        "| month | n | base rate | AUC | Brier |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in m["test_by_open_month"]:
        lines.append(f"| {r['month']} | {r['n']:,} | {r['base_rate']:.3f} | {r['auc']} | {r['brier']:.4f} |")
    lines += ["", "**Calibration on test** (10 equal-count bins)", "", "| bin | n | mean predicted | observed |",
              "|---:|---:|---:|---:|"]
    for r in m["test"]["calibration"]:
        lines.append(f"| {r['bin']} | {r['n']:,} | {r['p_mean']:.3f} | {r['observed']:.3f} |")
    lines += ["", "## Top features (mean |SHAP|, log-odds, on test)", "", "| feature | mean abs SHAP |", "|---|---:|"]
    for r in meta["top_features"]:
        lines.append(f"| `{r['feature']}` | {r['mean_abs_shap']:.4f} |")
    lines += ["", "## Limits", "",
              ("- Trained at case open and served mid-case (as of 2026-09-28): the definitions are identical, but "
               "in-case activity is 0 at open (docs/handoff/layer3_features.md, train / serve note)."),
              "- Calibrated on May–Jun 2026; the cure rate keeps drifting, so recalibrate monthly.",
              "- Fairness is checked offline by model risk only (`make fairness`, `docs/fairness_report.md`).", ""]
    if response_meta:
        lines += response_section(response_meta) + [""]
    path.write_text("\n".join(lines))
    return path


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=None, help="dev: train on ~N rows (not made current)")
    args = ap.parse_args(argv)
    return train(sample=args.sample)


if __name__ == "__main__":
    main()
