"""Model registry: where trained models live and how they are loaded for scoring.

    from models.registry import load_model
    m = load_model("cure_30d")           # None when no model is trained (CI, fresh clone) -> heuristic fallback
    p = m.predict(df)                    # calibrated P(cure within 30 days), one per row
    contrib = m.contributions(df)        # per-feature log-odds contributions (TreeSHAP, LightGBM pred_contrib)

Layout (gitignored, under data/models/):

    data/models/<name>/<version>/model.txt        LightGBM text model
    data/models/<name>/<version>/meta.json        features, categories, calibration, metrics, training data
    data/models/<name>/current.json               {"version": ...}: the version served by recommend()

The version is a content hash of the model text and its calibration, so a replay can say exactly which model made
a decision. No pickle: the model is LightGBM text and the isotonic calibration is a list of thresholds.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], Model | None] = {}


def models_dir() -> Path:
    return Path(os.environ.get("C360_MODELS_DIR", Path(os.environ.get("C360_DATA_DIR", REPO / "data")) / "models"))


@dataclass
class Model:
    name: str
    version: str
    booster: object  # lightgbm.Booster
    features: list[str]
    categories: dict[str, list[str]]
    calib_x: np.ndarray
    calib_y: np.ndarray
    meta: dict

    def frame(self, rows: pd.DataFrame | list[dict] | dict) -> pd.DataFrame:
        """Model input in training order and dtypes (unknown columns ignored, missing ones NULL)."""
        if isinstance(rows, dict):
            rows = [rows]
        if isinstance(rows, pd.DataFrame):
            rows = rows.to_dict("records")
        cols: dict[str, object] = {}
        for f in self.features:
            vals = [r.get(f) for r in rows]
            if f in DERIVED:  # computed from the row when the feature store does not carry it (online rows)
                vals = [DERIVED[f](r) if v is None or _isnan(v) else v for v, r in zip(vals, rows, strict=True)]
            if f in self.categories:
                known = set(self.categories[f])
                cols[f] = pd.Categorical([str(v) if v is not None and not _isnan(v) and str(v) in known else None
                                          for v in vals], categories=self.categories[f])
            else:
                cols[f] = np.array([_float(v) for v in vals], dtype=float)
        return pd.DataFrame(cols)

    def raw(self, rows) -> np.ndarray:
        return np.asarray(self.booster.predict(self.frame(rows)), dtype=float)

    def calibrate(self, p: np.ndarray) -> np.ndarray:
        if len(self.calib_x) < 2:
            return p
        return np.clip(np.interp(p, self.calib_x, self.calib_y), 1e-4, 1 - 1e-4)

    def predict(self, rows) -> np.ndarray:
        """Calibrated probability per row."""
        return self.calibrate(self.raw(rows))

    def contributions(self, rows) -> pd.DataFrame:
        """TreeSHAP contributions in log-odds per feature (+ 'bias'); rows sum to the raw log-odds."""
        c = np.asarray(self.booster.predict(self.frame(rows), pred_contrib=True), dtype=float)
        return pd.DataFrame(c, columns=[*self.features, "bias"])


def _days_since_open(r: dict) -> float | None:
    """Case age at the decision date: as_of_date - case_open_date (both known at the decision; point-in-time)."""
    a, o = r.get("as_of_date"), r.get("case_open_date")
    if a is None or o is None:
        return None
    try:
        days = (pd.Timestamp(str(a)[:10]) - pd.Timestamp(str(o)[:10])).days
    except (TypeError, ValueError):
        return None
    return None if pd.isna(days) else float(days)


# Model features that are not Layer 3 registry columns, derived from the decision row (cure model v2,
# models/train_v2.py). A model that does not list them never computes them.
DERIVED = {"days_since_open": _days_since_open}


def _isnan(v) -> bool:
    return isinstance(v, float) and v != v  # noqa: PLR0124  NaN check without numpy on scalars


def _float(v) -> float:
    if v is None:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def model_path(name: str, version: str | None = None) -> Path | None:
    base = models_dir() / name
    if version is None:
        cur = base / "current.json"
        if not cur.exists():
            return None
        version = json.loads(cur.read_text())["version"]
    p = base / version
    return p if (p / "model.txt").exists() else None


def load_model(name: str = "cure_30d", version: str | None = None) -> Model | None:
    """Load (and cache) a model; None when it has not been trained. `version=None` = the current one."""
    key = (name, version or "current")
    with _LOCK:
        if key in _CACHE and version is not None:
            return _CACHE[key]
        p = model_path(name, version)
        if p is None:
            return None
        meta = json.loads((p / "meta.json").read_text())
        ck = (name, meta["version"])
        if ck in _CACHE:
            return _CACHE[ck]
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(p / "model.txt"))
        cal = meta.get("calibration") or {}
        m = Model(name=name, version=meta["version"], booster=booster, features=list(meta["features"]),
                  categories={k: list(v) for k, v in (meta.get("categories") or {}).items()},
                  calib_x=np.asarray(cal.get("x") or [], dtype=float),
                  calib_y=np.asarray(cal.get("y") or [], dtype=float), meta=meta)
        _CACHE[ck] = m
        return m


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
