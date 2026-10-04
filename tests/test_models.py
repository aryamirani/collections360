"""Layer 4 model: training on synthetic data (no dataset needed), registry round trip, governance of the feature
set, SHAP contributions and plain-English reason templates. A real-data check runs when a model is trained."""

import numpy as np
import pandas as pd
import pytest

from decisioning.explain import TEMPLATES, feature_text, shap_reasons
from features import definitions as d


def _synthetic(n: int = 3000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f in d.decision_features() if f not in d.categorical_features()})
    df["product"] = rng.choice(["card", "personal_loan", "auto_loan"], n)
    df["case_open_reason"] = rng.choice(["missed_payment", "returned_pad"], n)
    df["stated_reason_text_last"] = rng.choice(["forgot", None], n)
    logit = 1.2 * df["ptp_kept_ratio"] - 0.8 * df["bureau_hard_inquiries_6m_last"]
    df["cure_30d"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    df["case_id"] = [f"CS-SYN-{i}" for i in range(n)]
    df["split"] = np.where(np.arange(n) < n * 0.6, "train", np.where(np.arange(n) < n * 0.8, "valid", "test"))
    df["case_open_date"] = pd.to_datetime("2025-06-01") + pd.to_timedelta(np.arange(n) % 300, unit="D")
    df["is_open_at_snapshot"] = rng.random(n) < 0.3
    df["assignment_method"] = rng.choice(["random", "rules"], n)
    for f in d.decision_features(include_safeguard=True):  # safeguard-only columns present, must be ignored
        if f not in df:
            df[f] = 1.0
    return df


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import os

    from models import registry, train

    root = tmp_path_factory.mktemp("models")
    old = os.environ.get("C360_MODELS_DIR")
    os.environ["C360_MODELS_DIR"] = str(root)
    registry.clear_cache()
    meta = train.train(df=_synthetic(), card=root / "card.md", verbose=False)
    yield meta, registry.load_model("cure_30d"), root
    if old is None:
        os.environ.pop("C360_MODELS_DIR", None)
    else:
        os.environ["C360_MODELS_DIR"] = old
    registry.clear_cache()


def test_model_uses_only_decision_features(trained):
    _, model, _ = trained
    safeguard = set(d.decision_features(include_safeguard=True)) - set(d.decision_features())
    assert set(model.features) <= set(d.decision_features())
    assert not set(model.features) & safeguard
    assert not any(f.startswith(("hardship", "distress")) for f in model.features)


def test_model_learns_and_is_calibrated(trained):
    meta, _, root = trained
    assert meta["metrics"]["test"]["auc"] > 0.65
    assert meta["metrics"]["test"]["brier"] < meta["metrics"]["test"]["brier_base_rate"]
    assert meta["version"].startswith("cure_30d-lgbm-")
    assert (root / "card.md").read_text().startswith("# Model card")


def test_registry_round_trip_and_contributions(trained):
    _, model, _ = trained
    rows = _synthetic(50, seed=11)
    p = model.predict(rows)
    assert p.shape == (50,) and np.all((p > 0) & (p < 1))
    c = model.contributions(rows)
    raw = model.raw(rows)
    assert np.allclose(c.sum(axis=1).to_numpy(), np.log(raw / (1 - raw)), atol=1e-6)
    one = model.predict(rows.iloc[0].to_dict())  # dict input (online store row)
    assert abs(one[0] - p[0]) < 1e-9
    assert model.predict({"product": "never_seen"}).shape == (1,)  # unknown category / missing features


def test_every_decision_feature_has_a_template():
    from models.registry import DERIVED

    assert set(TEMPLATES) == set(d.decision_features()) | set(DERIVED)


def test_days_since_open_is_derived_point_in_time():
    from models.registry import DERIVED

    f = DERIVED["days_since_open"]
    assert f({"as_of_date": "2026-09-28", "case_open_date": "2026-08-29"}) == 30.0
    assert f({"as_of_date": "2026-09-28"}) is None  # no open date -> missing, never the wall clock


def test_reason_text_is_plain_english():
    r = shap_reasons({"ptp_kept_ratio": 0.5, "bureau_score_change_6m": -0.2, "card_util_last": 0.0001},
                     {"ptp_kept_ratio": 0.75, "bureau_score_change_6m": -41, "card_util_last": 0.9})
    assert [x.feature for x in r] == ["ptp_kept_ratio", "bureau_score_change_6m"]
    assert r[0].text.startswith("Kept 75% of past promises") and "more likely" in r[0].text
    assert "less likely" in r[1].text and r[1].contribution == -0.2
    assert feature_text("prior_cure_rate", None) is None  # no history -> no reason
    assert feature_text("cease_request_text", 0) is None


def test_served_cure_model_is_governed():
    """The model current.json serves (v1 or v2) uses only `yes` registry features plus the derived case age."""
    from models.registry import DERIVED, clear_cache, load_model
    from models.train import check_governance

    clear_cache()
    m = load_model("cure_30d")
    if m is None:
        pytest.skip("no trained cure model (CI / fresh clone)")
    registry_feats = [f for f in m.features if f not in DERIVED]
    check_governance(registry_feats)
    assert set(m.features) - set(registry_feats) <= set(DERIVED)
    p = m.predict({"as_of_date": "2026-09-28", "case_open_date": "2026-09-01", "product": "card"})
    assert p.shape == (1,) and 0 < p[0] < 1
