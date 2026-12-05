"""The field's baselines: threshold analysis, the wrappers, and their place in the ledger."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression

from transferledger import (
    AsProbability,
    Bounded,
    NewGroups,
    ThresholdRule,
    baseline_status,
    field_baselines,
    transfer_ledger,
)


def test_threshold_rule_finds_the_cut_of_a_yes_no_target():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = ((X[:, 2] > 0.3) ^ (rng.random(300) < 0.05)).astype(float)
    t = ThresholdRule("binomial", feature_names=list("abcde")).fit(X, y)
    assert t.feature_ == 2 and abs(t.threshold_ - 0.3) < 0.1 and t.score_ > 0.9
    assert t.levels_[0] < 0.15 and t.levels_[1] > 0.85
    p = t.predict_proba(X)
    assert p.shape == (300, 2) and np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    assert t.describe().startswith("c below")
    assert [j for j, _, _ in t.table_][0] == 2 and len(t.table_) == 5


def test_threshold_rule_for_a_number_and_when_nothing_can_be_cut():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = 3.0 * (X[:, 1] < -0.2) + 0.3 * rng.normal(size=200)
    t = ThresholdRule("gaussian").fit(X, y)
    assert t.feature_ == 1 and abs(t.threshold_ + 0.2) < 0.1
    assert abs(t.levels_[0] - 3.0) < 0.2 and abs(t.levels_[1]) < 0.2
    with pytest.raises(AttributeError):
        t.predict_proba(X)
    flat = ThresholdRule("gaussian").fit(np.ones((20, 2)), y[:20])
    assert np.allclose(flat.predict(np.zeros((3, 2))), y[:20].mean())
    # a side with no yes still predicts a small chance, not zero
    Xs = np.r_[np.zeros(20), np.ones(20)][:, None]
    one = ThresholdRule("binomial").fit(Xs, np.r_[np.zeros(20), np.ones(20)])
    assert 0 < one.levels_[0] < 0.05 and 0.95 < one.levels_[1] < 1
    assert clone(one).get_params()["smooth"] == 0.5


class _Wild(RegressorMixin, BaseEstimator):
    """Predicts far outside the target, and nothing at all for negative inputs."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        x = np.asarray(X, float)[:, 0]
        return np.where(x < 0, np.nan, 1e6 * x)


def test_bounded_keeps_a_wild_model_near_the_target():
    X = np.linspace(-1, 1, 40)[:, None]
    y = np.linspace(10, 20, 40)
    b = Bounded(_Wild()).fit(X, y)
    p = b.predict(X)
    assert np.isfinite(p).all() and p.max() == 25.0 and np.allclose(p[:20], 15.0)


def test_as_probability_turns_a_regressor_into_a_scored_yes_no_model():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=300) > 0).astype(int)
    m = AsProbability(LinearRegression()).fit(X[:200], y[:200])
    p = m.predict_proba(X[200:])[:, 1]
    assert ((p > 0) & (p < 1)).all() and np.mean((p > 0.5) == y[200:]) > 0.8
    assert set(m.predict(X[200:])) <= {0, 1} and list(m.classes_) == [0, 1]
    constant = AsProbability(_Wild()).fit(-np.abs(X[:50]), y[:50])  # the regressor gives no number
    assert np.allclose(constant.predict_proba(X[:5])[:, 1], y[:50].mean())


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_field_baselines_are_rungs_of_the_ledger(family):
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(30), 10)
    size = rng.uniform(0, 10, 30)[g]
    X = pd.DataFrame({"size": size, "x": rng.normal(size=300)})
    score = 2.0 * (size > 5) + 0.3 * rng.normal(size=300)
    y = score if family == "gaussian" else (score > 1).astype(float)
    models = field_baselines(family, sisso=False)
    assert list(models)[:3] == ["threshold analysis", "linear model", "random forest"]
    keep = {k: models[k] for k in ("threshold analysis", "linear model")}
    L = transfer_ledger(X, y, NewGroups(g, "new group"), family=family, models=keep, n_repeats=1)
    lad = L.ladder
    assert list(lad.index[-2:]) == list(keep)
    assert lad.loc["threshold analysis", "new group"] > 0.5
    c = L.compare("threshold analysis", "linear model")
    assert np.allclose(c["difference"], lad.loc["threshold analysis"] - lad.loc["linear model"])
    with pytest.raises(ValueError):
        field_baselines("poisson")


def test_optional_baselines_follow_what_is_installed():
    status = baseline_status()
    assert set(status) == {"EBM", "SISSO"}
    names = set(field_baselines("gaussian"))
    assert ("EBM, additive" in names) == (status["EBM"] is None)
    assert ("SISSO" in names) == (status["SISSO"] is None)
    assert "SISSO" not in field_baselines("gaussian", sisso=False)
