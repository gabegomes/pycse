"""Models a field already uses, as rungs for the ledger.

That an equation or a rule holds on new cases means little until the standard tools have been
put to the same held-out rows. :func:`field_baselines` returns the ones installed, ready for
``transfer_ledger(..., models=field_baselines(family))``:

- **threshold analysis**: one variable, one cut, two levels (:class:`ThresholdRule`). The
  single-parameter analysis of reaction screening: for every variable the cut that best
  separates the outcomes, and the variable whose cut does it best.
- **linear model**: every variable, standardized, with a weight each.
- **random forest**.
- **explainable boosting machine**, a sum of one learned curve per variable, without and with
  pairs of variables (needs ``interpret``).
- **SISSO**, a formula of a few terms searched among products and ratios of the variables
  (needs ``pycse`` and ``TorchSisso``).

Each is an ordinary scikit-learn estimator. For a yes/no target a model that only predicts a
number is wrapped in :class:`AsProbability`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone

__all__ = ["ThresholdRule", "AsProbability", "Bounded", "field_baselines", "baseline_status"]


class ThresholdRule(BaseEstimator):
    """Threshold analysis: the best single cut of a single variable.

    For a yes/no target the cut of each variable is the one with the highest balanced accuracy
    on the training rows (the mean of the share of each outcome put on its own side), and the
    variable kept is the one whose cut scores highest. For a number the cut is the one that
    removes the most squared error. The prediction is the level of the side a row falls on.

    Args:
        family: ``"binomial"`` for a 0/1 target (``predict`` and ``predict_proba`` return
            probabilities) or ``"gaussian"`` for a number.
        min_leaf: the fewest rows a side may hold.
        smooth: for a yes/no target the level of a side is ``(yes + smooth) / (rows + 2 *
            smooth)``, so a side with no yes among twenty rows predicts a small chance and not
            zero.
        feature_names: column names, for :meth:`describe`.

    Attributes:
        feature_: index of the variable kept. ``threshold_``: its cut. ``levels_``: the
        prediction below and above the cut. ``score_``: balanced accuracy (yes/no) or share of
        the variance removed (number) on the training rows. ``table_``: cut and score of every
        variable, best first.
    """

    def __init__(self, family="gaussian", min_leaf=1, smooth=0.5, feature_names=None):
        self.family = family
        self.min_leaf = min_leaf
        self.smooth = smooth
        self.feature_names = feature_names

    def _best_cut(self, x, y):
        """(score, cut) of one column, or (-inf, nan) when it cannot be cut."""
        order = np.argsort(x, kind="stable")
        xs, ys = x[order], y[order]
        n = len(xs)
        edge = np.flatnonzero(np.diff(xs) > 0)  # a cut may fall after these positions
        edge = edge[(edge + 1 >= self.min_leaf) & (n - edge - 1 >= self.min_leaf)]
        if not len(edge):
            return -np.inf, np.nan
        left = np.cumsum(ys)[edge]
        k = edge + 1.0
        if self.family == "binomial":
            pos, neg = ys.sum(), n - ys.sum()
            if pos == 0 or neg == 0:
                return -np.inf, np.nan
            score = 0.5 + 0.5 * np.abs(left / pos - (k - left) / neg)
        else:
            total = ys.sum()
            between = left**2 / k + (total - left) ** 2 / (n - k) - total**2 / n
            spread = float(np.sum((ys - ys.mean()) ** 2))
            score = between / spread if spread > 0 else np.zeros(len(edge))
        j = int(np.argmax(score))
        return float(score[j]), float(0.5 * (xs[edge[j]] + xs[edge[j] + 1]))

    def _level(self, y):
        if self.family == "binomial":
            return float((y.sum() + self.smooth) / (len(y) + 2 * self.smooth))
        return float(y.mean())

    def fit(self, X, y, sample_weight=None):
        if self.family not in ("gaussian", "binomial"):
            raise ValueError("family must be 'gaussian' or 'binomial'")
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        if X.ndim != 2:
            raise ValueError(f"X must be two-dimensional, got shape {X.shape}")
        self.n_features_in_ = X.shape[1]
        cuts = [self._best_cut(X[:, j], y) for j in range(X.shape[1])]
        scores = np.array([c[0] for c in cuts])
        order = np.argsort(-scores, kind="stable")
        self.table_ = [(int(j), cuts[j][1], cuts[j][0]) for j in order if np.isfinite(scores[j])]
        if self.family == "binomial":
            self.classes_ = np.array([0, 1])
        if not self.table_:  # nothing can be cut: the training mean on both sides
            self.feature_, self.threshold_, self.score_ = 0, np.inf, float("nan")
            self.levels_ = (self._level(y), self._level(y))
            return self
        self.feature_, self.threshold_, self.score_ = self.table_[0]
        below = X[:, self.feature_] < self.threshold_
        self.levels_ = (self._level(y[below]), self._level(y[~below]))
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return np.where(X[:, self.feature_] < self.threshold_, self.levels_[0], self.levels_[1])

    def predict_proba(self, X):
        if self.family != "binomial":
            raise AttributeError("predict_proba is for a yes/no target")
        p = self.predict(X)
        return np.column_stack([1 - p, p])

    def describe(self):
        """The rule in words."""
        names = self.feature_names or [f"x{i}" for i in range(self.n_features_in_)]
        lo, hi = self.levels_
        return (f"{names[self.feature_]} below {self.threshold_:.4g}: {lo:.3g}; "
                f"at or above: {hi:.3g}")  # fmt: skip


class AsProbability(ClassifierMixin, BaseEstimator):
    """A model that predicts a number, used for a yes/no target.

    The model is fitted to the 0/1 outcome as if it were a number. Its output is then passed
    through a logistic curve fitted on the training rows (two numbers: an offset and a slope),
    so that it is a probability and can be scored like every other rung.

    Args:
        regressor: any scikit-learn regressor.
    """

    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y, float).ravel()
        self.classes_ = np.array([0, 1])
        self.model_ = clone(self.regressor).fit(X, y)
        f = np.asarray(self.model_.predict(X), float).ravel()
        self.rate_ = float(y.mean())
        self.link_ = None
        if np.all(np.isfinite(f)) and np.ptp(f) > 0 and 0 < self.rate_ < 1:
            self.link_ = LogisticRegression(C=1e3, max_iter=1000).fit(f[:, None], y.astype(int))
        return self

    def predict_proba(self, X):
        f = np.asarray(self.model_.predict(X), float).ravel()
        if self.link_ is None:
            p = np.full(len(f), self.rate_)
        else:
            ok = np.isfinite(f)
            p = np.full(len(f), self.rate_)
            p[ok] = self.link_.predict_proba(f[ok, None])[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class Bounded(RegressorMixin, BaseEstimator):
    """A regressor whose predictions stay near the range of the target it was fitted on.

    A formula with a ratio in it can send a new case to an absurd value, or to no value at
    all. Predictions are kept within the training range widened on each side by ``limit`` of
    it (the limit :class:`~transferledger.model.PieceModel` has), and a prediction that is not
    a number becomes the training mean. ``quiet`` drops what the search prints while it fits.
    """

    def __init__(self, regressor=None, limit=0.5, quiet=True):
        self.regressor = regressor
        self.limit = limit
        self.quiet = quiet

    def fit(self, X, y):
        y = np.asarray(y, float).ravel()
        with contextlib.redirect_stdout(io.StringIO() if self.quiet else None):
            self.model_ = clone(self.regressor).fit(X, y)
        pad = self.limit * float(np.ptp(y))
        self.range_ = (float(y.min()) - pad, float(y.max()) + pad)
        self.mean_ = float(y.mean())
        return self

    def predict(self, X):
        f = np.asarray(self.model_.predict(X), float).ravel()
        f = np.where(np.isfinite(f), f, self.mean_)
        return np.clip(f, *self.range_)


def baseline_status():
    """Which optional baselines can be built here: ``{name: None or the reason it is missing}``."""
    out = {"EBM": None, "SISSO": None}
    if importlib.util.find_spec("interpret") is None:
        out["EBM"] = "needs interpret (pip install interpret-core)"
    if importlib.util.find_spec("pycse") is None:
        out["SISSO"] = "needs pycse"
    elif importlib.util.find_spec("TorchSisso") is None:
        out["SISSO"] = "needs TorchSisso (pip install TorchSisso)"
    return out


def field_baselines(family="gaussian", *, random_state=0, sisso=None):
    """The standard models, by name, ready for ``transfer_ledger(..., models=...)``.

    Args:
        family: ``"gaussian"`` or ``"binomial"``, as for the ledger.
        random_state: seed of the models that use one.
        sisso: settings for the SISSO search, merged over ``{"n_expansion": 2, "n_term": 2,
            "k": 20}``. False leaves SISSO out.

    Returns:
        ``{name: estimator}``. Baselines whose package is not installed are left out;
        :func:`baseline_status` says which and why.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if family not in ("gaussian", "binomial"):
        raise ValueError("field_baselines covers the families 'gaussian' and 'binomial'")
    yes_no = family == "binomial"
    linear = LogisticRegression(max_iter=2000) if yes_no else LinearRegression()
    forest = (RandomForestClassifier if yes_no else RandomForestRegressor)(
        n_estimators=500, min_samples_leaf=1, random_state=random_state
    )
    out = {
        "threshold analysis": ThresholdRule(family=family),
        "linear model": make_pipeline(StandardScaler(), linear),
        "random forest": forest,
    }
    status = baseline_status()
    if status["EBM"] is None:
        from interpret.glassbox import (
            ExplainableBoostingClassifier,
            ExplainableBoostingRegressor,
        )

        ebm = ExplainableBoostingClassifier if yes_no else ExplainableBoostingRegressor
        out["EBM, additive"] = ebm(interactions=0, random_state=random_state, n_jobs=1)
        out["EBM, with pairs"] = ebm(random_state=random_state, n_jobs=1)
    if sisso is not False and status["SISSO"] is None:
        from pycse.sklearn.sisso import SISSO

        formula = Bounded(SISSO(**{"n_expansion": 2, "n_term": 2, "k": 20, **(sisso or {})}))
        out["SISSO"] = AsProbability(formula) if yes_no else formula
    return out
