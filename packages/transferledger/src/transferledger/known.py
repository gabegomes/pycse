"""A description of a new unit, or a few measured rows of it?

The ledger scores a description of a unit (a ligand's descriptors, a site's covariates) on
units it has never seen. The alternative to describing a new unit is to measure it a little.
:func:`known_rows` holds out whole units as the ledger does, puts ``k`` of each one's rows back
into the training rows, and scores the rest of its rows three ways:

- ``"description"``: a model of the variables (a random forest by default). At ``k = 0`` this
  is the ledger's question;
- ``"identity"``: no variable at all, only which unit and which partners a row has
  (:class:`~transferledger.identity.IdentityModel`). At ``k = 0`` it knows the partners only;
- ``"description + level"``: the description's forecast, shifted by one level per unit fitted
  to the known rows.

Read together they price a description in experiments: how many measured rows of a new unit do
as well as its description, and whether the description still adds anything once a row or two
are in hand. The known rows are drawn at random; which row is best to measure first is a
question of design that this does not answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from ._data import Design
from .curves import get_family
from .identity import GRID, IdentityModel, _choose
from .shifts import NewGroups

__all__ = ["known_rows", "KnownRows"]

DESCRIPTION, IDENTITY, HYBRID = "description", "identity", "description + level"


@dataclass
class KnownRows:
    """Result of :func:`known_rows`.

    Attributes:
        skill: one row per model and ``k``: skill on the rows of new units that were not
            shown, with interval. The same rows are scored at every ``k``.
        ranks: how many of the identity fits chose each rank, per ``k``.
        unit: what a unit is called.
        scored: the number of rows scored.
        units: the number of units with rows scored.
        level: coverage of the intervals.
        tol: the smallest difference that counts in :meth:`compare`.
    """

    skill: pd.DataFrame
    ranks: pd.DataFrame
    unit: str
    scored: int
    units: int
    level: float
    tol: float
    losses: dict = field(default_factory=dict, repr=False)
    base: np.ndarray = field(default=None, repr=False)
    unit_idx: np.ndarray = field(default=None, repr=False)

    @property
    def ks(self):
        return sorted(self.skill.k.unique())

    def at(self, model, k):
        """The row of ``skill`` for a model and a number of known rows."""
        s = self.skill
        rows = s[(s.model == model) & (s.k == k)]
        if not len(rows):
            raise KeyError(f"no {model!r} with {k} known rows; tried k = {self.ks}")
        return rows.iloc[0]

    def compare(self, a, b):
        """The skill of ``a`` minus the skill of ``b``, each a pair ``(model, k)``, on the same
        scored rows, with the delete-one-unit interval of the ledger.

        Returns:
            a Series: ``difference`` (positive: ``a`` is better), ``lo``, ``hi``, ``units`` and
            ``verdict``: ``a is better``, ``b is better`` or ``not told apart``.
        """
        for key in (a, b):
            if tuple(key) not in self.losses:
                raise KeyError(f"no {key!r}; the models are {sorted(self.losses)}")
        g = int(self.unit_idx.max()) + 1

        def per_unit(v):
            return np.bincount(self.unit_idx, weights=v, minlength=g)

        la, lb, bb = (per_unit(v) for v in (self.losses[tuple(a)], self.losses[tuple(b)], self.base))  # fmt: skip
        point = (lb.sum() - la.sum()) / bb.sum()
        out = {"difference": point, "lo": -np.inf, "hi": np.inf, "units": g}
        if g > 1:
            loo = ((lb.sum() - lb) - (la.sum() - la)) / (bb.sum() - bb)
            se = np.sqrt((g - 1) / g * np.sum((loo - loo.mean()) ** 2))
            half = student_t.ppf(0.5 + self.level / 2, g - 1) * se
            out["lo"], out["hi"] = point - half, point + half
        if out["lo"] > 0 and point >= self.tol:
            out["verdict"] = "a is better"
        elif out["hi"] < 0 and point <= -self.tol:
            out["verdict"] = "b is better"
        else:
            out["verdict"] = "not told apart"
        return pd.Series(out)

    def worth(self):
        """The description priced in rows: the fewest known rows, among those tried, at which
        the unit's identity alone reaches the skill of its description alone. None when no ``k``
        tried does. It is a break-even of two point estimates; :meth:`compare` says from which
        ``k`` on the two are no longer told apart, which with few units can be much earlier."""
        d0 = self.at(DESCRIPTION, 0).skill
        for k in self.ks:
            if k and self.at(IDENTITY, k).skill >= d0:
                return int(k)
        return None

    def table(self):
        """Skill by model (rows) and known rows (columns), as text with intervals."""
        s = self.skill.assign(cell=[f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in
                                    zip(self.skill.skill, self.skill.lo, self.skill.hi)])  # fmt: skip
        t = s.pivot(index="model", columns="k", values="cell")
        return t.reindex([m for m in (DESCRIPTION, IDENTITY, HYBRID) if m in t.index])

    def verdict(self):
        """The reading in sentences."""
        u, d0 = self.unit, self.at(DESCRIPTION, 0)
        lines = [f"A new {u} from its description alone: skill {d0.skill:.3f} "
                 f"[{d0.lo:.3f}, {d0.hi:.3f}]."]  # fmt: skip
        words = {"a is better": "better than the description alone",
                 "b is better": "worse than the description alone",
                 "not told apart": "not told apart from the description alone"}  # fmt: skip
        for k in self.ks:
            if not k:
                continue
            r, c = self.at(IDENTITY, k), self.compare((IDENTITY, k), (DESCRIPTION, 0))
            lines.append(
                f"With {k} of its rows known and no description: {r.skill:.3f} "
                f"[{r.lo:.3f}, {r.hi:.3f}], {words[c.verdict]} "
                f"({c.difference:+.3f} [{c.lo:+.3f}, {c.hi:+.3f}])."
            )
        k = self.worth()
        if k is None:
            lines.append(f"No number of rows tried reaches the skill of the description of a {u}.")
        else:
            lines.append(f"Break-even: {k} known row{'s' if k > 1 else ''} of a new {u} "
                         f"reach{'' if k > 1 else 'es'} the skill of its description.")  # fmt: skip
        last = max(self.ks)
        if last:
            c = self.compare((HYBRID, last), (IDENTITY, last))
            adds = {"a is better": "still adds", "b is better": "takes away",
                    "not told apart": "adds nothing that can be told from zero"}[c.verdict]  # fmt: skip
            lines.append(
                f"With {last} rows known, the description {adds} "
                f"({c.difference:+.3f} [{c.lo:+.3f}, {c.hi:+.3f}] over the identity alone)."
            )
        return "\n".join(lines)

    def to_dict(self):
        return {
            "unit": self.unit,
            "scored": self.scored,
            "units": self.units,
            "worth": self.worth(),
            "skill": self.skill.to_dict("records"),
            "ranks": self.ranks.to_dict("records"),
        }

    def __str__(self):
        head = (f"Skill on the rows of a new {self.unit} that were not shown, by the number of "
                f"its rows known ({self.scored} rows of {self.units} {self.unit}s scored; "
                f"{100 * self.level:.0f} % intervals over {self.unit}s)")  # fmt: skip
        with pd.option_context("display.width", 200):
            return "\n".join([head, self.table().to_string(), "", self.verdict()])


def _forest(fam):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    kind = RandomForestClassifier if fam.name == "binomial" else RandomForestRegressor
    return kind(n_estimators=500, random_state=0)


def _fit_predict(proto, X, y, w, tr, te, fam):
    """The description's forecast for rows ``te`` from a fit to rows ``tr``."""
    from .ledger import _predict

    ytr = y[tr].astype(int) if fam.name == "binomial" else y[tr]
    if fam.name == "binomial" and len(np.unique(ytr)) < 2:
        return np.full(len(te), float(ytr[0]))
    est = clone(proto)
    if np.ptp(w[tr]) > 0:
        est.fit(X[tr], ytr, sample_weight=w[tr])
    else:
        est.fit(X[tr], ytr)
    return _predict(est, X[te], fam)


def _split(unit, units, k, seed, k_max):
    """Rows of the units named: the first ``k`` of a fixed random order are shown, those after
    the first ``k_max`` are scored."""
    shown, scored = [], []
    for u in units:
        rows = np.random.default_rng([seed, int(u)]).permutation(np.flatnonzero(unit == u))
        shown.extend(rows[:k])
        scored.extend(rows[k_max:])
    return np.array(shown, int), np.array(scored, int)


def _fold(C, sizes, X, y, w, fam, held, ks, ranks, proto, seed):
    from .ledger import _loss

    unit, k_max = C[:, 0], max(ks)
    tr_rows = np.flatnonzero(~np.isin(unit, held))
    tr_units = np.unique(unit[tr_rows])
    # a quarter of the training units stand in for new ones when ridges and rank are chosen
    stand_in = np.random.default_rng(seed).permutation(tr_units)[: max(1, len(tr_units) // 4)]
    fit_rows = tr_rows[~np.isin(unit[tr_rows], stand_in)]
    scored = _split(unit, held, 0, seed, k_max)[1]
    out = {"rows": scored, "loss": {}, "rank": {}}
    mean = np.average(y[tr_rows], weights=w[tr_rows])
    out["base"] = _loss(fam, y[scored], np.full(len(scored), mean), w[scored])
    # the description's forecast for every row, never from a fit that saw the row's unit
    off = np.zeros(len(y))
    for a, b in GroupKFold(min(5, len(tr_units))).split(tr_rows, groups=unit[tr_rows]):
        off[tr_rows[b]] = _fit_predict(proto, X, y, w, tr_rows[a], tr_rows[b], fam)
    rest = np.flatnonzero(np.isin(unit, held))
    off[rest] = _fit_predict(proto, X, y, w, tr_rows, rest, fam)
    if fam.name == "binomial":
        off = np.clip(off, 0.02, 0.98)
        off = np.log(off / (1 - off))
    elif fam.name == "poisson":
        off = np.log(np.maximum(off, 1e-6))
    every = list(range(C.shape[1]))
    for k in ks:
        rows = np.r_[tr_rows, _split(unit, held, k, seed, k_max)[0]]
        v_shown, v_scored = _split(unit, stand_in, k, seed + 1, k)
        v_rows = np.r_[fit_rows, v_shown]

        def held_loss(sz, cols, o=None):
            def loss(rank, l0, l1):
                m = IdentityModel(sz, rank, fam.name, l0, l1, seed).fit(
                    C[v_rows][:, cols], y[v_rows], w[v_rows], None if o is None else o[v_rows]
                )
                mu = m.predict(C[v_scored][:, cols], None if o is None else o[v_scored])
                return _loss(fam, y[v_scored], mu, w[v_scored])

            return loss

        rank, l0, l1 = 0, 1.0, 1.0
        if len(v_scored):
            rank, l0, l1 = _choose(held_loss(sizes, every), ranks if len(every) > 1 else (0,))
        m = IdentityModel(sizes, rank, fam.name, l0, l1, seed, restarts=2)
        mu = m.fit(C[rows], y[rows], w[rows]).predict(C[scored])
        out["loss"][(IDENTITY, k)] = _loss(fam, y[scored], mu, w[scored])
        out["rank"][k] = rank
        mu = _fit_predict(proto, X, y, w, rows, scored, fam)
        out["loss"][(DESCRIPTION, k)] = _loss(fam, y[scored], mu, w[scored])
        # one level per unit on top of the description's forecast
        lh = 1.0
        if len(v_scored):
            lh = _choose(held_loss(sizes[:1], [0], off), (0,), GRID + (100.0, 300.0))[1]
        m = IdentityModel(sizes[:1], 0, fam.name, lh).fit(C[rows][:, :1], y[rows], w[rows], off[rows])  # fmt: skip
        mu = m.predict(C[scored][:, :1], off[scored])
        out["loss"][(HYBRID, k)] = _loss(fam, y[scored], mu, w[scored])
    return out


def known_rows(X, y, shift, *, k=(1, 2), family="gaussian", partners="auto", ranks=(0, 1, 2),
               model=None, sample_weight=None, n_splits=5, n_repeats=1, level=0.95, tol=0.005,
               random_state=0, n_jobs=None):  # fmt: skip
    """Score a new unit from its description, from ``k`` of its own rows, and from both.

    Whole units are held out, as under the ledger's :class:`~transferledger.shifts.NewGroups`.
    For each ``k``, ``k`` rows of every held-out unit (a fixed random draw) join the training
    rows, and the unit's remaining rows are scored. The rows scored are the same at every
    ``k``: those left after the largest ``k``, so a unit needs more rows than that to count.

    Args:
        X: table or array of predictors.
        y: the target.
        shift: the :class:`~transferledger.shifts.NewGroups` whose groups are the units.
        k: the numbers of known rows to try. 0, nothing known, is always scored as well.
        family: ``"gaussian"``, ``"binomial"`` or ``"poisson"``.
        partners: what else a row is a cell of, for the identity model. A list of label arrays,
            of ``NewGroups`` shifts or of column names of ``X``; ``"auto"`` (default): one
            partner, each distinct row of the columns that change within a unit; or None: the
            identity model knows the unit only.
        ranks: the ranks the identity model may choose from (chosen, with its ridges, on a
            quarter of the training units treated as new ones with ``k`` rows known).
        model: the description's model, a scikit-learn estimator fitted to every column of
            ``X``. Default: a random forest of 500 trees.
        sample_weight: optional weight per row.
        n_splits: folds of units (each unit is held out once when there are fewer units).
        n_repeats: repeats of the deal of units into folds.
        level: coverage of the intervals (delete-one-unit jackknife, as in the ledger).
        tol: the smallest difference that counts in :meth:`KnownRows.compare`.
        random_state: seed for the folds and for the draw of the known rows.
        n_jobs: parallel workers over folds (joblib).

    Returns:
        :class:`KnownRows`.
    """
    from .ceiling import _partners
    from .ledger import _intervals

    if not isinstance(shift, NewGroups):
        raise TypeError("known_rows needs a NewGroups shift: its groups are the units")
    fam = get_family(family)
    frame = Design()._frame(X)
    n = len(frame)
    if len(shift) != n:
        raise ValueError(f"the shift covers {len(shift)} rows but X has {n}")
    y = np.asarray(y, float).ravel()
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
    ks = sorted({0} | {int(v) for v in np.atleast_1d(k)})
    if ks[0] < 0:
        raise ValueError("k counts known rows: it cannot be negative")
    labels, code = np.unique(shift.groups, return_inverse=True)
    code = code.ravel()
    if partners is None:
        C, sizes = code[:, None], [len(labels)]
    else:
        inside = [c for c in frame.columns if (frame[c].groupby(code).nunique() > 1).any()]
        C, sizes = _partners(partners, frame, inside, code)
    if (np.bincount(code) > ks[-1]).sum() < 2:
        raise ValueError(
            f"fewer than two units have more than {ks[-1]} rows: with that many rows known "
            "there is nothing left to score"
        )
    XN = Design().fit_transform(frame)
    proto = _forest(fam) if model is None else model

    tasks = []
    for r in range(n_repeats):
        perm = np.random.default_rng(random_state + r).permutation(len(labels))
        for held in np.array_split(perm, min(n_splits, len(perm))):
            tasks.append((held, random_state + 1000 * (r + 1) + int(held[0])))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fold)(C, sizes, XN, y, w, fam, held, ks, tuple(ranks), proto, seed)
        for held, seed in tasks
    )
    keys = list(results[0]["loss"])
    L = {key: np.zeros(n) for key in keys}
    base, count = np.zeros(n), np.zeros(n)
    for res in results:
        count[res["rows"]] += 1
        base[res["rows"]] += res["base"]
        for key in keys:
            L[key][res["rows"]] += res["loss"][key]
    seen = count > 0
    b = base[seen] / count[seen]
    L = {key: v[seen] / count[seen] for key, v in L.items()}
    _, unit_idx = np.unique(code[seen], return_inverse=True)
    rows = []
    for (name, kk), loss in L.items():
        p, lo, hi, _ = _intervals(unit_idx, loss[:, None], b, level)
        rows.append({"model": name, "k": kk, "skill": 1 - p[0], "lo": 1 - hi[0],
                     "hi": min(1.0, 1 - lo[0])})  # fmt: skip
    picks = [(kk, res["rank"][kk]) for res in results for kk in ks]
    tried = sorted(set(ranks) | {r for _, r in picks}) if C.shape[1] > 1 else [0]
    chosen = pd.DataFrame([{"k": kk, "rank": r, "fits": picks.count((kk, r))}
                           for kk in ks for r in tried])  # fmt: skip
    return KnownRows(
        skill=pd.DataFrame(rows), ranks=chosen, unit=shift.name.removeprefix("new "),
        scored=int(seen.sum()), units=int(unit_idx.max()) + 1, level=level, tol=tol,
        losses=L, base=b, unit_idx=unit_idx,
    )  # fmt: skip
