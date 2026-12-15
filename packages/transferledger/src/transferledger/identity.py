"""A table from the identities of its units alone.

Many tables are arrays: each row is one cell of ligand x substrate, site x month, patient x
drug. :class:`IdentityModel` fits such a table with no variable at all. Every unit of every
component gets a level (what it adds whatever its partners are) and, at rank ``r``, ``r`` hidden
numbers; the score of a cell is the mean, the levels, and the dot products of the hidden vectors
of its units, pair of components by pair of components. With two components this is matrix
factorization; at rank 0 on a yes/no target it is the Rasch model of test theory; with more
components it is a factorization machine.

Such a model has nothing to say about a unit with no row in the table, so it is not a rung of
the ledger. It serves two questions the ledger cannot answer:

- how much a unit's identity holds, and in how many numbers
  (:func:`~transferledger.ceiling.unit_ceiling` with ``partners=``);
- what a few measured rows of a new unit are worth against its description
  (:func:`~transferledger.known.known_rows`).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .curves import get_family

__all__ = ["IdentityModel"]

#: the ridge strengths tried for the levels and for the hidden vectors
GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)


class IdentityModel:
    """score = mean + a level per unit + the sum, over pairs of components, of the dot product
    of the two units' hidden vectors (``rank`` numbers per unit).

    A gaussian target is standardized and fitted by least squares; a binomial one is fitted on
    the log-odds and a poisson one on the log of the mean. The levels carry a ridge ``l0`` and
    the hidden vectors a ridge ``l1``, so a unit with one row is pulled toward the mean rather
    than fitted to that row.

    Args:
        sizes: the number of units of each component.
        rank: hidden numbers per unit. 0: levels only. With one component there is no pair,
            and the rank has no effect.
        family: ``"gaussian"``, ``"binomial"`` or ``"poisson"``.
        l0: ridge on the levels.
        l1: ridge on the hidden vectors.
        seed: seed of the starting point (the fit is not convex above rank 0).
        restarts: starting points tried above rank 0; the best fit is kept.

    Attributes:
        theta_: the fitted parameters; :meth:`parts` unpacks them.
    """

    def __init__(self, sizes, rank=0, family="gaussian", l0=1.0, l1=1.0, seed=0, restarts=1):
        self.sizes, self.rank, self.family = [int(n) for n in sizes], int(rank), family
        self.l0, self.l1, self.seed, self.restarts = l0, l1, seed, restarts
        get_family(family)

    def _unpack(self, th):
        k, a, U = 1, [], []
        for n in self.sizes:
            a.append(th[k : k + n])
            k += n
        for n in self.sizes:
            U.append(th[k : k + n * self.rank].reshape(n, self.rank))
            k += n * self.rank
        return th[0], a, U

    def _score(self, th, C):
        mu, a, U = self._unpack(th)
        eta = mu + sum(a[m][C[:, m]] for m in range(len(a)))
        V = [U[m][C[:, m]] for m in range(len(U))]
        S = sum(V) if self.rank else None
        if self.rank and len(V) > 1:
            eta = eta + 0.5 * ((S**2).sum(axis=1) - sum((v**2).sum(axis=1) for v in V))
        return eta, V, S

    def _objective(self, th, C, z, w, off):
        eta, V, S = self._score(th, C)
        eta = eta + off
        if self.family == "binomial":
            f = np.sum(w * (np.logaddexp(0, eta) - z * eta))
            g = w * (0.5 * (1 + np.tanh(0.5 * eta)) - z)
        elif self.family == "poisson":
            mean = np.exp(np.clip(eta, -30, 30))
            f = np.sum(w * (mean - z * eta))
            g = w * (mean - z)
        else:
            f = 0.5 * np.sum(w * (eta - z) ** 2)
            g = w * (eta - z)
        _, a, U = self._unpack(th)
        grad = [np.array([g.sum()])]
        for m, n in enumerate(self.sizes):
            grad.append(np.bincount(C[:, m], g, minlength=n) + 2 * self.l0 * a[m])
            f += self.l0 * np.sum(a[m] ** 2)
        for m, n in enumerate(self.sizes):
            G = np.zeros((n, self.rank))
            if self.rank and len(self.sizes) > 1:
                D = S - V[m]
                for r in range(self.rank):
                    G[:, r] = np.bincount(C[:, m], g * D[:, r], minlength=n)
            grad.append((G + 2 * self.l1 * U[m]).ravel())
            f += self.l1 * np.sum(U[m] ** 2)
        return f, np.concatenate(grad)

    def fit(self, C, y, sample_weight=None, offset=None):
        """Fit to the cells given.

        Args:
            C: ``(n, components)`` integer codes, ``C[i, m]`` in ``range(sizes[m])``.
            y: the target of each row.
            sample_weight: optional weight per row.
            offset: a score that is given and not fitted (the forecast of another model): on
                the scale of the target for a gaussian family, of the log-odds for a binomial
                one, of the log of the mean for a poisson one.
        """
        C = np.asarray(C, int).reshape(len(y), -1)
        if C.shape[1] != len(self.sizes):
            raise ValueError(f"C has {C.shape[1]} columns but sizes names {len(self.sizes)}")
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        off, start = 0.0, 0.0
        if self.family == "gaussian":
            y = y if offset is None else y - offset
            self.loc_ = np.average(y, weights=w)
            self.scale_ = np.sqrt(np.average((y - self.loc_) ** 2, weights=w)) or 1.0
            z = (y - self.loc_) / self.scale_
        else:
            self.loc_, self.scale_, z = 0.0, 1.0, y
            off = 0.0 if offset is None else offset
            if self.family == "poisson" and offset is None:
                start = float(np.log(max(np.average(y, weights=w), 1e-6)))
        n_levels, best = sum(self.sizes), None
        interacts = self.rank and len(self.sizes) > 1
        for s in range(self.restarts if interacts else 1):
            th = np.zeros(1 + n_levels * (1 + self.rank))
            th[0] = start
            if self.rank:  # the hidden vectors start small and random: zero is a saddle point
                first = np.random.default_rng(self.seed + s).normal(size=n_levels * self.rank)
                th[1 + n_levels :] = 0.1 * first
            res = minimize(self._objective, th, args=(C, z, w, off), jac=True, method="L-BFGS-B",
                           options={"maxiter": 2000, "maxfun": 4000})  # fmt: skip
            if best is None or res.fun < best.fun:
                best = res
        self.theta_ = best.x
        return self

    def predict(self, C, offset=None):
        """The mean of the target in each cell (a probability for a binomial family). A unit
        with no row in the fit has a level and hidden numbers of zero."""
        C = np.asarray(C, int).reshape(-1, len(self.sizes))
        eta = self._score(self.theta_, C)[0]
        off = 0.0 if offset is None else offset
        if self.family == "binomial":
            return 0.5 * (1 + np.tanh(0.5 * (eta + off)))
        if self.family == "poisson":
            return np.exp(np.clip(eta + off, -30, 30))
        return self.loc_ + self.scale_ * eta + off

    def parts(self):
        """``(mean, levels per component, hidden vectors per component)``, on the scale the
        model was fitted on (standard deviations of a gaussian target, log-odds, log mean)."""
        return self._unpack(self.theta_)


def _codes(labels):
    """Integer codes of several label arrays: ``(C, sizes, levels)``."""
    coded = [np.unique(np.asarray(v), return_inverse=True) for v in labels]
    C = np.column_stack([c[1].ravel() for c in coded])
    return C, [len(c[0]) for c in coded], [c[0] for c in coded]


def _choose(held, ranks, grid=GRID, z=2.0):
    """The rank and the two ridges chosen on held-out rows.

    ``held(rank=, l0=, l1=)`` returns the loss of each held-out row, in the same order at every
    call. The ridge of the levels is chosen at rank 0 and kept; each higher rank then gets its
    own ridge for the hidden vectors. A higher rank is taken only when it lowers the held-out
    loss by more than ``z`` standard errors of the row-by-row difference: "a unit is two
    numbers" is a claim about the table, and noise alone should not make it.

    Returns:
        ``(rank, l0, l1)``.
    """
    at0 = {v: held(rank=0, l0=v, l1=1.0) for v in grid}
    l0 = min(at0, key=lambda v: at0[v].sum())
    best = (at0[l0], 0, 1.0)
    for R in sorted(r for r in ranks if r > 0):
        at = {v: held(rank=R, l0=l0, l1=v) for v in grid}
        l1 = min(at, key=lambda v: at[v].sum())
        gain = best[0] - at[l1]
        if gain.mean() > z * gain.std(ddof=1) / np.sqrt(len(gain)):
            best = (at[l1], R, l1)
    return best[1], l0, best[2]


def _tuned(C, sizes, y, w, family, ranks, seed, n_inner=3, z=2.0):
    """An identity model with its rank and ridges chosen on inner folds of the rows given,
    then fitted to all of them."""
    from .ledger import _loss

    fam = get_family(family)
    perm = np.random.default_rng(seed).permutation(len(y))
    inner = [(np.setdiff1d(np.arange(len(y)), p), p) for p in np.array_split(perm, n_inner)]

    def held(rank, l0, l1):
        rows = []
        for tr, te in inner:
            m = IdentityModel(sizes, rank, family, l0, l1, seed).fit(C[tr], y[tr], w[tr])
            rows.append(_loss(fam, y[te], m.predict(C[te]), w[te]))
        return np.concatenate(rows)

    if C.shape[1] < 2:
        ranks = (0,)  # one component: no pair, no interaction
    rank, l0, l1 = _choose(held, ranks, z=z)
    return IdentityModel(sizes, rank, family, l0, l1, seed, restarts=2).fit(C, y, w)
