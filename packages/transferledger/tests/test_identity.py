"""IdentityModel: a table from the identities of its units alone."""

import numpy as np
import pytest

from transferledger import IdentityModel


def _cells(n_units=30, n_partners=6, trait=1.0, noise=0.2, seed=0):
    """Every cell of units x partners: a level per unit, and a trait that helps with the first
    half of the partners and hurts with the second."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_partners)
    partner = np.tile(np.arange(n_partners), n_units)
    load = np.where(np.arange(n_partners) < n_partners // 2, 1.0, -1.0)
    level, hidden = rng.normal(size=n_units), rng.normal(size=n_units)
    score = 0.5 * partner + level[unit] + trait * hidden[unit] * load[partner]
    y = score + noise * rng.normal(size=len(unit))
    return np.column_stack([unit, partner]), [n_units, n_partners], y, rng


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_gradient_agrees_with_differences(family):
    rng = np.random.default_rng(1)
    sizes = [12, 5, 3]
    C = np.column_stack([rng.integers(n, size=150) for n in sizes])
    y = {"gaussian": rng.normal(size=150), "binomial": (rng.random(150) < 0.4).astype(float),
         "poisson": rng.poisson(2.0, 150).astype(float)}[family]  # fmt: skip
    m = IdentityModel(sizes, 2, family, 0.3, 0.3)
    th = 0.3 * rng.normal(size=1 + sum(sizes) * 3)
    args = (C, y, np.ones(150), 0.1 * rng.normal(size=150))
    g = m._objective(th, *args)[1]
    for i in range(0, len(th), 5):
        d = np.zeros_like(th)
        d[i] = 1e-6
        numeric = (m._objective(th + d, *args)[0] - m._objective(th - d, *args)[0]) / 2e-6
        assert abs(numeric - g[i]) < 1e-5 * max(1.0, abs(g[i]))


def test_a_trait_needs_rank_one():
    C, sizes, y, rng = _cells()
    hidden = rng.random(len(y)) < 0.25
    err = {}
    for rank in (0, 1):
        m = IdentityModel(sizes, rank, l0=0.1, l1=0.1, restarts=2).fit(C[~hidden], y[~hidden])
        err[rank] = np.mean((m.predict(C[hidden]) - y[hidden]) ** 2)
    assert err[1] < 0.4 * err[0]
    mean, levels, vectors = m.parts()
    assert [len(v) for v in levels] == sizes and vectors[0].shape == (sizes[0], 1)


def test_levels_only_is_enough_without_a_trait():
    C, sizes, y, rng = _cells(trait=0.0)
    hidden = rng.random(len(y)) < 0.25
    m = IdentityModel(sizes, 0, l0=0.1).fit(C[~hidden], y[~hidden])
    assert np.mean((m.predict(C[hidden]) - y[hidden]) ** 2) < 0.12


def test_a_unit_with_no_row_gets_the_partner_alone():
    C, sizes, y, _ = _cells(trait=0.0)
    new = C[:, 0] == 0
    m = IdentityModel(sizes, 1, l0=0.1, l1=0.1).fit(C[~new], y[~new])
    mean, levels, vectors = m.parts()
    assert levels[0][0] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(vectors[0][0], 0.0, atol=1e-4)


def test_yes_no_target_and_offset():
    C, sizes, y, _ = _cells(trait=0.0, noise=0.5)
    yes = (y > np.median(y)).astype(float)
    m = IdentityModel(sizes, 0, "binomial", l0=0.3).fit(C, yes)
    p = m.predict(C)
    assert p.min() >= 0 and p.max() <= 1 and np.mean((p > 0.5) == yes) > 0.85
    # an offset that already holds the partner's part leaves the partner levels near zero
    part = 0.5 * C[:, 1] - np.mean(0.5 * C[:, 1])
    with_offset = IdentityModel(sizes, 0, l0=0.1).fit(C, y, offset=part)
    assert np.abs(with_offset.parts()[1][1]).max() < 0.2
    assert np.allclose(with_offset.predict(C, offset=part).mean(), y.mean(), atol=0.05)


def test_sizes_must_match():
    with pytest.raises(ValueError):
        IdentityModel([3, 2]).fit(np.zeros((4, 3), int), np.zeros(4))
