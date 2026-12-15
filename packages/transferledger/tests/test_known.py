"""known_rows: a description of a new unit against a few of its own rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from transferledger import NewGroups, known_rows


def _table(described, n_units=24, n_partners=8, seed=0):
    """Units with a level of their own that a descriptor reproduces (``described``) or not."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_partners)
    partner = np.tile(np.arange(n_partners), n_units)
    level = rng.normal(size=n_units)
    desc = level + 0.05 * rng.normal(size=n_units) if described else rng.normal(size=n_units)
    y = 0.4 * partner + 1.5 * level[unit] + 0.3 * rng.normal(size=len(unit))
    X = pd.DataFrame({"partner": partner.astype(float), "descriptor": desc[unit]})
    return X, y, unit


def test_a_measured_row_replaces_a_description_that_says_nothing():
    X, y, unit = _table(described=False)
    r = known_rows(X, y, NewGroups(unit, "new site"), k=(1, 2), model=Ridge(1.0), ranks=(0,))
    assert r.ks == [0, 1, 2] and r.unit == "site" and r.units == 24
    assert r.scored == 24 * (8 - 2)  # the rows left after the two that may be shown
    assert r.at("description", 0).skill < 0.35
    assert r.at("identity", 2).skill > r.at("identity", 1).skill > r.at("identity", 0).skill
    assert r.compare(("identity", 2), ("description", 0)).verdict == "a is better"
    assert r.worth() == 1
    assert "Break-even: 1 known row of a new site reaches" in str(r)
    assert set(r.to_dict()) == {"unit", "scored", "units", "worth", "skill", "ranks"}


def test_a_description_that_transfers_is_worth_rows():
    X, y, unit = _table(described=True)
    r = known_rows(X, y, NewGroups(unit, "new site"), k=(1,), model=Ridge(1.0), ranks=(0,))
    assert r.at("description", 0).skill > 0.9
    assert r.compare(("identity", 1), ("description", 0)).verdict == "b is better"
    assert r.worth() is None
    assert "No number of rows tried" in r.verdict()
    # with the description in hand, a level from one row has little left to add
    assert abs(r.compare(("description + level", 1), ("description", 0)).difference) < 0.05


def test_yes_no_target_with_the_unit_alone():
    X, y, unit = _table(described=False)
    yes = (y > np.median(y)).astype(float)
    from sklearn.linear_model import LogisticRegression

    r = known_rows(X, yes, NewGroups(unit, "new site"), k=(2,), family="binomial",
                   partners=None, model=LogisticRegression())  # fmt: skip
    assert set(r.ranks["rank"]) == {0}
    assert r.at("identity", 2).skill > r.at("identity", 0).skill + 0.1


def test_errors():
    X, y, unit = _table(described=True, n_units=6, n_partners=3)
    with pytest.raises(TypeError):
        known_rows(X, y, None)
    with pytest.raises(ValueError, match="nothing left to score"):
        known_rows(X, y, NewGroups(unit, "new site"), k=(3,))
    with pytest.raises(ValueError, match="negative"):
        known_rows(X, y, NewGroups(unit, "new site"), k=(-1,))
    r = known_rows(X, y, NewGroups(unit, "new site"), k=(1,), model=Ridge(1.0), ranks=(0,))
    with pytest.raises(KeyError):
        r.at("identity", 5)
    with pytest.raises(KeyError):
        r.compare(("identity", 5), ("description", 0))


@pytest.mark.slow
def test_default_model_is_a_forest():
    X, y, unit = _table(described=True, n_units=12, n_partners=5)
    r = known_rows(X, y, NewGroups(unit, "new site"), k=(1,))
    assert r.at("description", 0).skill > 0.5
