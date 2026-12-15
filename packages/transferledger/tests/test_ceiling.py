"""unit_ceiling: is there anything about a unit to explain?"""

import numpy as np
import pandas as pd
import pytest

from transferledger import NewGroups, unit_ceiling


def _table(effect, described, n_units=24, per=12, seed=0):
    """Units with a level of their own (``effect`` standard deviations) that a descriptor
    reproduces (``described``) or not."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), per)
    level = rng.normal(size=n_units)
    x = rng.normal(size=len(unit))
    desc = level + 0.05 * rng.normal(size=n_units) if described else rng.normal(size=n_units)
    y = 1.5 * x + effect * level[unit] + 0.3 * rng.normal(size=len(unit))
    return pd.DataFrame({"x": x, "descriptor": desc[unit]}), y, unit


def test_units_that_do_not_differ():
    X, y, unit = _table(effect=0.0, described=True)
    c = unit_ceiling(X, y, NewGroups(unit, "new site"))
    assert c.state() == "nothing to explain"
    assert c.captured() is None
    assert "No description of a site can be tested" in str(c)


def test_described_units():
    X, y, unit = _table(effect=1.0, described=True)
    c = unit_ceiling(X, y, NewGroups(unit, "new site"))
    assert c.state() == "units differ"
    assert c.described_by == ["descriptor"]
    assert c.ceiling().contribution > 0.2
    assert c.captured() > 0.8


def test_units_differ_but_the_description_misses_it():
    X, y, unit = _table(effect=1.0, described=False)
    c = unit_ceiling(X, y, NewGroups(unit, "new site"))
    assert c.state() == "units differ"
    assert c.captured() < 0.5
    assert set(c.skill.kind) == {"additive", "any"}


def test_yes_no_target_and_no_description():
    X, y, unit = _table(effect=1.5, described=True)
    yes = (y > np.median(y)).astype(float)
    c = unit_ceiling(X[["x"]], yes, NewGroups(unit, "new site"), family="binomial")
    assert c.state() == "units differ"
    assert c.described_by == [] and c.captured() is None


def test_needs_groups():
    X, y, unit = _table(effect=1.0, described=True)
    with pytest.raises(TypeError):
        unit_ceiling(X, y, None)


def test_thin_units_count_in_the_boosted_model():
    """Ten rows per unit: a tree ignores a category that thin, so the unit also enters as its
    cross-fitted level."""
    X, y, unit = _table(effect=1.5, described=False, n_units=40, per=10)
    yes = (y > np.median(y)).astype(float)
    c = unit_ceiling(X[["x"]], yes, NewGroups(unit, "new site"), family="binomial")
    row = c.adds[(c.adds.adds == "identity") & (c.adds.kind == "any")].iloc[0]
    assert row.contribution > 0.1


def _array(trait, n_units=24, n_partners=6, seed=0):
    """Every cell of units x partners. With ``trait`` a unit is good with half of the partners
    and poor with the other half, which no single level of the unit can say."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_partners)
    partner = np.tile(np.arange(n_partners), n_units)
    load = np.where(np.arange(n_partners) < n_partners // 2, 1.0, -1.0)
    level, hidden = rng.normal(size=n_units), rng.normal(size=n_units)
    y = 0.5 * partner + (hidden[unit] * load[partner] if trait else level[unit])
    y = y + 0.3 * rng.normal(size=len(unit))
    return pd.DataFrame({"partner": partner.astype(float)}), y, unit, partner


def test_no_partners_changes_nothing():
    X, y, unit, _ = _array(trait=False)
    c = unit_ceiling(X, y, NewGroups(unit, "new ligand"))
    assert set(c.skill.kind) == {"additive", "any"}
    assert c.ranks is None and c.rank() is None and "rank" not in c.to_dict()


def test_low_rank_finds_a_unit_that_is_two_numbers():
    X, y, unit, partner = _array(trait=True)
    c = unit_ceiling(X, y, NewGroups(unit, "new ligand"), partners=[partner], ranks=(0, 1))
    assert set(c.skill.kind) == {"additive", "any", "low rank"}
    assert c.state() == "units differ"
    assert c.ceiling().kind == "low rank" and c.ceiling().contribution > 0.4
    assert c.ceiling("additive").contribution < 0.1
    assert c.rank() == 1 and c.to_dict()["rank"] == 1
    assert "two numbers" in str(c)
    assert c.captured() is None  # nothing describes the unit here


def test_low_rank_agrees_with_a_level_when_a_unit_is_one_number():
    X, y, unit, partner = _array(trait=False)
    c = unit_ceiling(X, y, NewGroups(unit, "new ligand"), partners="auto", ranks=(0, 1))
    low, additive = c.ceiling("low rank"), c.ceiling("additive")
    assert abs(low.contribution - additive.contribution) < 0.05
    assert c.rank() == 0 and "one number" in c.verdict()


def test_partners_by_name_and_errors():
    X, y, unit, partner = _array(trait=True, n_units=12)
    c = unit_ceiling(X, y, NewGroups(unit, "new ligand"), partners="partner", ranks=(0, 1))
    assert c.rank() == 1
    with pytest.raises(ValueError, match="does not have"):
        unit_ceiling(X, y, NewGroups(unit, "new ligand"), partners=["missing"])
    with pytest.raises(ValueError, match="rows"):
        unit_ceiling(X, y, NewGroups(unit, "new ligand"), partners=[partner[:-1]])
    rough = X.assign(partner=np.random.default_rng(0).normal(size=len(X)))
    with pytest.raises(ValueError, match="name the partners"):
        unit_ceiling(rough, y, NewGroups(unit, "new ligand"), partners="auto")
