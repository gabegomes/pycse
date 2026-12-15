"""The ledger: skills, intervals, verdicts, blocks, memorized share."""

import numpy as np
import pandas as pd
import pytest

from transferledger import BeyondRange, NewGroups, PieceModel, preflight, transfer_ledger
from transferledger.ledger import _intervals


def grouped_data(n_groups=40, per=12, seed=0):
    """``x`` (per row) and ``z`` (a group property) carry real effects. Each group also has an
    offset of its own, unrelated to ``z``; ``label`` is a group property made of noise, which a
    flexible curve can use to look that offset up on rows of groups it has seen."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    x = rng.normal(size=len(g))
    z = rng.normal(size=n_groups)
    label = rng.normal(size=n_groups)
    offset = rng.normal(size=n_groups)
    offset = offset - np.polyval(np.polyfit(z, offset, 1), z)  # unrelated to z in this sample
    y = 1.5 * x + 1.5 * z[g] + 1.2 * offset[g] + 0.2 * rng.normal(size=len(g))
    X = pd.DataFrame({"x": x, "z": z[g], "label": label[g]})
    return X, y, g


@pytest.fixture(scope="module")
def ledger():
    X, y, g = grouped_data()
    return transfer_ledger(X, y, NewGroups(g, "new group"), blocks={"group properties": ["z", "label"]},
                           n_repeats=2)  # fmt: skip


def test_tables_have_every_rung_and_scheme(ledger):
    assert ledger.schemes == ["reference", "new group"]
    lad = ledger.ladder
    assert lad.index[0].startswith("baseline") and "equation, chosen for new group" in lad.index
    assert np.allclose(lad.iloc[0], 0.0, atol=1e-9)
    assert (ledger.skill.lo <= ledger.skill.skill + 1e-12).all() and (
        ledger.skill.skill <= ledger.skill.hi + 1e-12
    ).all()
    assert "Verdicts" in str(ledger) and list(ledger.memorized.index) == ["new group"]


def test_real_effects_transfer(ledger):
    v = ledger.verdicts["new group"]
    assert v["x"] == "transfers" and v["z"] == "transfers"
    assert ledger.ladder.loc["equation", "new group"] > 0.5


def test_memorizing_shows_up_and_choosing_under_the_shift_removes_it(ledger):
    lad = ledger.ladder
    # tuned on rows, the curves look the group offsets up through ``label``: best on the
    # reference, and they lose the most on new groups
    assert lad.loc["curves", "reference"] > lad.loc["equation", "reference"]
    assert lad.loc["curves", "reference"] - lad.loc["curves", "new group"] > 0.15
    assert (
        lad.loc["curves, tuned for new group", "new group"] > lad.loc["curves", "new group"] + 0.05
    )
    # the stand-in for group identity is not shown to transfer, and the equation chosen for
    # new groups leaves it out, at a cost on the reference: the memorized share
    assert ledger.verdicts.loc["label", "new group"] != "transfers"
    assert "label" not in ledger.models["equation, chosen for new group"].variables_
    assert ledger.memorized.loc["new group", "memorized"] > 0.02


def test_blocks_are_accounted_together(ledger):
    assert list(ledger.blocks.block.unique()) == ["group properties"]
    assert ledger.block_verdicts.shape == (1, 1)


def test_intervals_widen_with_fewer_units():
    rng = np.random.default_rng(0)
    cols, base = rng.normal(1.0, 1.0, size=(400, 1)), np.ones(400)
    _, lo_many, hi_many, _ = _intervals(np.arange(400) % 100, cols, base, 0.95)
    _, lo_few, hi_few, share = _intervals(np.arange(400) % 4, cols, base, 0.95)
    assert share[0] == 1.0
    assert (hi_few - lo_few)[0] > 1.3 * (hi_many - lo_many)[0]


def test_same_seed_same_ledger_and_extra_models_are_scored():
    from sklearn.linear_model import LinearRegression

    X, y, g = grouped_data(n_groups=12, per=10, seed=1)
    kw = dict(models={"linear": LinearRegression()}, n_repeats=1)
    a = transfer_ledger(X, y, NewGroups(g, "new group"), **kw)
    b = transfer_ledger(X, y, NewGroups(g, "new group"), **kw)
    pd.testing.assert_frame_equal(a.skill, b.skill)
    assert "linear" in a.ladder.index


def test_several_shifts_and_extrapolation_in_a_variable():
    X, y, g = grouped_data(n_groups=10, per=20, seed=2)
    L = transfer_ledger(X, y, {"new group": NewGroups(g, "new group"),
                               "larger x": BeyondRange(X.x, "high", 0.2, "larger x")}, n_repeats=1)  # fmt: skip
    assert L.schemes == ["reference", "new group", "larger x"]
    assert set(L.verdicts.columns) == {"new group", "larger x"}
    assert L.predictions["larger x"].notna().all(axis=1).mean() == pytest.approx(0.2, abs=0.01)


def test_binary_target():
    X, y, g = grouped_data(n_groups=20, per=10, seed=3)
    yb = (y > np.median(y)).astype(float)
    L = transfer_ledger(X, yb, NewGroups(g, "new group"), family="binomial", n_repeats=1)
    assert L.ladder.loc["equation", "reference"] > 0.2


def test_preflight_reports_group_properties_few_groups_and_duplicates():
    X, y, g = grouped_data(n_groups=5, per=20)
    X["x_copy"] = 2.0 * X.x + 1e-3
    pre = preflight(X, y, NewGroups(g, "new group"))
    assert pre.variables.loc["z", "values across groups (new group)"] == 5
    assert pd.isna(pre.variables.loc["x", "values across groups (new group)"])
    assert pre.shifts.loc["new group", "design"] == "each group left out once"
    assert len(pre.duplicates) == 1
    text = "\n".join(pre.warnings)
    assert "only 5 groups" in text and "rests on 5 points" in text and "near-duplicate" in text


def test_report_and_json(ledger, tmp_path):
    page = ledger.report(tmp_path / "ledger.html", title="Test ledger")
    assert page.startswith("<!doctype html>") and "<script" not in page
    for needle in [
        "Test ledger",
        "Models under each shift",
        "What was memorized",
        "transfers",
        "<svg",
    ]:
        assert needle in page
    assert (tmp_path / "ledger.html").read_text(encoding="utf-8") == page
    ledger.to_json(tmp_path / "ledger.json")
    import json

    d = json.loads((tmp_path / "ledger.json").read_text())
    assert d["schemes"] == ["reference", "new group"] and "equation" in d["equations"]
    assert d["meta"]["units"]["new group"] == 40


def test_extra_models_can_use_fewer_repeats():
    from sklearn.linear_model import LinearRegression

    X, y, g = grouped_data(n_groups=12, per=10, seed=1)
    L = transfer_ledger(X, y, NewGroups(g, "new group"), models={"linear": LinearRegression()},
                        n_repeats=2, model_repeats=1)  # fmt: skip
    row = L.skill.set_index(["rung", "scheme"]).loc[("linear", "new group")]
    assert np.isfinite(row.skill) and row.lo <= row.skill <= row.hi


def test_one_rule_rung_names_the_window_and_keeps_it_on_new_groups():
    """A window in a group property and a line in a row variable. The rule rung is the window
    alone: below the equation, and still there when whole groups are held out."""
    rng = np.random.default_rng(0)
    n_groups, per = 40, 10
    g = np.repeat(np.arange(n_groups), per)
    size = rng.uniform(20, 40, n_groups)
    x = rng.normal(size=len(g))
    y = 2.0 * ((size[g] > 25) & (size[g] < 31)) + 0.5 * x + 0.2 * rng.normal(size=len(g))
    X = pd.DataFrame({"size": size[g], "x": x, "noise": rng.normal(size=n_groups)[g]})
    L = transfer_ledger(X, y, NewGroups(g, "new group"), rule=True, n_repeats=1)
    lad = L.ladder
    assert list(lad.index[1:3]) == ["one rule", "one rule, chosen for new group"]
    assert lad.loc["one rule, chosen for new group", "new group"] > 0.3
    assert lad.loc["one rule", "reference"] < lad.loc["equation", "reference"]
    one = L.models["one rule, chosen for new group"]
    assert list(one.variables_) == ["size"] and one.pieces_[one.chosen_[0]].form == "window"
    assert "size" in L.rule("new group") and "W(size" in L.rule()
    assert L.selection.loc["size", "one rule, chosen for new group"] > 0.7
    assert "one rule" in L.report()


def test_no_rule_rung_unless_asked():
    X, y, g = grouped_data(n_groups=10, per=8, seed=4)
    L = transfer_ledger(X, y, NewGroups(g, "new group"), n_repeats=1)
    assert not any(k.startswith("one rule") for k in L.ladder.index)
    with pytest.raises(KeyError):
        L.rule()
    with pytest.raises(TypeError):
        transfer_ledger(X, y, NewGroups(g, "new group"), rule="window", n_repeats=1)


def test_several_rules_side_by_side_and_compare():
    """A window in a group property. A cut alone can keep only one of its two edges, and
    compare() says that the window earns its place over it on groups never seen."""
    rng = np.random.default_rng(0)
    n_groups, per = 40, 10
    g = np.repeat(np.arange(n_groups), per)
    size = rng.uniform(20, 40, n_groups)
    x = rng.normal(size=len(g))
    y = 2.0 * ((size[g] > 25) & (size[g] < 31)) + 0.5 * x + 0.2 * rng.normal(size=len(g))
    X = pd.DataFrame({"size": size[g], "x": x, "noise": rng.normal(size=n_groups)[g]})
    rules = {
        "one cut": PieceModel(forms=["step"], max_variables=1, products=False),
        "one window": PieceModel(forms=["window"], max_variables=1, products=False),
    }
    L = transfer_ledger(X, y, NewGroups(g, "new group"), rule=rules, n_repeats=1)
    lad = L.ladder
    assert list(lad.index[1:5]) == [
        "one cut", "one cut, chosen for new group", "one window", "one window, chosen for new group",
    ]  # fmt: skip
    a, b = "one window, chosen for new group", "one cut, chosen for new group"
    c = L.compare(a, b)
    assert list(c.index) == ["reference", "new group"] and c.loc["new group", "units"] == n_groups
    assert c.loc["new group", "verdict"] == "a is better" and c.loc["new group", "lo"] > 0
    assert np.isclose(
        c.loc["new group", "difference"], lad.loc[a, "new group"] - lad.loc[b, "new group"]
    )
    assert L.compare(b, a).loc["new group", "verdict"] == "b is better"
    same = L.compare("equation", "equation")
    assert (same["difference"] == 0).all() and (same["verdict"] == "not told apart").all()
    assert "W(size" in L.rule("new group", name="one window")
    assert "S((size" in L.rule(name="one cut")
    with pytest.raises(KeyError):
        L.compare("equation", "no such rung")
    with pytest.raises(KeyError):
        L.rule()  # no rung is called "one rule" here
    for bad in ({"equation": rules["one cut"]}, {"a": rules["one cut"], "a, b": rules["one cut"]}):
        with pytest.raises(ValueError):
            transfer_ledger(X, y, NewGroups(g, "new group"), rule=bad, n_repeats=1)


def test_standings_and_brief_put_the_equation_among_the_other_rungs():
    from sklearn.linear_model import LinearRegression

    X, y, g = grouped_data(n_groups=12, per=8, seed=2)
    L = transfer_ledger(X, y, NewGroups(g, "new group"), models={"line": LinearRegression()},
                        rule=True, n_repeats=1)  # fmt: skip
    assert L.rungs_for("reference") == ["one rule", "equation", "curves", "line"]
    assert L.rungs_for("new group") == ["one rule, chosen for new group",
                                        "equation, chosen for new group",
                                        "curves, tuned for new group", "line"]  # fmt: skip
    table = L.standings()  # the first shift, against the equation chosen for it
    assert table.attrs["rung"] == "equation, chosen for new group"
    assert list(table.index) == [
        "one rule, chosen for new group",
        "curves, tuned for new group",
        "line",
    ]
    assert set(table["verdict"]) <= {"better", "worse", "not told apart"}
    assert np.isclose(table.loc["line", "difference"],
                      L.ladder.loc["equation, chosen for new group", "new group"]
                      - L.ladder.loc["line", "new group"])  # fmt: skip
    on_reference = L.standings("reference", "curves")
    assert "equation" in on_reference.index and "curves" not in on_reference.index
    text = L.brief()
    assert text.startswith("new group (12 units held out in turn):")
    assert "equation, chosen for new group: skill" in text and "one rule: p0 = " in text
    assert "variables: " in text
    assert "new group" in L.to_dict()["standings"]
    with pytest.raises(KeyError):
        L.standings("no such shift")


def test_compare_with_a_rung_scored_on_fewer_repeats():
    """An extra model scored on one repeat is compared on its own folds' baseline."""
    from sklearn.linear_model import LinearRegression

    X, y, g = grouped_data(n_groups=12, per=8, seed=2)
    L = transfer_ledger(X, y, NewGroups(g, "new group"), models={"line": LinearRegression()},
                        n_repeats=2, model_repeats=1)  # fmt: skip
    c = L.compare("equation", "line")
    lad = L.ladder
    assert np.allclose(c["difference"], lad.loc["equation"] - lad.loc["line"])
    assert (c["lo"] <= c["difference"]).all() and (c["difference"] <= c["hi"]).all()


def test_ceiling_in_the_ledger_says_when_units_do_not_differ(tmp_path):
    # the site's property is in the table but the target does not depend on the site
    rng = np.random.default_rng(3)
    n_sites, per = 12, 20
    site = np.repeat(np.arange(n_sites), per)
    altitude = rng.uniform(0, 1, n_sites)[site]
    dose = rng.uniform(-1, 1, n_sites * per)
    X = pd.DataFrame({"dose": dose, "altitude": altitude})
    y = 2 * dose + 0.3 * rng.normal(size=len(dose))
    shifts = {"new site": NewGroups(site, "new site")}
    plain = transfer_ledger(X, y, shifts, n_repeats=1)
    assert plain.ceilings == {} and "ceilings" not in plain.to_dict()
    assert "Do the units differ" not in str(plain)
    ledger = transfer_ledger(X, y, shifts, n_repeats=1, ceiling=True)
    top = ledger.ceilings["new site"]
    assert top.state() == "nothing to explain" and top.described_by == ["altitude"]
    assert "Do the units differ? (new site)" in str(ledger) and "Nothing to explain" in str(ledger)
    assert ledger.to_dict()["ceilings"]["new site"]["state"] == "nothing to explain"
    page = ledger.report(tmp_path / "ledger.html")
    assert "Do the sites differ at all?" in page and "nothing to explain" in page
    pd.testing.assert_frame_equal(plain.skill, ledger.skill)


@pytest.mark.slow
def test_low_rank_ceiling_in_the_ledger(tmp_path):
    # a ligand that is good with half of the substrates and poor with the other half
    rng = np.random.default_rng(0)
    ligand, substrate = np.repeat(np.arange(20), 6), np.tile(np.arange(6), 20)
    trait = rng.normal(size=20)
    y = trait[ligand] * np.where(substrate < 3, 1.0, -1.0) + 0.3 * rng.normal(size=120)
    X = pd.DataFrame({"size": rng.normal(size=6)[substrate], "bulk": rng.normal(size=20)[ligand]})
    shifts = [NewGroups(ligand, "new ligand"), NewGroups(substrate, "new substrate")]
    ledger = transfer_ledger(X, y, shifts, n_repeats=1, ceiling="low rank")
    top = ledger.ceilings["new ligand"]
    assert top.ceiling().kind == "low rank" and top.rank() == 1
    assert ledger.to_dict()["ceilings"]["new ligand"]["rank"] == 1
    assert "low rank" in ledger.report(tmp_path / "ledger.html")
    with pytest.raises(ValueError, match="low rank"):
        transfer_ledger(X, y, shifts, n_repeats=1, ceiling="rank")
