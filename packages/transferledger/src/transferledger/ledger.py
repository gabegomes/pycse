"""The transfer ledger: what a model, and each variable in it, is worth under each shift.

Everything is scored twice or more on held-out rows: under the *reference* (random folds, where
test cases resemble training cases) and under each named shift (a new group, a later time, a
range beyond the data). The unit of account is **skill**: the share of the baseline's loss a
model removes, where the baseline predicts the training mean. Skill 0 is the baseline; negative
is worse than knowing nothing.

Every number carries an interval, from leaving out the shift's units one at a time (whole
groups, when groups are held out), and verdicts are read from the intervals, so a variable whose evidence
is thin is reported as undetermined rather than assigned a side.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors

from ._data import Design
from .curves import get_family
from .model import PieceModel, fit_weights, linear_score
from .preflight import preflight
from .shifts import Reference, Shift

__all__ = ["transfer_ledger", "Ledger"]

BASELINE = "baseline (training mean)"
EQUATION = "equation"
CURVES = "curves"
RULE = "one rule"
RULE_FORMS = ("step", "window")


def _loss(fam, y, mu, w):
    if fam.name == "binomial":  # keep one confident miss from dominating the account
        mu = np.clip(mu, 1e-3, 1 - 1e-3)
    return w * fam.loss(y, mu)


def _predict(model, Xn, fam):
    if fam.name == "binomial" and hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(Xn))[:, 1]
    return np.asarray(model.predict(Xn), float).ravel()


def _fold(X, y, w, tr, te, proto, variants, extra, fam, blocks, rules=None):
    """Everything one train/test split contributes. ``variants`` maps a name to the shift the
    equation is chosen under, already restricted to the training rows (None: random folds).
    ``rules`` maps a rung name to a one-variable model scored beside the equation."""
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    ytr, yte, wtr, wte = y[tr], y[te], w[tr], w[te]
    out = {"rows": te, "loss": {}, "drop": {}, "selected": {}, "pred": {}}
    mu0 = np.full(len(te), np.average(ytr, weights=wtr))
    out["loss"][BASELINE] = _loss(fam, yte, mu0, wte)
    out["pred"][BASELINE] = mu0
    reference_model = None
    for name, shift in variants.items():
        m = clone(proto).set_params(select_on=shift).fit(Xtr, ytr, sample_weight=wtr)
        rung = EQUATION if name is None else f"{EQUATION}, chosen for {name}"
        mu = m.predict(Xte)
        out["loss"][rung], out["pred"][rung] = _loss(fam, yte, mu, wte), mu
        out["selected"][rung] = list(m.variables_)
        Xn_te = m.design_.transform(Xte)
        rung = CURVES if name is None else f"{CURVES}, tuned for {name}"
        mu = np.asarray(m.source_.predict(Xn_te), float)
        out["loss"][rung], out["pred"][rung] = _loss(fam, yte, mu, wte), mu
        if name is None:
            reference_model = m
        for label, rule in (rules or {}).items():
            one = clone(rule).set_params(select_on=shift).fit(Xtr, ytr, sample_weight=wtr)
            rung = label if name is None else f"{label}, chosen for {name}"
            mu = one.predict(Xte)
            out["loss"][rung], out["pred"][rung] = _loss(fam, yte, mu, wte), mu
            out["selected"][rung] = list(one.variables_)
    m = reference_model
    Xn_tr, Xn_te = m.design_.transform(Xtr), m.design_.transform(Xte)
    # what each variable of the reference equation adds: refit the weights without it
    C_tr, C_te, owners = m._columns(Xn_tr), m._columns(Xn_te), m._term_variables()
    full = out["loss"][EQUATION]

    def without(names):
        keep = [k for k, s in enumerate(owners) if not (s & names)]
        coef = fit_weights(C_tr[:, keep], ytr, wtr, fam)
        mu = m._limited(fam.mean(linear_score(C_te[:, keep], coef)))
        return _loss(fam, yte, mu, wte) - full

    for v in m.variables_:
        out["drop"][v] = without({v})
    out["drop_block"] = {b: without(set(names)) for b, names in blocks.items()}
    for name, est in extra.items():
        e = clone(est).fit(Xn_tr, ytr if fam.name != "binomial" else ytr.astype(int))
        mu = _predict(e, Xn_te, fam)
        out["loss"][name], out["pred"][name] = _loss(fam, yte, mu, wte), mu
    # how far each test row is from the nearest training row, over all varying columns
    sd = Xn_tr.std(axis=0)
    use = sd > 0
    if use.any():
        Ztr = (Xn_tr[:, use] - Xn_tr[:, use].mean(axis=0)) / sd[use]
        Zte = (Xn_te[:, use] - Xn_tr[:, use].mean(axis=0)) / sd[use]
        d = NearestNeighbors(n_neighbors=1).fit(Ztr).kneighbors(Zte)[0][:, 0]
        out["dist"] = d / np.sqrt(use.sum())
    else:
        out["dist"] = np.zeros(len(te))
    return out


def _intervals(unit_idx, columns, base, level):
    """Intervals for ``sum(column) / sum(base)`` from a delete-one-unit jackknife.

    Each unit (a group, when groups are held out) is left out in turn; the spread of the
    resulting ratios gives a standard error, and the interval uses Student's t with one fewer
    degrees of freedom than there are units. With four groups that is wide, as it should be,
    and nothing here depends on a random seed.

    Args:
        unit_idx: integer unit of each row.
        columns: ``(n, k)`` per-row quantities.
        base: ``(n,)`` per-row baseline loss.

    Returns:
        ``(point, lo, hi, share)`` arrays of length ``k``; ``share`` is the fraction of units
        whose own total is positive.
    """
    g = int(unit_idx.max()) + 1
    Q = np.zeros((g, columns.shape[1]))
    np.add.at(Q, unit_idx, columns)
    b = np.bincount(unit_idx, weights=base, minlength=g)
    point = Q.sum(axis=0) / b.sum()
    if g < 2:
        return (
            point,
            np.full_like(point, -np.inf),
            np.full_like(point, np.inf),
            (Q > 0).mean(axis=0),
        )
    loo = (Q.sum(axis=0)[None, :] - Q) / (b.sum() - b)[:, None]
    se = np.sqrt((g - 1) / g * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
    half = student_t.ppf(0.5 + level / 2, g - 1) * se
    return point, point - half, point + half, (Q > 0).mean(axis=0)


def _side(point, lo, hi, tol):
    """helps or hurts only when the interval excludes zero *and* the effect is at least ``tol``."""
    if lo > 0 and point >= tol:
        return "helps"
    if hi < 0 and point <= -tol:
        return "hurts"
    return "unclear"


def _verdict(ref, shifted):
    if ref == "helps":
        return {"helps": "transfers", "hurts": "does not transfer", "unclear": "undetermined"}[
            shifted
        ]
    return "helps only under the shift" if shifted == "helps" else "not established"


@dataclass
class Ledger:
    """The result of :func:`transfer_ledger`.

    Attributes:
        skill: one row per model rung and scheme: its skill and interval.
        contributions: one row per variable and scheme: the skill the reference equation loses
            when the variable is removed (and its weights refitted), with its interval, the share
            of units (groups, when groups are held out) for which removing it made things worse,
            and how often the variable was selected.
        verdicts: one row per variable, one column per shift: ``transfers`` (helps on the
            reference and under the shift), ``does not transfer`` (helps on the reference, hurts
            under the shift), ``undetermined`` (helps on the reference; under the shift the
            interval spans zero), ``helps only under the shift``, or ``not established`` (no
            clear benefit even on the reference; the numbers say whether it hurts).
        blocks, block_verdicts: the same two tables for named blocks of variables removed
            together, which is the right question when variables are near-duplicates and each
            can stand in for another.
        memorized: per shift, the reference skill the equation gives up when its variables must
            earn their place under that shift: what it knew only by having seen the cases.
        selection: how often each variable was selected, per way of choosing the equation.
        distance: per shift, one row per held-out unit: its mean distance to the nearest training
            row and each rung's mean loss there.
        distance_trend: per shift and rung, the rank correlation of loss with distance.
        models: the equations fitted to all rows, per way of choosing.
        predictions: per scheme, the held-out prediction of every row by every rung.
        preflight: the pre-check of the data (see :func:`~transferledger.preflight.preflight`).
        ceilings: with ``ceiling=True``, per shift that holds out groups, the
            :class:`~transferledger.ceiling.Ceiling`: whether the units differ at all once the
            other variables are known. Read it before a "does not transfer".
        losses, baselines: per scheme, the mean held-out loss of every row under every rung,
            and the baseline's loss on the same folds (a rung scored on fewer repeats has its
            own). :meth:`compare` reads them.
        units: per scheme, the unit of every row (the group, when groups are held out).
        family, level, n_splits, n_repeats, schemes, meta (rows, columns, units per scheme).
    """

    skill: pd.DataFrame
    contributions: pd.DataFrame
    verdicts: pd.DataFrame
    blocks: pd.DataFrame
    block_verdicts: pd.DataFrame
    memorized: pd.DataFrame
    selection: pd.DataFrame
    distance: dict
    distance_trend: pd.DataFrame
    models: dict
    predictions: dict
    family: str
    level: float
    n_splits: int
    n_repeats: int
    schemes: list = field(default_factory=list)
    preflight: object = None
    meta: dict = field(default_factory=dict)
    ceilings: dict = field(default_factory=dict)
    losses: dict = field(default_factory=dict)
    baselines: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    tol: float = 0.005

    @property
    def ladder(self):
        """Skill of every rung (rows) under every scheme (columns)."""
        rungs = list(dict.fromkeys(self.skill["rung"]))
        return self.skill.pivot(index="rung", columns="scheme", values="skill").loc[
            rungs, self.schemes
        ]

    def ladder_text(self, digits=3):
        """The ladder with intervals, as text cells."""
        s = self.skill.assign(
            cell=[f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]" for a, b, c in
                  zip(self.skill.skill, self.skill.lo, self.skill.hi)]
        )  # fmt: skip
        rungs = list(dict.fromkeys(s["rung"]))
        return s.pivot(index="rung", columns="scheme", values="cell").loc[rungs, self.schemes]

    def equation(self, shift=None):
        """The equation fitted to all rows, chosen on the reference (None) or for a shift."""
        return self.models[
            EQUATION if shift is None else f"{EQUATION}, chosen for {shift}"
        ].equation()

    def rule(self, shift=None, name=RULE):
        """The one-variable rule fitted to all rows (``rule=True``), chosen on the reference
        (None) or for a shift. ``name`` picks one when several rules were given."""
        key = name if shift is None else f"{name}, chosen for {shift}"
        if key not in self.models:
            raise KeyError(f"no {key!r}: run transfer_ledger(..., rule=True)")
        return self.models[key].equation()

    def compare(self, a, b, schemes=None, tol=None):
        """Does rung ``a`` earn its place over rung ``b``?

        The skill of ``a`` minus the skill of ``b`` under each scheme, with an interval from
        leaving out the scheme's units one at a time. The two rungs are scored on the same
        held-out rows, so the difference is far better determined than the two intervals of
        the ladder suggest when read side by side: what the rungs get wrong together cancels.

        Args:
            a, b: rung names, as in ``ladder.index``. A rule or an equation chosen for a shift
                has that shift in its name ("one rule, chosen for new ligand").
            schemes: the schemes to report. Default: all.
            tol: the smallest difference that counts. Default: the ledger's.

        Returns:
            one row per scheme: ``difference`` (positive: ``a`` is better), ``lo``, ``hi``,
            ``units``, ``units where a is better`` (the share of units whose own loss is lower
            under ``a``) and ``verdict``: ``a is better``, ``b is better`` or ``not told apart``.
        """
        if not self.losses:
            raise ValueError("this ledger was built without per-row losses")
        tol = self.tol if tol is None else tol
        rows = []
        for name in self.schemes if schemes is None else list(schemes):
            loss, base = self.losses[name], self.baselines[name]
            for rung in (a, b):
                if rung not in loss.columns:
                    raise KeyError(f"no rung {rung!r}; the rungs are {list(loss.columns)}")
            ok = (loss[[a, b]].notna().all(axis=1)).to_numpy()
            _, unit_idx = np.unique(np.asarray(self.units[name])[ok], return_inverse=True)
            g = int(unit_idx.max()) + 1

            def per_unit(v):
                return np.bincount(unit_idx, weights=v[ok], minlength=g)

            la, lb = per_unit(loss[a].to_numpy()), per_unit(loss[b].to_numpy())
            ba, bb = per_unit(base[a].to_numpy()), per_unit(base[b].to_numpy())
            point = lb.sum() / bb.sum() - la.sum() / ba.sum()
            row = {"scheme": name, "difference": point, "lo": -np.inf, "hi": np.inf, "units": g,
                   "units where a is better": float(np.mean(la < lb))}  # fmt: skip
            if g > 1:
                loo = (lb.sum() - lb) / (bb.sum() - bb) - (la.sum() - la) / (ba.sum() - ba)
                se = np.sqrt((g - 1) / g * np.sum((loo - loo.mean()) ** 2))
                half = student_t.ppf(0.5 + self.level / 2, g - 1) * se
                row["lo"], row["hi"] = point - half, point + half
            side = _side(point, row["lo"], row["hi"], tol)
            row["verdict"] = {"helps": "a is better", "hurts": "b is better",
                              "unclear": "not told apart"}[side]  # fmt: skip
            rows.append(row)
        out = pd.DataFrame(rows).set_index("scheme")
        out.attrs.update(a=a, b=b)
        return out

    def rungs_for(self, scheme):
        """The rungs that belong to one scheme, in ladder order, without the baseline.

        The one rule, the equation and the curves exist once per scheme ("equation, chosen for
        X"); under X the one made for X is kept and the others are left out. Extra models are
        the same under every scheme.
        """
        names = [r for r in self.ladder.index if r != BASELINE]
        out = []
        for r in names:
            made_for = r.partition(", chosen for ")[2] or r.partition(", tuned for ")[2]
            if made_for:
                if made_for == scheme:
                    out.append(r)
            elif scheme == self.schemes[0] or not any(
                n in (f"{r}, chosen for {scheme}", f"{r}, tuned for {scheme}") for n in names
            ):
                out.append(r)
        return out

    def standings(self, scheme=None, rung=None, tol=None):
        """Every other rung against one rung, under one scheme.

        Args:
            scheme: the reference or a shift. Default: the first shift.
            rung: the rung the others are measured against. Default: the equation chosen for
                that scheme.
            tol: as for :meth:`compare`.

        Returns:
            a table indexed by rung: its skill, the skill of ``rung`` minus its skill with a
            jackknife interval (see :meth:`compare`), and whether ``rung`` is "better", "worse"
            or "not told apart".
        """
        scheme = (self.schemes[1] if len(self.schemes) > 1 else self.schemes[0]) if scheme is None else scheme  # fmt: skip
        if scheme not in self.schemes:
            raise KeyError(f"no scheme {scheme!r}; the schemes are {self.schemes}")
        rungs = self.rungs_for(scheme)
        if rung is None:
            rung = next(r for r in rungs if r.startswith(EQUATION))
        words = {"a is better": "better", "b is better": "worse", "not told apart": "not told apart"}  # fmt: skip
        rows = []
        for other in rungs:
            if other == rung:
                continue
            c = self.compare(rung, other, schemes=[scheme], tol=tol).loc[scheme]
            rows.append({"rung": other, "skill": float(self.ladder.loc[other, scheme]),
                         "difference": c["difference"], "lo": c["lo"], "hi": c["hi"],
                         "verdict": words[c["verdict"]]})  # fmt: skip
        out = pd.DataFrame(rows, columns=["rung", "skill", "difference", "lo", "hi", "verdict"])
        out = out.set_index("rung")
        out.attrs.update(rung=rung, scheme=scheme, skill=float(self.ladder.loc[rung, scheme]))
        return out

    def brief(self):
        """What the ledger says, in a few plain lines per shift.

        For each shift: the skill of the equation chosen for it and whether that is told apart
        from the training mean; which other rungs it beats, loses to, or is not told apart
        from; the one rule, if asked for; and the variables by verdict.
        """
        pct = f"{100 * self.level:.0f} %"
        out = []
        for s in self.schemes[1:]:
            units = (self.meta or {}).get("units", {}).get(s)
            out.append(f"{s}" + (f" ({units} units held out in turn)" if units else "") + ":")
            eq = next(r for r in self.rungs_for(s) if r.startswith(EQUATION))
            row = self.skill[(self.skill.rung == eq) & (self.skill.scheme == s)].iloc[0]
            side = _side(row.skill, row.lo, row.hi, self.tol)
            says = {"helps": "better than the training mean",
                    "hurts": "worse than the training mean",
                    "unclear": "not told apart from the training mean"}[side]  # fmt: skip
            out.append(
                f"  {eq}: skill {row.skill:.3f} [{row.lo:.3f}, {row.hi:.3f}] ({pct}), {says}"
            )
            if self.losses:
                table = self.standings(s, eq)
                for verdict, label in (("better", "it is better than"), ("worse", "it is worse than"),
                                       ("not told apart", "it is not told apart from")):  # fmt: skip
                    names = [f"{r.partition(',')[0] if ', chosen for ' in r or ', tuned for ' in r else r}"
                             f" ({v.skill:.3f})" for r, v in table[table.verdict == verdict].iterrows()]  # fmt: skip
                    if names:
                        out.append(f"  {label}: {', '.join(names)}")
            for key in (k for k in self.models if k.endswith(f", chosen for {s}")
                        and not k.startswith(EQUATION)):  # fmt: skip
                lines = self.models[key].equation().split("\n")
                piece = next((ln.strip() for ln in lines if ln.strip().startswith("p0")), None)
                if piece:
                    out.append(f"  {key.partition(',')[0]}: {piece}")
            for frame, word in ((self.block_verdicts, "blocks"), (self.verdicts, "variables")):
                if len(frame) and s in frame.columns:
                    groups = frame[s].groupby(frame[s], sort=False).apply(lambda v: list(v.index))
                    out.append(f"  {word}: " + "; ".join(f"{k}: {', '.join(map(str, v))}"
                                                           for k, v in groups.items()))  # fmt: skip
        for name, top in (self.ceilings or {}).items():
            out.append(f"{name}: {top.state()}")
        return "\n".join(out)

    def summary(self):
        pct = f"{100 * self.level:.0f} %"
        with pd.option_context(
            "display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60
        ):
            c = self.contributions.assign(
                cell=[f"{a:+.3f} [{b:+.3f}, {d:+.3f}]" for a, b, d in
                      zip(self.contributions.contribution, self.contributions.lo, self.contributions.hi)]
            )  # fmt: skip
            order = list(dict.fromkeys(c["variable"]))
            wide = c.pivot(index="variable", columns="scheme", values="cell").loc[
                order, self.schemes
            ]
            parts = [
                f"Skill: share of the baseline's loss removed, on held-out rows ({self.n_splits} folds "
                f"x {self.n_repeats} repeats; {pct} intervals over units)",
                self.ladder_text().to_string(),
                "\nMemorized: reference skill given up when variables must earn their place under the shift",
                self.memorized.round(3).to_string(),
                "\nWhat each variable adds to the reference equation (skill lost when it is removed)",
                wide.to_string(),
                "\nVerdicts",
                self.verdicts.to_string(),
            ]
            if len(self.blocks):
                b = self.blocks.assign(
                    cell=[f"{a:+.3f} [{lo:+.3f}, {hi:+.3f}]" for a, lo, hi in
                          zip(self.blocks.contribution, self.blocks.lo, self.blocks.hi)]
                )  # fmt: skip
                names = list(dict.fromkeys(b["block"]))
                wide = b.pivot(index="block", columns="scheme", values="cell").loc[
                    names, self.schemes
                ]
                parts += ["\nBlocks of variables removed together", wide.to_string(),
                          self.block_verdicts.to_string()]  # fmt: skip
        for name, top in self.ceilings.items():
            parts += [f"\nDo the units differ? ({name})", top.verdict()]
        return "\n".join(parts)

    def __str__(self):
        return self.summary()

    def report(self, path=None, title="Transfer ledger"):
        """The ledger as one self-contained HTML page (charts, tables, verdicts, equations).

        Returns the HTML; with ``path`` also writes it there.
        """
        from .report import render

        page = render(self, title=title, preflight=self.preflight, ceilings=self.ceilings)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(page)
        return page

    def to_dict(self):
        """Every table and equation as plain Python data, ready for JSON."""

        def records(frame):
            return json.loads(frame.reset_index().to_json(orient="records", double_precision=6))

        return {
            "family": self.family, "level": self.level, "n_splits": self.n_splits,
            "n_repeats": self.n_repeats, "schemes": list(self.schemes), "meta": self.meta,
            "skill": records(self.skill), "contributions": records(self.contributions),
            "verdicts": records(self.verdicts), "blocks": records(self.blocks),
            "block_verdicts": records(self.block_verdicts), "memorized": records(self.memorized),
            "selection": records(self.selection),
            "distance_trend": records(self.distance_trend),
            "equations": {name: m.to_dict() for name, m in self.models.items()},
            "notes": list(self.preflight.warnings) if self.preflight is not None else [],
            **({"ceilings": {k: c.to_dict() for k, c in self.ceilings.items()}}
               if self.ceilings else {}),
            **({"standings": {s: records(self.standings(s)) for s in self.schemes[1:]}}
               if self.losses else {}),
        }  # fmt: skip

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)


def transfer_ledger(X, y, shifts, *, model=None, models=None, family="gaussian", sample_weight=None,
                    blocks=None, reference=None, rule=False, ceiling=False, n_splits=5,
                    n_repeats=5,
                    model_repeats=None, level=0.95, tol=0.005, random_state=0, n_jobs=None,
                    verbose=False):  # fmt: skip
    """Account for what an equation, and each variable in it, is worth under each shift.

    Args:
        X: a table (DataFrame) or array of predictors. Text columns are allowed.
        y: the target.
        shifts: a :class:`~transferledger.shifts.Shift`, or a list or ``{name: Shift}`` of them,
            defined over the rows of ``X`` (for example ``NewGroups(ligand, "new ligand")``).
        model: a :class:`~transferledger.model.PieceModel` to use as the prototype (its
            ``select_on`` is set by the ledger). Default: ``PieceModel(family=family)``.
        models: ``{name: estimator}`` of other models to score as extra rungs (they are fitted
            on the numeric design; a classifier's ``predict_proba`` is used for a 0/1 target).
        family: ``"gaussian"``, ``"binomial"`` or ``"poisson"``; sets the loss.
        sample_weight: optional weight per row.
        blocks: ``{name: [columns]}`` of variables to also remove together (for example all the
            descriptors of one component).
        reference: the reference scheme. Default: random folds with rows as units. The
            reference asks about new rows from the *same* groups, so its intervals are
            conditional on the groups at hand; pass ``Reference(n, units=groups)`` to ask about
            a new sample of groups instead.
        rule: True adds a rung below the equation: the best statement about one variable, a
            cut or a window ("active between 25 and 31"), chosen and scored like the equation
            ("one rule" on the reference, "one rule, chosen for X" under each shift). It is
            the model's settings with ``forms=("step", "window")``, one variable and no
            products; a variable with two values enters as a flag, one with too few distinct
            values for an edge as a line. Pass a :class:`~transferledger.model.PieceModel` to
            use other settings. When this rung keeps under a shift what the equation loses,
            the rule is the thing to carry to a new case, and the rest of the equation is
            detail of the cases seen. Pass ``{name: PieceModel}`` to score several statements
            side by side, each as a rung of its own name (for example a cut alone and a window
            alone), and :meth:`Ledger.compare` to ask whether one earns its place over another.
        ceiling: True runs :func:`~transferledger.ceiling.unit_ceiling` for every shift that
            holds out groups (``Ledger.ceilings``, the summary, the report and the JSON).
            ``"low rank"`` also scores its low-rank kind, with the other group shifts as the
            partners of each (or, with one group shift, each distinct row of the variables that
            change within a group).
        n_splits: folds per scheme. A group shift with fewer groups leaves one out at a time.
        n_repeats: repeats of schemes whose splits depend on a seed.
        model_repeats: score the extra ``models`` on this many repeats only (default: all).
            Set it to 1 when they are slow to fit; the equation rungs still use every repeat.
        level: coverage of the intervals.
        tol: the smallest skill change that counts. A variable "helps" (or "hurts") only when
            its interval excludes zero and the change is at least this large.
        random_state: seed for the folds.
        n_jobs: parallel workers over folds (joblib).

    Returns:
        :class:`Ledger`.
    """
    fam = get_family(family)
    frame = Design()._frame(X)
    n = len(frame)
    y = np.asarray(y, float).ravel()
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
    if isinstance(shifts, Shift):
        shifts = [shifts]
    if not isinstance(shifts, dict):
        shifts = {s.name: s for s in shifts}
    for name, s in shifts.items():
        if len(s) != n:
            raise ValueError(f"shift {name!r} covers {len(s)} rows but X has {n}")
    if reference is None:
        reference = Reference(n, stratify=y if fam.name == "binomial" else None)
    proto = clone(model) if model is not None else PieceModel(family=family)
    if proto.family != fam.name:
        raise ValueError(f"the model's family is {proto.family!r} but the ledger's is {fam.name!r}")
    extra = dict(models or {})
    if rule is True:
        rules = {RULE: clone(proto).set_params(forms=list(RULE_FORMS), max_variables=1,
                                               products=False)}  # fmt: skip
    elif rule is False or rule is None:
        rules = {}
    elif isinstance(rule, PieceModel):
        rules = {RULE: rule}
    elif isinstance(rule, dict) and rule and all(isinstance(r, PieceModel) for r in rule.values()):
        rules = {str(k): r for k, r in rule.items()}
    else:
        raise TypeError("rule must be True, False, a PieceModel or a dict of named PieceModels")
    reserved = (BASELINE, EQUATION, CURVES)
    for label, r in rules.items():
        if r.family != fam.name:
            raise ValueError(f"the rule's family is {r.family!r} but the ledger's is {fam.name!r}")
        if label.startswith(reserved) or label in extra or ", chosen for " in label:
            raise ValueError(f"{label!r} cannot name a rule: the name is taken by another rung")
    for label in rules:  # a name that begins another would claim its "chosen for" rungs
        if any(o != label and o.startswith(label + ", ") for o in rules):
            raise ValueError(f"rule names must not extend one another: {label!r}")
    rules = {label: clone(r) for label, r in rules.items()}
    blocks = {b: list(v) for b, v in (blocks or {}).items()}
    schemes = {"reference": reference, **shifts}

    def variants_for(tr):
        v = {None: None}
        for name, s in shifts.items():
            try:
                v[name] = s.subset(tr)
            except NotImplementedError:
                pass  # a custom splitter cannot be applied inside the training rows
        return v

    tasks = []
    for sname, s in schemes.items():
        for r in range(n_repeats if s.repeatable else 1):
            for tr, te in s.splits(n_splits, random_state + r):
                tasks.append((sname, tr, te, r))
    slow = n_repeats if model_repeats is None else model_repeats
    run = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)
    results = run(
        delayed(_fold)(
            frame,
            y,
            w,
            tr,
            te,
            proto,
            variants_for(tr),
            extra if r < slow else {},
            fam,
            blocks,
            rules,
        )
        for _, tr, te, r in tasks
    )

    found = list(dict.fromkeys(k for r in results for k in r["loss"]))
    rungs = (
        [BASELINE]
        + [k for r in rules for k in found if k == r or k.startswith(r + ", chosen for ")]
        + [k for k in found if k.startswith(EQUATION)]
        + [k for k in found if k.startswith(CURVES)]
        + [k for k in found if k in extra]
    )
    variables = list(dict.fromkeys(v for r in results for v in r["drop"]))
    skill_rows, contrib_rows, sides, distance, trend_rows, predictions = [], [], {}, {}, [], {}
    row_losses, row_baselines, row_units = {}, {}, {}
    block_rows, block_sides = [], {}
    reference_boot = None
    for sname, s in schemes.items():
        mine = [r for (name, _, _, _), r in zip(tasks, results) if name == sname]
        count = np.zeros(n)
        L = {k: np.zeros(n) for k in rungs}
        cnt = {k: np.zeros(n) for k in rungs}  # a rung scored on fewer repeats has its own count
        Lb = {k: np.zeros(n) for k in rungs}  # and its own baseline, from the same folds
        Dv = {v: np.zeros(n) for v in variables}
        Db = {b: np.zeros(n) for b in blocks}
        dist = np.zeros(n)
        pred = {k: np.zeros(n) for k in rungs}
        for r in mine:
            rows = r["rows"]
            count[rows] += 1
            dist[rows] += r["dist"]
            for k in rungs:
                if k in r["loss"]:
                    L[k][rows] += r["loss"][k]
                    pred[k][rows] += r["pred"][k]
                    cnt[k][rows] += 1
                    Lb[k][rows] += r["loss"][BASELINE]
            for v, d in r["drop"].items():
                Dv[v][rows] += d
            for b, d in r["drop_block"].items():
                Db[b][rows] += d
        seen = count > 0
        c = count[seen]
        _, unit_idx = np.unique(np.asarray(s.units())[seen], return_inverse=True)
        base = L[BASELINE][seen] / c
        for k in rungs:  # skill = 1 - loss / base, so the interval flips
            ck = cnt[k][seen]
            pk, lok, hik, _ = _intervals(
                unit_idx,
                (L[k][seen] / np.maximum(ck, 1))[:, None],
                Lb[k][seen] / np.maximum(ck, 1),
                level,
            )
            skill_rows.append(
                {"rung": k, "scheme": sname, "skill": 1 - pk[0], "lo": 1 - hik[0],
                 "hi": min(1.0, 1 - lok[0])}  # a loss cannot be negative, so skill stops at 1
            )  # fmt: skip
        cols = np.column_stack(
            [L[k][seen] / c for k in rungs[:1]]
            + [Dv[v][seen] / c for v in variables]
            + [Db[b][seen] / c for b in blocks]
        )
        point, lo, hi, share = _intervals(unit_idx, cols, base, level)
        for j, v in enumerate(variables):
            i = 1 + j
            contrib_rows.append(
                {
                    "variable": v,
                    "scheme": sname,
                    "contribution": point[i],
                    "lo": lo[i],
                    "hi": hi[i],
                    "units helped": share[i],
                }  # fmt: skip
            )
            sides[(v, sname)] = _side(point[i], lo[i], hi[i], tol)
        for j, b in enumerate(blocks):
            i = 1 + len(variables) + j
            block_rows.append(
                {
                    "block": b,
                    "scheme": sname,
                    "contribution": point[i],
                    "lo": lo[i],
                    "hi": hi[i],
                    "units helped": share[i],
                }  # fmt: skip
            )
            block_sides[(b, sname)] = _side(point[i], lo[i], hi[i], tol)
        if sname == "reference":
            reference_boot = (unit_idx, {k: L[k][seen] / c for k in rungs}, base)
        predictions[sname] = pd.DataFrame(
            {k: np.where(cnt[k] > 0, pred[k] / np.maximum(cnt[k], 1), np.nan) for k in rungs}
        )
        row_losses[sname] = pd.DataFrame(
            {k: np.where(cnt[k] > 0, L[k] / np.maximum(cnt[k], 1), np.nan) for k in rungs}
        )
        row_baselines[sname] = pd.DataFrame(
            {k: np.where(cnt[k] > 0, Lb[k] / np.maximum(cnt[k], 1), np.nan) for k in rungs}
        )
        row_units[sname] = np.asarray(s.units())
        # loss against distance to the training rows, per unit
        per_unit = pd.DataFrame({"unit": np.asarray(s.units())[seen], "distance": dist[seen] / c,
                                 **{k: L[k][seen] / np.maximum(cnt[k][seen], 1) for k in rungs}})  # fmt: skip
        per_unit = per_unit.groupby("unit").mean()
        distance[sname] = per_unit
        if len(per_unit) > 3 and per_unit["distance"].std() > 0:
            for k in rungs:
                trend_rows.append({"scheme": sname, "rung": k,
                                   "rank correlation": spearmanr(per_unit["distance"], per_unit[k]).statistic})  # fmt: skip

    skill = pd.DataFrame(skill_rows)
    contributions = pd.DataFrame(contrib_rows)
    # selection frequencies per way of choosing
    sel, names = {}, {}
    for r in results:
        for rung, chosen in r["selected"].items():
            sel.setdefault(rung, []).append(set(chosen))
            names.update(dict.fromkeys(chosen))  # in the order chosen: the same on every run
    names = list(names)
    selection = pd.DataFrame({rung: [np.mean([v in s for s in sets]) for v in names] for rung, sets in sel.items()},
                             index=pd.Index(names, name="variable"))  # fmt: skip
    if len(contributions):
        contributions["selected"] = contributions["variable"].map(selection[EQUATION])
        order = contributions[contributions.scheme == "reference"].sort_values(
            "contribution", ascending=False
        )
        contributions["variable"] = pd.Categorical(
            contributions["variable"], list(order["variable"])
        )
        contributions = contributions.sort_values(["variable", "scheme"]).reset_index(drop=True)
        contributions["variable"] = contributions["variable"].astype(str)
        variables = list(order["variable"])
    verdicts = pd.DataFrame(
        {
            name: [_verdict(sides[(v, "reference")], sides[(v, name)]) for v in variables]
            for name in shifts
        },
        index=pd.Index(variables, name="variable"),
    )
    block_table = pd.DataFrame(
        block_rows, columns=["block", "scheme", "contribution", "lo", "hi", "units helped"]
    )
    block_verdicts = pd.DataFrame(
        {
            name: [_verdict(block_sides[(b, "reference")], block_sides[(b, name)]) for b in blocks]
            for name in shifts
        },
        index=pd.Index(list(blocks), name="block"),
    )
    # memorized: reference skill of the reference-chosen equation minus that of the shift-chosen one
    unit_idx, Lref, base = reference_boot
    mem = []
    for name in shifts:
        rung = f"{EQUATION}, chosen for {name}"
        if rung in Lref:
            p, lo, hi, _ = _intervals(unit_idx, (Lref[rung] - Lref[EQUATION])[:, None], base, level)
            mem.append({"shift": name, "memorized": p[0], "lo": lo[0], "hi": hi[0]})
    memorized = (
        pd.DataFrame(mem).set_index("shift")
        if mem
        else pd.DataFrame(columns=["memorized", "lo", "hi"])
    )

    # the equations on all rows
    final = {EQUATION: clone(proto).set_params(select_on=None).fit(frame, y, sample_weight=w)}
    for name, s in shifts.items():
        try:
            s.subset(np.arange(n))
        except NotImplementedError:
            continue
        final[f"{EQUATION}, chosen for {name}"] = (
            clone(proto).set_params(select_on=s).fit(frame, y, sample_weight=w)
        )
    for label, one in rules.items():
        final[label] = clone(one).set_params(select_on=None).fit(frame, y, sample_weight=w)
        for name, s in shifts.items():
            if f"{EQUATION}, chosen for {name}" in final:
                final[f"{label}, chosen for {name}"] = (
                    clone(one).set_params(select_on=s).fit(frame, y, sample_weight=w)
                )
    ceilings = {}
    if ceiling:
        from .ceiling import unit_ceiling
        from .shifts import NewGroups

        if ceiling not in (True, "low rank"):
            raise ValueError("ceiling is True, False or 'low rank'")
        groups = {name: s for name, s in shifts.items() if isinstance(s, NewGroups)}
        for name, s in groups.items():
            partners = None
            if ceiling == "low rank":
                partners = [o for other, o in groups.items() if other != name] or "auto"
            ceilings[name] = unit_ceiling(
                frame,
                y,
                s,
                family=fam.name,
                partners=partners,
                sample_weight=w,
                level=level,
                random_state=random_state,
                n_jobs=n_jobs,
            )
    return Ledger(
        ceilings=ceilings, losses=row_losses, baselines=row_baselines, units=row_units, tol=tol,
        skill=skill, contributions=contributions, verdicts=verdicts, blocks=block_table,
        block_verdicts=block_verdicts, memorized=memorized,
        selection=selection, distance=distance,
        distance_trend=pd.DataFrame(trend_rows, columns=["scheme", "rung", "rank correlation"]),
        models=final, predictions=predictions, family=fam.name, level=level, n_splits=n_splits,
        n_repeats=n_repeats, schemes=list(schemes), preflight=preflight(frame, y, shifts),
        meta={"rows": n, "columns": frame.shape[1],
              "units": {name: int(len(np.unique(s.units()))) for name, s in schemes.items()}},
    )  # fmt: skip
