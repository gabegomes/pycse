# CLAUDE.md - Project Guide for AI Assistants

This file provides context for Claude and other AI assistants working with this codebase.

## Project Overview

**pycse** (Python Computations in Science and Engineering) is a Python library for scientific computing and engineering calculations. It provides:

- Regression and curve fitting with confidence intervals
- ODE solving with units support
- Machine learning models (sklearn-compatible)
- JAX-based neural networks
- Design of experiments utilities

**Version**: see `version` in `pyproject.toml` (single source of truth; `pycse.__version__` reads the installed metadata)
**Python**: >=3.12
**License**: GPL-3.0-or-later

## Directory Structure

```
pycse/
├── src/pycse/           # Main source code
│   ├── PYCSE.py         # Core regression functions (regress, nlinfit, etc.)
│   ├── cli.py           # `pycse` CLI (launch, mcp, skill)
│   ├── skill/           # Claude Code skill: SKILL.md + reference/*.md
│   ├── beginner.py      # Beginner-friendly utilities
│   ├── utils.py         # General utilities
│   ├── sklearn/         # sklearn-compatible ML models
│   │   ├── kan.py       # Kolmogorov-Arnold Networks
│   │   ├── jax_*.py     # JAX-based neural networks
│   │   ├── dpose.py     # Shallow ensemble with uncertainty
│   │   ├── zenn/        # Zentropy-enhanced neural networks
│   │   ├── tests/       # active_learning and zenn tests (also in testpaths)
│   │   └── ...
│   ├── tests/           # Main test suite
│   └── examples/        # Example notebooks
├── pycse-jb/            # Jupyter Book documentation (primary docs)
├── pycse-channel/       # YouTube companion materials
├── explainer/           # Sources of the explainer page for the KAN notebooks and transferledger
├── archive/             # Legacy org-mode documentation
├── data/                # Example data files
├── docker/              # Docker development environment
└── .github/workflows/   # CI configuration
```

## Development Setup

```bash
# Create virtual environment and install
uv venv
uv pip install -e ".[test]"

# Or with pip
pip install -e ".[test]"
```

## Testing

See `TESTING.md` for comprehensive testing documentation.

### Quick Commands

```bash
# Fast tests only (recommended for development, ~10 seconds)
pytest -m "not slow"

# All tests
pytest

# Slow tests only (ML/training, ~40 minutes)
pytest -m "slow"

# With coverage
pytest -m "not slow" --cov=src/pycse --cov-report=term-missing

# Parallel execution
pytest -m "not slow" -n auto

# Specific test file
pytest src/pycse/tests/test_pycse.py -v
```

### Test Markers

- `@pytest.mark.slow` - ML/training tests (>1 second)
- Use `pytestmark = pytest.mark.slow` for entire modules

### CI Workflows

- **pycse-tests.yaml** - Fast tests on every push/PR (~2 min)
- **pycse-tests-slow.yaml** - Slow tests on release tags (`v*`) or manual dispatch (~40 min)

## Code Style

- **Linter**: Ruff (configured in pyproject.toml)
- **Line length**: 100 characters
- **Target**: Python 3.12+

```bash
# Run linter
ruff check src/pycse

# Fix auto-fixable issues
ruff check --fix src/pycse
```

## Key Modules

### Core (`src/pycse/PYCSE.py`)
- `regress()` - Linear regression with confidence intervals
- `polyfit()` / `polyval()` - Polynomial fits with intervals
- `predict()` - Prediction intervals for linear fits
- `nlinfit()` - Nonlinear curve fitting
- `nlpredict()` - Prediction intervals for nonlinear fits
- `ivp()` - ODE initial value problems (`solve_ivp` with defaults)
- Prediction intervals (`yint`) have shape `(n, 2)`: lower, upper

### sklearn Models (`src/pycse/sklearn/`)
All models follow sklearn's estimator API (fit/predict/score). Public names are
lazily exported from `pycse.sklearn` (the `_LAZY` table in `sklearn/__init__.py`).

- `KAN`, `KANLLPR` - Kolmogorov-Arnold Networks
- `JAXMonotonicRegressor` - Monotonic neural networks (JAX)
- `JAXPeriodicRegressor` - Periodic neural networks (JAX)
- `JAXICNNRegressor` - Input-convex neural networks (JAX)
- `DPOSE` - Shallow ensemble with uncertainty
- `KfoldNN` - K-fold neural network ensemble
- `LLPRRegressor`, `NNBR`, `NNGMM`, `LeafModelRegressor`, `LinearRegressionUQ`
- `SISSO`, `SISSOEnsemble` - Symbolic regression (optional `sisso` extra)
- `ZENNRegressor`, `ZENNClassifier` - Zentropy-enhanced neural networks
- `ActiveLearner` - Active learning loop (`active_learning.py`)

### Interpretation pipeline (`src/pycse/sklearn/kan_interpret.py`)
Shared by the chemistry example notebooks; imported directly (not via the `_LAZY` table,
which is for estimators).
- `cv_compare()` - several models on identical repeated folds, scaler refit per fold, with a
  paired Wilcoxon test of one model against the best of the others; `groups=` holds out whole
  molecules per fold (does it work on a ligand it never saw?)
- `prune_collinear()` - keep one descriptor per group correlated above a threshold, so an
  effect is not split between interchangeable columns
- `accumulated_local_effects()` / `accumulated_local_effects_cv()` - the default curve
  reading: moves a descriptor only within reactions already near each value, so correlated
  descriptors do not make the model extrapolate; plus the envelope of per-fold refits
- `partial_effects()` / `partial_effects_cv()` - the older reading (other descriptors at their
  mean), kept for comparison
- `accumulated_local_effects_2d()` / `plot_interaction()` - the interaction of a descriptor
  pair alone (second-order ALE, double-centered; exactly zero for an additive model)
- `transitions()` - where a curve rises to and falls from its maximum, interpolated between
  grid points (the location of a step or of a window's edges)
- `classify_shape()` / `shape_table()` - Linear, Step, Saturating, Monotone, U-shaped,
  Inverted U, Window, Gap, Constant or Complex, by template fit against an explicit criterion
- `threshold_rules()` - best single cut per descriptor, class-balanced, scored by balanced
  accuracy against the majority baseline
- `sensitivity()`, `plot_partial_effect()`, `plot_fold_scores()`

### transferledger (`packages/transferledger/`)
A standalone, field-neutral package (own `pyproject.toml`, README and tests; core depends only on
numpy, scipy, pandas, scikit-learn; no import of pycse except the optional KAN curve source). It
replaced `pycse.sklearn.kan_symbolic`. Install with `pip install -e packages/transferledger`
(extras: `kan`, `pysr`, `sympy`, `baselines`); it is not a dependency of pycse. It needs
scikit-learn 1.6 or later (shuffled group folds). CI also runs its tests at the lowest declared
versions, so keep the lower bounds in its `pyproject.toml` true.
- `PieceModel` - the equation of named pieces. Curve source `"spline"` (default: penalized
  additive splines, exact and repeatable), `"kan"`, or any object with `fit`/`curves`. Families
  gaussian, binomial, poisson. Tables in, text columns, sample weights; missing values are an
  error. `select_on=<Shift>` chooses variables under that shift; shapes are refit inside each
  selection fold and a variable needs `min_evidence` standard errors over the shift's units.
  A product may bring in its second variable; with a product in, its two variables' forms are
  chosen again by held-out loss (`rematch`); a simpler form replaces a variable's form when it
  costs less than `min_gain` of held-out skill (`simplify`). `products="pysr"` adds a PySR
  expression of the pieces. `equation()`, `terms_`, `components(X)`, `support(X)`; `save`/`load`, `to_latex`,
  `to_python` (numpy-only source), `to_sympy`
- shifts (`shifts.py`): `NewGroups` (leave-one-out when few; `.from_clusters`), `ForwardInTime`,
  `BeyondRange`, `Splitter`, and `Reference` (random folds)
- `transfer_ledger(X, y, shifts, ...)` - repeated folds; skill = share of the baseline's loss
  removed; delete-one-unit jackknife intervals; per-variable and per-block verdicts (transfers,
  does not transfer, undetermined, ...); memorized share; several shifts at once
  `ledger.report(path)` writes a self-contained HTML page; `to_json` every table
  `rule=True` adds a "one rule" rung below the equation (the best cut or window in one
  variable, chosen and scored like the equation; `ledger.rule(shift)`). Opt-in: it changes no
  existing table
  `ceiling=True` runs `unit_ceiling` for each `NewGroups` shift and puts it in the summary,
  the report ("Do the units differ at all?") and the JSON (`ledger.ceilings`). Opt-in too
  `rule={name: PieceModel(...)}` gives several rule rungs on the same folds (one cut against
  one window in `KAN_Field_Baselines`)
- `ledger.compare(a, b)` - the skill of rung `a` minus the skill of rung `b` on the rows both
  were scored on, with the same jackknife interval; "not told apart" when the interval
  includes zero or the difference is under `tol` (0.005). `ledger.standings(scheme, rung)`
  does it for every other rung, `ledger.rungs_for(scheme)` lists the rungs of a shift and
  `ledger.brief()` says the result in sentences. A higher skill alone is not "better": say
  better only when `compare` does
- `field_baselines(family)` (`baselines.py`) - the models the field already uses, as
  scikit-learn estimators for `transfer_ledger(models=...)`: threshold analysis
  (`ThresholdRule`), linear model, random forest, explainable boosting machine without and
  with pairs (`interpret-core`, extra `baselines`) and SISSO (`pycse[sisso]`).
  `baseline_status()` says which optional ones are missing; a missing one is left out. In
  `KAN_Field_Baselines` the best of these is better than the equation in 8 of 14 shifts and
  not told apart from it in 6; in none is the equation better. The equation is the short,
  testable rung, not the most accurate one: do not describe it as the best predictor
- `preflight()` - distinct values, group-level variables, variance between groups, duplicates
- `unit_ceiling(X, y, NewGroups(...))` (`ceiling.py`) - on random folds (every unit seen), what
  the unit's identity adds over the variables that change within a unit (additive curves, and
  gradient boosting where a unit may change how the others act), and how much of that the
  unit's description reaches. `state()` is "units differ" or "nothing to explain"; the second
  means no description of the unit can be tested on the table (the Ni C-N couplings of the
  outside test: +0.001). Run it before reading a "does not transfer"
  `partners="auto"` (or labels, shifts, column names; 0.4.0) adds a third reading, "low rank":
  an `IdentityModel` (`identity.py`: a level and a hidden vector per unit and per partner, no
  descriptor; gaussian, binomial, poisson) fitted to the labels alone. `Ceiling.rank()` is the
  number of traits a unit needs beyond a level: 0 for the phosphines, 1 for a ligand's |ee|
  (+0.359 where the two other readings give +0.125 and +0.112). A higher rank is taken only
  when its held-out gain exceeds two standard errors; a plain minimum chose rank 1 or 2 on
  tables that are levels only, so do not relax it. `transfer_ledger(ceiling="low rank")` passes
  the other `NewGroups` shifts as partners. Without partners nothing of 0.3.0 changes. The
  identity model cannot score an unmeasured unit and is not a rung of the ledger
- `known_rows(X, y, NewGroups(...), k=(1, 2))` (`known.py`, 0.4.0) - whole units held out, k
  rows of each put back, the rest scored: the description alone (a forest), the identity model
  alone, and the description plus a level fitted from the known rows. `compare((model, k),
  (model, k))` uses the ledger's interval on the same rows; `worth()` is the fewest known rows
  at which identity alone reaches the description's point skill (a break-even of point
  values: say "better" only from `compare`). On the aryl halides one measured reaction (0.594)
  replaces a description that does not transfer (0.159 [-0.243, 0.560])
- The iterated fit (binomial, poisson) in `curves.py` and `model.fit_weights` shortens a step
  that would raise the penalized deviance. Full steps alternated between two bad fits on
  nearly separated yes/no targets (found on the outside test); do not remove the step control.
  A shortened step that gains nothing ends the fit (0.2.1): without that, a condition that
  never gives product kept the fit creeping to its limit of 200 steps, ten times slower.
  `tests/test_curves.py::test_separated_yes_no_fit_does_not_overshoot` holds it
- `learning_curve(X, y, NewGroups(...))` (`learning.py`) - skill on unseen units against the
  number of units trained on; `state()` is "nothing yet" or "established", `floor()` the skill
  more units are expected to keep. It forecasts nothing: `backtest()` (measure on part of the
  units, then reveal the rest) showed that a curve at zero cannot be extended and that no
  extension is right in both directions; `extend()` exists only to repeat that check. Do not
  add a forecast without a backtest that supports it
- `detectable(X, y, NewGroups(...))` (`detection.py`) - plants a unit property that captures a
  known share of the unit-to-unit variance (trend or peak; the target is never simulated) and
  counts how often the analysis admits it: `floor(shape)` (read off the measured rates) and
  `needed(share, shape)` (from a probit law in `sqrt((units - 2) share / (1 - share))`, the
  evidence for a correlation of that strength; a three-parameter law in log units was
  unstable and extrapolated worse). `needed` is an estimate, not a bound: checked on the
  phosphines it asked for 0.7 to 1.2 times the ligands that were enough for a trend and 1.5
  to 2.3 times for a peak; on an outside table it was enough in 6 of 12 comparisons and its
  rates for a trend were too high by 0.07 to 0.11 (repaired fit; 8 of 15 as first scored); fitted
  on 13 ligands it was of no use. Choosing the next
  units by farthest-point selection was tried and was no better than chance, so no such
  helper is offered
- `forms.py`: `register_form(Form(...))` adds a form; matching is grid plus exact linear solve.
  A rule that accepted a form within 1.5 standard errors of the curve was tried and dropped: on
  a yes/no target it let a V stand in for a window (the curve's noise says nothing about
  whether a shape predicts); held-out rows decide instead
- `cli.py`: `transferledger run|preflight|fit|ledger|plan|predict|truth` on CSV/TSV/Parquet
  files. `plan --partner COL` (or `auto`) gives the low-rank ceiling and `plan --known 1 2`
  runs `known_rows`. `transferledger run table.csv --target yield --group ligand` does the whole analysis
  of a new table (pre-check, ledger with rule, ceiling and the field's baselines, then
  `report.html`, `ledger.json`, `equation.json` and `equation.py` in `--out`)
- `truth.py`: eight known-answer problems; `scorecard(seeds)` gives the share of runs in which
  each fact is recovered, and the slow test holds each above its floor in `FLOORS`. Rerun
  `transferledger truth --seeds 20` after any change to forms, selection or curve sources
Tests: `packages/transferledger/tests` (in the repo's `testpaths`; also run by
`.github/workflows/transferledger-tests.yaml` with the package installed alone).

### Chemistry example notebooks (`src/pycse/examples/`)
Seven notebooks share that pipeline, one per dataset, each ending in a written reading:
`KAN_Chemistry_Yield_Prediction` and `KAN_vs_MLR_Sigman_Descriptors` (the first two; their
closing section repeats the reading with the current pipeline), `KAN_Known_Truth_Benchmark`
(synthetic data with known generating equations), `KAN_Ligand_Reactivity_Cliff`,
`KAN_Buchwald_DFT_Descriptors`, `KAN_Direct_Arylation_Conditions` and
`KAN_Deoxyfluorination`. The five dataset notebooks prune near-duplicate descriptors, fit the
KAN with L1 and entropy penalties of 1e-3, read curves as accumulated local effects, and score
every model a second time on folds that hold out whole molecules. `KAN_Transfer_Ledger` runs
`transferledger` on a calibration set with a known interaction, on the five datasets (each
loaded as in its own notebook, every component held out in turn) and on a housing table:
equations, ladder with intervals, verdicts per descriptor block and shift.
`KAN_Transfer_Planning` asks what would change a "does not transfer": whether the molecules
differ at all (`unit_ceiling`), learning curves in molecules, the forecast-then-reveal check of
what such a curve can say, the detection floor of each table and a check of its law on the 90
phosphines (about three hours on four cores; `PLAN_FAST=1` runs it with a handful of trials).
It was rerun with transferledger 0.2; its Reading ends with what the first run said and no
longer holds (only the phosphine table changed).
`KAN_Prospective_Test` scores nine predictions written beforehand in `PROSPECTIVE_TEST.md`
(same folder; do not edit its predictions) on outside tables: the Cernak C-N couplings
(Open Reaction Database, needs `ord-schema`), a 24-ligand C-H arylation, 8 new alcohols and a
Ni borylation (about three and a half hours on four cores; 5 held, 4 failed). It was run with
transferledger 0.1.0 and is kept as the record; do not rerun it in place.
`KAN_Prospective_Followup` scores H10 and H11 (23 later phosphines and eight Pd reactions from
the supporting information of LeSueur 2024, Zenodo record 15652094; needs `pypdf`; both held),
repeats H3 to H6 with the repaired fit (same verdicts), and runs `unit_ceiling`, the ledger and
`detectable` on the Pd reactions of the Cernak table (about three and a quarter hours on four
cores with transferledger 0.2.1; `PROSP_RESUME=<folder>` keeps each long step so that an
interrupted run continues). The Ledger and Planning notebooks were run with 0.2.0; 0.2.1 gives
the same ledger on the 90 phosphines to within 1e-6.
`KAN_Field_Baselines` puts the field's baselines beside the rungs of the ledger notebook on its
five tables (built by running that notebook's data cells, so `KAN_Transfer_Ledger.ipynb` must be
beside it), scores one cut against one window in the buried volume of the 90 phosphines (hidden
ligands, the 23 later ligands, refits with ligands left out or resampled), and lists the 17
plain phosphines of the kraken set below 25.1 % that no table has tested, with the equation's
forecast and that of a rival with no lower edge (about two hours on four cores with
transferledger 0.3.0; `FIELD_RESUME=<folder>`, `FIELD_FAST=1`; needs `rdkit`, `pypdf`,
`interpret-core`, `TorchSisso`). Its sections 1 and 2 are post hoc: the window is not told
apart from one cut on hidden ligands (+0.041 [-0.003, 0.086]), and its lower edge rests on
four tri-n-alkylphosphines. `KAN_Hydrogenation_Ligands` runs the ledger with the same rungs on
192 chiral ligands in Rh-catalyzed hydrogenation (Kalikadien 2024, workbook from
4TU.ResearchData; needs `openpyxl`; about two and three quarter hours on four cores;
`HYDRO_RESUME=<folder>`, `HYDRO_FAST=1`) and scores H12 to H15: the ligand descriptors transfer
to new ligands (equation 0.142 [0.086, 0.198], random forest 0.247), not to new kinds of ligand
for the equation; H12 to H14 held, H15 failed (the |ee| equation's skill comes from the
substrates). `PROSPECTIVE_TEST_2.md` (same folder) holds H12 to H15, written before that table
was fitted (outcome appended), and H16 to H18 for a bench plate of small phosphines that has
not been run and is not planned at this time; do not edit its predictions, append outcomes. A note dated 2026-12-15 at its end
records that a ligand's five outcomes are dependent and advises 12 or more candidates; the
predictions and the "at least 8" rule above it are unchanged. On that date both prediction files
were also respelled in US English (catalyzed, analyzed, summarized, oxidized: spelling only,
recorded in a note at the end of each).
`KAN_Table_Factors` tries two outside ideas on the six tables of the two notebooks above (it
runs their code cells, so both and `KAN_Transfer_Ledger.ipynb` must be beside it; about two and
a half hours on four cores with `FIELD_RESUME` and `HYDRO_RESUME`; `RANK_RESUME=<folder>`,
`RANK_FAST=1`). An identity model defined in the notebook (a level and a latent vector per
molecule, no descriptor: matrix factorization, Rasch model, factorization machine) says what a
table holds when every molecule is seen: a phosphine is one number (rank adds 0.000), a
ligand's |ee| is two (rank 1 adds 0.202 [0.129, 0.275]; `unit_ceiling` reports 0.125 and 0.112
for the ligand where rank 1 finds 0.362). It cannot score an unmeasured molecule and is not a
rung of the ledger: do not present it as one. With k reactions of a new molecule put back, one
measured reaction replaces a description that does not transfer (aryl halide -0.003 to 0.478),
and a description that transfers is worth two or more reactions. Its sections 3 and 4 are post
hoc: an |ee| ledger per family of substrates does not rescue the equation, and with a ligand's
five outcomes dependent (sd 1.39 on the log-odds after the equation) a plate of 8 candidates
tells the two forecasts apart in 88 % of simulated plates, not 97 %; 12 or more keep 96 %.
Skill in bits per reaction is a change of units only. The identity model and the k-reactions
test are in transferledger since 0.4.0 (`unit_ceiling(partners=...)`, `known_rows`); the
notebook keeps its own definitions and was not rerun, and the package's numbers agree with it
within the intervals (other seeds).
All of them download their data at run time and are not executed in CI.
`phosphine_plate.csv` (same folder) is the bench list for H16 to H18: the 17 candidates and 4
controls with both forecasts, written by `explainer/export/plate_csv.py`.

### Explainer page (`explainer/`)
The page "Reaction lessons that transfer" (see `explainer/README.md`). `python explainer/build.py`
writes `explainer/built/kan_explainer.html` from `article.html`, four script files, `prose.py`,
four data files and the figures of `factors.html` and `factors.js` (below); the build stops when a
sentence of `prose.py` no longer agrees with the data. It is written for a reader who has not seen
the work: six lines (goal, obstacle, method, what was done, what was found, what it is for), a
figure that carries the argument on the phosphine table in seven steps, a map of six parts, and in
every section the question, the short answer and what was done before any detail. Section
`s-score` defines skill, its interval and the verdict (figures `f-skill` and `f-verdict`, which
can be operated) and lists the words of the page; `TERMS` in `guide.js` is the one dictionary for
that list and for the notes shown on the first use of a word in a section. Keep that frame when a
section is added, and add a word to `TERMS` before using it.
No source file holds the number of a section or figure: write `[[sec:ID]]` and `[[fig:ID]]`, and
`build.py` numbers them in the order of the page (`numbering`, `SUB_FIGURES`).
`explainer/export/field_baselines.py` and `hydrogenation.py` write two of the data files by
running the code cells of `KAN_Field_Baselines` and `KAN_Hydrogenation_Ligands` (a minute each
with `FIELD_RESUME` / `HYDRO_RESUME`, hours without). After a change to those notebooks, export,
build, run `node explainer/check.js "$PWD/explainer/built/kan_explainer.html" all full`, and commit
the built page with its sources. The page and the notebooks are written in US English. Not linted
or tested in CI.
A companion page, "Reaction table factors" (mostly figures), shows what `KAN_Table_Factors` found:
`explainer/export/table_factors.py` writes `data/table_factors.json` (two minutes with
`RANK_RESUME`, `FIELD_RESUME` and `HYDRO_RESUME`), `python explainer/build_factors.py` writes
`explainer/built/table_factors.html` from `factors.html` and `factors.js`, and
`node explainer/check_factors.js` checks it in a browser. Its ten figures are also in the main
page (sections `s12`, `s14` and `s15`): `factors_parts.py` takes each `<figure id="tf-NAME">` and
the styles between `/*tf*/` markers out of `factors.html`, and `build.py` puts them at
`<!--tf:NAME-->` in `article.html`, numbered with the other figures. Change such a figure in
`factors.html` or `factors.js`, then build both pages;
`node explainer/check.js <page> wide,phone tf` checks the shared figures.

### Utilities
- `hashcache.py` - Disk caching for expensive computations
- `beginner.py` - Simplified interfaces for teaching
- `mcp.py` - MCP server (`pycse_mcp`, optional `mcp` extra)
- `sklearn/mip.py` - MIP export of piecewise-linear models to Pyomo (optional `mip` extra).
  Models implement `mip_network(**options)` (a `MIPNetwork`, `TreeModel` or `SymbolicModel`)
  and get `to_pyomo()` from `MIPExportMixin`; tests in `test_sklearn_mip.py` solve with HiGHS
  and compare to `predict()` (std objectives and SISSO tests need gurobipy and skip without it).
  Walkthrough: `pycse-jb/.../docs/mip.ipynb`

### Claude Code skill (`src/pycse/skill/`)
`pycse skill install` copies this directory to `~/.claude/skills/pycse/`. Keep the
examples in it in sync with the API when signatures change; `test_cli.py` checks
the frontmatter and that its links resolve.

## Important Notes

### When Modifying Tests
- Mark slow tests (training, >1 sec) with `@pytest.mark.slow`
- Use small datasets (30-50 samples) for fast tests
- Use few epochs (5-10) for training tests
- See TESTING.md for detailed guidelines

### When Adding sklearn Models
- Follow sklearn estimator conventions
- Implement `fit()`, `predict()`, `score()`
- Add `get_params()` and `set_params()` for hyperparameters
- Include tests in `src/pycse/tests/` (`test_sklearn_<model>.py`); both test
  directories are in `testpaths` in pyproject.toml

### Pre-commit Hooks
Pre-commit runs fast tests only. Ensure `pytest -m "not slow"` passes before committing.

## Git Conventions

- Use conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `perf:`, `test:`
- Never use `--no-verify` with git commands
- Run fast tests before committing

## Building and Publishing

```bash
uv build      # Build wheel and sdist
uv publish    # Publish to PyPI
```

## Resources

- **Documentation**: `pycse-jb/` (Jupyter Book)
- **Testing Guide**: `TESTING.md`
- **PyPI**: https://pypi.org/project/pycse/
- **GitHub**: https://github.com/jkitchin/pycse
