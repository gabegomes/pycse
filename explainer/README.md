# Explainer page: which lessons from a reaction screen survive a new molecule?

The sources of the page "Reaction lessons that transfer" (until December 15, 2026 titled "Reading KANs as a Chemist"). It walks through the KAN notebooks in
`src/pycse/examples/` and the `transferledger` package in `packages/transferledger/`.

The page is written for a reader who has not seen the work. It opens with six lines (the goal, the
obstacle, the method, what was done, what was found, what it is for), a figure that carries the
whole argument on one table in seven steps, and a map of its six parts:

| Part | Sections (by id) | Question |
|---|---|---|
| I The question | `s-score`, `s1` | what the score is, and what it says when whole molecules are hidden |
| II The method | `s4`, `s2`, `s3`, `s5`, `s6` | how a model becomes lessons that can be scored one at a time |
| III The findings | `s7` to `s10` | which lessons survived, and whether the method holds on outside tables |
| IV Three objections | `s11` to `s13` | the field's models, the lower edge of the window, a second table |
| V Without a description | `s14`, `s15` | what a table holds before any descriptor, and what one measured reaction is worth |
| VI What exists | `s16` | the inventory, the limits, the next steps |

Every section opens with the same three lines: the question it answers, the short answer, and what
was done. Section `s-score` defines skill, its interval and the verdict with two figures that can
be operated, and lists the words of the page (`TERMS` in `guide.js`). The first use of such a word
in a section is underlined, and pointing at it or tapping it shows the definition.

The built page is `built/kan_explainer.html`: one file with everything inline except the fonts. It
is the body of the page as the artifact host takes it, with no doctype or head; `check.js` writes a
wrapped copy beside it (`kan_explainer.test.html`, not committed) that opens directly in a browser.

## Build

```bash
python explainer/build.py          # writes explainer/built/kan_explainer.html
```

The build needs only the Python standard library. It stops if a sentence written in `prose.py` no
longer agrees with the data (`prose.py` states each comparison next to a check of it).

## Numbers of sections and figures

No source file holds the number of a section or a figure. Write `[[sec:ID]]` and `[[fig:ID]]` (in
`article.html`, in the scripts and in `prose.py`); `build.py` numbers the sections and figures in
the order of the page and fills the tokens in. A figure listed in `SUB_FIGURES` takes the number of
another one and a letter. Section titles take the three title inks in turn, also at build time. So
a section or a figure can be added or moved without touching a cross-reference.

## Files

| File | What it holds |
|---|---|
| `article.html` | markup, styles and the static text: the six lines, the map, the part headers, and the three opening lines of every section |
| `guide.js` | the words of the page and their notes (`TERMS`), the seven-step figure (`f-table`), and the figures of the score section (`f-skill`, `f-verdict`) |
| `article.js` | the figures of parts I to III that read the earlier notebooks (`f-slope`, `f-scheme`, `f-model`, `f-eq`, `f-ledger`, `f-window`, `f-size`, `f-score`) and the map of tables (`f-map`) |
| `models.js` | `f-ladder`, `f-sand`, `f-curve`, `f-shape`: the wiring of each model and the toys fitted in the browser |
| `extra.js` | thumbnails of the map of the page, and `f-field`, `f-edge`, `f-plate`, `f-second` |
| `prose.py` | the text of sections `s11` to `s13`, written from the data, each claim with its check |
| `data/earlier_notebooks.json` | numbers of the notebooks up to `KAN_Prospective_Followup` |
| `data/field_baselines.json` | numbers of `KAN_Field_Baselines` (`f-ladder`, `f-field`, `f-edge`, `f-plate`) |
| `data/hydrogenation.json` | numbers of `KAN_Hydrogenation_Ligands` (`f-second`) |
| `data/table_factors.json` | numbers of `KAN_Table_Factors` (the `tf-` figures) |
| `factors.html`, `factors.js`, `factors_parts.py` | the ten `tf-` figures, shared with the companion page (below) |
| `export/` | the scripts that write the last three data files, and the plate list |
| `check.js`, `dump_text.js` | browser checks (Playwright) |

## Where the numbers come from

Every number on the page is read from the executed notebooks, except in `f-skill`, `f-sand`,
`f-curve` and `f-shape`, which fit miniature models in the browser to one reaction of the phosphine
table and say so in their captions. The seven-step figure and the verdict figure show measured
numbers only: the verdict figure applies the rule of `transferledger.ledger` (an interval above
zero and an effect of at least 0.005), and a `console.assert` there checks that the rule gives the
verdicts stored in the data. The tally of the opening (fourteen tests of a component's own
descriptors: one transfers, four do not) is asserted in `build.py`.

- `export/field_baselines.py` and `export/hydrogenation.py` run the code cells of the two
  notebooks and write the data files. With the notebooks' kept steps (`FIELD_RESUME`,
  `HYDRO_RESUME`) each takes about a minute; without them they repeat the notebooks' long steps
  (about two hours and about two and three quarter hours on four cores).

  ```bash
  FIELD_RESUME=<folder> python explainer/export/field_baselines.py
  HYDRO_RESUME=<folder> python explainer/export/hydrogenation.py
  ```

- `data/earlier_notebooks.json` was collected from the outputs of the earlier notebooks while the
  page was written. No script here writes it again; change it only together with the notebook
  output it quotes.
- `export/plate_csv.py` writes the bench list of `f-plate`,
  `src/pycse/examples/phosphine_plate.csv`: the 17 candidate phosphines and 4 controls with both
  forecasts for each of the five couplings. The predictions for that plate are H16 to H18 in
  `src/pycse/examples/PROSPECTIVE_TEST_2.md`.

## Check

```bash
node explainer/check.js "$PWD/explainer/built/kan_explainer.html" all full
node explainer/dump_text.js "$PWD/explainer/built/kan_explainer.html" page_text.txt
```

`check.js` opens the page at desktop and phone widths in light and dark, uses every control, and
reports console errors, horizontal overflow, dead links and empty placeholders; it writes
screenshots to `built/shots/`. The third argument chooses the screenshots: `full` for all, `guide`
for the opening, the score section and the words, `tf` for the shared figures. `dump_text.js` writes every text the page can show, including what
appears after each control is used, for proofreading.

## Companion page: Reaction table factors

A second, shorter page, mostly figures: what the tables hold before any descriptor is used (the
identity model of `KAN_Table_Factors`), what a few measured reactions of a new molecule are worth
against its description, the bench plate with a ligand's five outcomes dependent, and skill in
bits.

```bash
RANK_RESUME=<folder> FIELD_RESUME=<folder> HYDRO_RESUME=<folder> \
  python explainer/export/table_factors.py   # writes explainer/data/table_factors.json
python explainer/build_factors.py            # writes explainer/built/table_factors.html
node explainer/check_factors.js "$PWD/explainer/built/table_factors.html"
```

| File | What it is |
|---|---|
| `factors.html` | the page: styles, text, fixed diagrams; numbers in the text are placeholders |
| `factors.js` | every drawn figure and every number in the text, read from the data |
| `export/table_factors.py` | runs the code cells of `KAN_Table_Factors.ipynb` and writes the data |
| `data/table_factors.json` | the data |
| `build_factors.py`, `check_factors.js` | build and browser check |

The ten figures of this page are also in the main page (sections `s12`, `s14` and `s15`). Each is a
`<figure class="fig l-page tf" id="tf-NAME">` in `factors.html` whose number is written `@NAME@`;
`factors_parts.py` cuts the figures and the styles between the `/*tf*/` markers out of that file,
and `build.py` places them at the `<!--tf:NAME-->` comments of `article.html` and numbers them
with the other figures of the main page. So a figure is changed once, in `factors.html` or `factors.js`, and both pages are
built again. `node explainer/check.js "$PWD/explainer/built/kan_explainer.html" wide,phone tf`
uses every control of the shared figures and counts blank numbers and charts.

The export takes about two minutes with the three kept folders and about two and a half hours
without `RANK_RESUME`. Every number on this page comes from the data file.

## Conventions

- US English.
- A number is typed into the text only where no data file holds it; otherwise it is formatted from
  the data.
- No model, metric or number is changed on the page that the notebooks do not show.
