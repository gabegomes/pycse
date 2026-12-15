# Explainer page: which lessons from a reaction screen survive a new molecule?

The sources of the page "Reaction lessons that transfer" (until December 15, 2026 titled "Reading KANs as a Chemist"). It walks through the KAN notebooks in
`src/pycse/examples/` and the `transferledger` package in `packages/transferledger/`: the strict
test, the models and the equation taken apart, the ledger of five tables, the one rule that held on
later ligands, the field's models under the same test, the lower edge of the window, the second
ligand table, what a table holds before any descriptor is used, and what a measured reaction of a
new molecule is worth against its description.

The built page is `built/kan_explainer.html`: one file with everything inline except the fonts. It
is the body of the page as the artifact host takes it, with no doctype or head; `check.js` writes a
wrapped copy beside it (`kan_explainer.test.html`, not committed) that opens directly in a browser.

## Build

```bash
python explainer/build.py          # writes explainer/built/kan_explainer.html
```

The build needs only the Python standard library. It stops if a sentence written in `prose.py` no
longer agrees with the data (`prose.py` states each comparison next to a check of it).

## Files

| File | What it holds |
|---|---|
| `article.html` | markup, styles and the text of sections 01 to 09 and 14 to 16 |
| `article.js` | figures 01, 02 and 07 to 13, and the map of fig. 27 |
| `models.js` | figures 03 to 06: the wiring of each model and the toys fitted in the browser |
| `extra.js` | the one-screen summary and figures 14 to 17 |
| `prose.py` | the text of sections 10 to 13, written from the data, each claim with its check |
| `data/earlier_notebooks.json` | numbers of the notebooks up to `KAN_Prospective_Followup` |
| `data/field_baselines.json` | numbers of `KAN_Field_Baselines` (figs. 03 and 14 to 16) |
| `data/hydrogenation.json` | numbers of `KAN_Hydrogenation_Ligands` (fig. 17) |
| `data/table_factors.json` | numbers of `KAN_Table_Factors` (figs. 16b and 18 to 26) |
| `factors.html`, `factors.js`, `factors_parts.py` | figs. 16b and 18 to 26, shared with the companion page (below) |
| `export/` | the scripts that write the last two data files, and the plate list |
| `check.js`, `dump_text.js` | browser checks (Playwright) |

## Where the numbers come from

Every number on the page is read from the executed notebooks, except in figs. 04 to 06, which fit
miniature models in the browser to one reaction of the phosphine table.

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
- `export/plate_csv.py` writes the bench list of fig. 16,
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
screenshots to `built/shots/`. `dump_text.js` writes every text the page can show, including what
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

The ten figures of this page are also fig. 16b and figs. 18 to 26 of the main page. Each is a
`<figure class="fig l-page tf" id="tf-NAME">` in `factors.html` whose number is written `@NAME@`;
`factors_parts.py` cuts the figures and the styles between the `/*tf*/` markers out of that file,
and `build.py` places them at the `<!--tf:NAME-->` comments of `article.html`, numbered by
`TF_NUMBERS`. So a figure is changed once, in `factors.html` or `factors.js`, and both pages are
built again. `node explainer/check.js "$PWD/explainer/built/kan_explainer.html" wide,phone tf`
uses every control of the shared figures and counts blank numbers and charts.

The export takes about two minutes with the three kept folders and about two and a half hours
without `RANK_RESUME`. Every number on this page comes from the data file.

## Conventions

- US English.
- A number is typed into the text only where no data file holds it; otherwise it is formatted from
  the data.
- No model, metric or number is changed on the page that the notebooks do not show.
