# Prospective tests, second file: a second ligand table and a bench plate

Written 2026-12-05. `PROSPECTIVE_TEST.md` holds H1 to H11 and is not edited; this file
continues the numbering. It has two parts, each committed before the data it speaks about
were fitted (part 1) or measured (part 2), so its git timestamp precedes the results.

## Part 1. A second table with many ligands

### The table

Kalikadien, Valsecchi, van Putten, Maes, Muuronen, Dyubankova, Lefort, Pidko, *Chem. Sci.*
**2024**, *15*, 13618 (DOI 10.1039/D4SC03647F): Rh-catalyzed asymmetric hydrogenation of five
olefins with 192 chiral ligands (142 bidentate P,P ligands, 25 P,N, 11 phosphoramidites, 10
monophosphines, 4 others); conversion and enantiomeric excess from high-throughput
experiments, and 36 descriptors per ligand computed by the authors on the Rh complex. Workbook
`C=C_AH_dataset.xlsx` of the data set at 4TU.ResearchData, DOI
10.4121/ecbd4b91-c434-4bdf-a0ed-4e9e0fb05e94 (CC BY 4.0).

In this series a description of the molecule carried to molecules the model had not seen on
one table only, the 90 phosphines. On the tables with 4 to 37 distinct molecules in a component
the ledger's answer was "does not transfer" or "undetermined". This table has 192 ligands of
another kind (mostly bidentate), another metal and another reaction: it is the first chance to
see whether that result repeats.

Disclosure. Before this was written the workbook's sheets and column names were read, and the
outcome columns were summarized on their own: conversion has a mean of 0.66 and is at least
0.5 for 64 % of the pairs (45 to 76 % by substrate); |ee| has a mean of 0.37 and is recorded as
0 for 59 % of the pairs with a conversion under 5 %. No descriptor was set against any outcome,
and no model was fitted. The article's abstract was read; it says that out of domain the
authors' models "provided limited efficacy", that "even the most expensive descriptors do not
impart significant meaning to the model predictions", and that in-domain prediction was "partly
successful" for conversion. So H12 can fail.

### Fixed in advance

- Rows: the 960 ligand-substrate pairs of sheet `pivoted`.
- *Active*: a conversion of at least 50 %. Family binomial.
- Variables: the 36 descriptors of sheet `ligand_descriptors`, joined by ligand number and
  pruned at |r| > 0.85 as in the dataset notebooks (no descriptor is kept first), and
  indicators for substrates 2 to 5. Two blocks: ligand, substrate.
- Shifts: random folds (the reference); *new ligand*, the 192 ligands dealt into folds; *new
  kind of ligand*, 8 clusters of the ligands in descriptor space held out in turn, as for the
  phosphines; *new substrate*, each of the five substrates held out in turn.
- Rungs: those of `KAN_Field_Baselines`: one rule, the equation, the additive curves, a KAN
  with one hidden layer, gradient boosting, and the six field baselines (threshold analysis,
  linear model, random forest, EBM without and with pairs, SISSO). Five folds, five repeats;
  the extra models on the first repeat.
- Selectivity: |ee| (column `EE`) on the pairs with a conversion of at least 20 %, family
  gaussian, same variables and shifts; rungs: one rule, the equation, the curves, the linear
  model and the random forest.

### Predictions

**H12. The ligands differ, and a description of the ligand carries to ligands the model has
not seen.** (a) `unit_ceiling` over the ligands says "units differ". (b) Under the new-ligand
shift the ledger's verdict for the ligand block is "transfers", and the equation chosen for a
new ligand keeps at least one ligand descriptor and has skill above zero (interval excluding
zero). This follows from the detection floor of the phosphine table (a property carrying a
third of the differences between ligands was found in 91 % of draws of 60 ligands), if these
descriptors carry that much.

**H13. The standing of the model families repeats.** On new ligands, as on the phosphines:
(a) the KAN has less skill than the additive curves tuned for a new ligand; (b) the equation
chosen for a new ligand is not better than the random forest (the interval of equation minus
forest does not lie above zero); (c) that equation is better than the threshold analysis
(interval above zero).

**H14. A new kind of ligand is harder than a new ligand.** The skill of the equation chosen
for a new kind of ligand, scored on new kinds, is lower than the skill of the equation chosen
for a new ligand, scored on new ligands (-0.01 against 0.29 on the phosphines).

**H15. Selectivity is carried less than activity.** For |ee|, the skill on new ligands of the
equation chosen for a new ligand is lower than the same number for activity.

In H13(a), H14 and H15 two skills are compared as they come out; no interval is asked for.

No prediction is made for the new-substrate shift: with five substrates the interval over
units is wide whatever the answer. It is reported.

## Part 2. A plate that would settle the lower edge of the window

### What is being tested

The equation chosen for a new ligand on the 90 phosphines of Newman-Stonebraker et al.
(*Science* **2021**, *374*, 301; DOI 10.1126/science.abj4213) says a ligand is active when its
minimum buried volume lies inside a window, 25.1 to 31.4 %. `KAN_Field_Baselines.ipynb`
(section 2) scored that window against one cut. The upper edge is the cut of the 2021 paper and
has 35 of the 90 ligands above it. The lower edge is new and has 7 ligands below it. On hidden
ligands the window is not told apart from a cut (window minus cut, buried volume alone: +0.041
[-0.003, 0.086]). The lower edge sits at 25.1 % in the equation, at 23.7 % when the buried
volume is the only variable, and between 21.7 and 24.2 % when one ligand is left out; when the
90 ligands are resampled a window is found in 169 of 200 resamples. Section 3 of that notebook
shows what the lower edge rests on:

- seven of the 90 ligands lie below 25.1 %. Three of them (PTA, tris(hydroxymethyl)phosphine,
  triallylphosphine) differ from an ordinary phosphine in more than size;
- the other four are tri-n-alkylphosphines (PMe3, PEt3, PnBu3, P(n-octyl)3). They are active in
  the two easiest couplings and in none of the three harder ones (0 of 12 pairs; three of the
  misses are within 3 yield points of the line);
- of the 23 ligands screened later (LeSueur et al., *Eur. J. Org. Chem.* **2024**,
  e202400428), one is a plain phosphine below the edge, PEt2Ph. It was run in two couplings
  only and does not decide the matter.

So the lower edge is the least supported part of the equation, and it is where one plate can
decide. No candidate named below appears in either table.

### The five couplings

Those of the 2021 screen, under its conditions, numbered from the easiest (highest mean yield
over the 90 ligands) to the hardest. A ligand-reaction pair is *active* when its assay yield is
at least a quarter of the best yield any of the 90 ligands gave in that coupling:

| reaction | aryl chloride | boronic acid | best yield of 2021 | active at or above |
|---|---|---|---|---|
| 1 | 4-CF3-C6H4Cl | 4-MeO-phenylB(OH)2 | 91 % | 22.75 % |
| 2 | 4-MeO-C6H4Cl | 4-CF3-phenylB(OH)2 | 90 % | 22.5 % |
| 3 | 4-MeO-C6H4Cl | phenylB(OH)2 | 100 % | 25 % |
| 4 | 4-MeO-C6H4Cl | mesitylB(OH)2 | 63 % | 15.75 % |
| 5 | 4-MeO-C6H4Cl | 4-CO2Et-phenylB(OH)2 | 100 % | 25 % |

(In LeSueur et al. these are reactions V, II, I, III and IV.)

### Definitions fixed in advance

- *Plain phosphine*: three P-C bonds; carbon, hydrogen and phosphorus only; no C=C or C≡C
  outside aromatic rings; no ring of fewer than five atoms; phosphorus in at most one ring.
  (`is_plain` in the notebook.)
- *Candidates*: the plain phosphines of the kraken library with a minimum buried volume below
  25.1 % (kraken `vbur_vbur_min` over the 3.5 A sphere, 179.6 A^3) that are in neither table,
  are not flagged virtual in kraken, and have a molar mass of at least 130 (so that they can be
  weighed). There are 17. Whether each can be bought was not checked. Four ring phosphines
  are named in full below; the other names are kraken's labels.
- *The equation's forecast*: the probability of an active pair from the equation chosen for a
  new ligand on the 90 phosphines, with the candidate's kraken descriptors and the coupling's
  indicator. The equation is printed in the notebook and is not refitted.
- *The rival's forecast, "no lower edge"*: the same equation with the candidate's buried volume
  set to the middle of the window (28.25 %), everything else unchanged.
- *Skill* of a forecast on the plate: 1 minus its summed log loss over the candidates' pairs
  divided by that of a constant forecast, the share of active pairs among the 90 (0.302).
  Forecasts are used as printed below, clipped to [0.001, 0.999]. The constant only scales the
  numbers; it does not change which forecast is better.
- *Told apart*: the skill of the equation's forecast minus the skill of the rival's, with a
  95 % interval from leaving out one ligand at a time (`paired` in the notebook). Above zero:
  the equation is better. Below zero: the rival is better. Otherwise: not told apart.

### The candidates and the two forecasts

| kraken id | ligand | SMILES | %Vbur(min) | molar mass | aryl on P |
|---|---|---|---|---|---|
| 537 | 1-butylphospholane | `CCCCP1CCCC1` | 22.16 | 144 | no |
| 538 | PMe2Bn | `CP(C)Cc1ccccc1` | 22.34 | 152 | no |
| 557 | PnBu2Me | `CCCCP(C)CCCC` | 22.67 | 160 | no |
| 398 | 1-phenylphospholane | `c1ccc(P2CCCC2)cc1` | 22.97 | 164 | yes |
| 399 | 1-phenylphosphinane | `c1ccc(P2CCCCC2)cc1` | 23.28 | 178 | yes |
| 80 | PMe2Ph | `CP(C)c1ccccc1` | 23.72 | 138 | yes |
| 852 | 1-phenylphosphepane | `c1ccc(P2CCCCCC2)cc1` | 23.72 | 192 | yes |
| 836 | P(m-tolyl)Me2 | `Cc1cccc(P(C)C)c1` | 23.74 | 152 | yes |
| 837 | P(p-tolyl)Me2 | `Cc1ccc(P(C)C)cc1` | 23.79 | 152 | yes |
| 554 | PnBu2Ph | `CCCCP(CCCC)c1ccccc1` | 23.90 | 222 | yes |
| 241 | PnPr2Ph | `CCCP(CCC)c1ccccc1` | 24.14 | 194 | yes |
| 83 | PnPr3 | `CCCP(CCC)CCC` | 24.15 | 160 | no |
| 553 | PnPent3 | `CCCCCP(CCCCC)CCCCC` | 24.24 | 244 | no |
| 134 | PBn2Ph | `c1ccc(CP(Cc2ccccc2)c2ccccc2)cc1` | 24.36 | 290 | yes |
| 374 | PMe2Cy | `CP(C)C1CCCCC1` | 24.56 | 144 | no |
| 558 | PnBu2Bn | `CCCCP(CCCC)Cc1ccccc1` | 24.58 | 236 | no |
| 469 | PnHex3 | `CCCCCCP(CCCCCC)CCCCCC` | 24.82 | 286 | no |

Probability of an active pair from the equation, reactions 1 to 5:

| ligand | reaction 1 | reaction 2 | reaction 3 | reaction 4 | reaction 5 |
|---|---|---|---|---|---|
| 1-butylphospholane | 0.514 | 0.119 | 0.012 | 0.001 | 0.018 |
| PMe2Bn | 0.540 | 0.130 | 0.013 | 0.001 | 0.020 |
| PnBu2Me | 0.563 | 0.141 | 0.016 | 0.001 | 0.022 |
| 1-phenylphospholane | 0.407 | 0.080 | 0.009 | 0.001 | 0.012 |
| 1-phenylphosphinane | 0.619 | 0.170 | 0.024 | 0.003 | 0.027 |
| PMe2Ph | 0.679 | 0.209 | 0.036 | 0.006 | 0.035 |
| 1-phenylphosphepane | 0.758 | 0.282 | 0.052 | 0.008 | 0.051 |
| P(m-tolyl)Me2 | 0.760 | 0.284 | 0.053 | 0.008 | 0.051 |
| P(p-tolyl)Me2 | 0.779 | 0.306 | 0.060 | 0.010 | 0.057 |
| PnBu2Ph | 0.787 | 0.316 | 0.065 | 0.012 | 0.059 |
| PnPr2Ph | 0.812 | 0.350 | 0.082 | 0.018 | 0.069 |
| PnPr3 | 0.796 | 0.326 | 0.075 | 0.016 | 0.062 |
| PnPent3 | 0.811 | 0.348 | 0.084 | 0.020 | 0.068 |
| PBn2Ph | 0.539 | 0.127 | 0.026 | 0.006 | 0.020 |
| PMe2Cy | 0.833 | 0.381 | 0.109 | 0.033 | 0.078 |
| PnBu2Bn | 0.878 | 0.471 | 0.152 | 0.048 | 0.109 |
| PnHex3 | 0.900 | 0.525 | 0.198 | 0.077 | 0.133 |

With no lower edge:

| ligand | reaction 1 | reaction 2 | reaction 3 | reaction 4 | reaction 5 |
|---|---|---|---|---|---|
| 1-butylphospholane | 0.988 | 0.909 | 0.855 | 0.915 | 0.591 |
| PMe2Bn | 0.988 | 0.910 | 0.855 | 0.915 | 0.592 |
| PnBu2Me | 0.987 | 0.901 | 0.843 | 0.908 | 0.569 |
| 1-phenylphospholane | 0.971 | 0.798 | 0.700 | 0.809 | 0.364 |
| 1-phenylphosphinane | 0.985 | 0.882 | 0.815 | 0.889 | 0.520 |
| PMe2Ph | 0.983 | 0.870 | 0.797 | 0.878 | 0.492 |
| 1-phenylphosphepane | 0.988 | 0.908 | 0.854 | 0.914 | 0.589 |
| P(m-tolyl)Me2 | 0.988 | 0.908 | 0.854 | 0.914 | 0.589 |
| P(p-tolyl)Me2 | 0.989 | 0.913 | 0.861 | 0.919 | 0.604 |
| PnBu2Ph | 0.988 | 0.908 | 0.854 | 0.914 | 0.589 |
| PnPr2Ph | 0.988 | 0.903 | 0.846 | 0.909 | 0.574 |
| PnPr3 | 0.986 | 0.892 | 0.829 | 0.899 | 0.544 |
| PnPent3 | 0.986 | 0.893 | 0.831 | 0.900 | 0.548 |
| PBn2Ph | 0.945 | 0.669 | 0.543 | 0.684 | 0.226 |
| PMe2Cy | 0.984 | 0.876 | 0.806 | 0.883 | 0.504 |
| PnBu2Bn | 0.988 | 0.909 | 0.854 | 0.914 | 0.590 |
| PnHex3 | 0.988 | 0.907 | 0.852 | 0.913 | 0.585 |

Over all 17 candidates the equation expects 16.5 active pairs of 34 in reactions 1
and 2 and 2.2 of 51 in reactions 3 to 5; with no lower edge the numbers are
31.7 and 38.0.

### Controls

Four ligands of the 2021 table run beside the candidates, in the same five couplings:

| ligand | %Vbur(min) | yield 1 | yield 2 | yield 3 | yield 4 | yield 5 | active in 2021 |
|---|---|---|---|---|---|---|---|
| PnBu3 | 24.24 | 38 % | 37 % | 23 % | 8 % | 14 % | 2 of 5 |
| PBn3 | 28.46 | 54 % | 67 % | 47 % | 30 % | 44 % | 5 of 5 |
| PCy2Ph | 28.84 | 76 % | 42 % | 35 % | 33 % | 27 % | 5 of 5 |
| PtBu3 | 36.26 | 16 % | 2 % | 2 % | 0 % | 0 % | 0 of 5 |

The plate counts as a test if at least 16 of these 20 control pairs repeat their call of 2021
(active or not, by the lines above). If fewer do, the plate is reported as not comparable with
the 2021 screen and H16 to H18 as not testable as run; the yields are then also reported
rescaled, coupling by coupling, by the ratio of the summed control yields of 2021 to those of
the plate, without a verdict.

### Predictions

They are scored on whichever of the 17 candidates are run, at least 8, in all five couplings.
Which candidates are run may depend on what can be bought; it may not depend on any yield.

**H16. Small plain phosphines are told apart from ligands inside the window.** On the
candidates' pairs in all five couplings the equation's forecast has more skill than the
forecast with no lower edge, and the interval of the difference lies above zero. If the
interval lies below zero H16 has failed; if it contains zero H16 is undecided.

**H17. The edge shows in the three harder couplings.** In reactions 3, 4 and 5 fewer than a
third of the candidate-reaction pairs are active.

**H18. It does not show in the easiest coupling.** In reaction 1 at least half of the
candidates are active.

If H16 and H17 hold, the lower edge stays in the equation, as a statement about the harder
couplings. If H16 fails, the lower edge is dropped and the claim becomes the one cut of the
2021 paper. H18 separates a lower edge that depends on the coupling, which is what the equation
says, from small phosphines that do not work at all.

The plate also holds two kinds of candidate, with and without an aryl group on phosphorus (9
and 8 of the 17). The equation's forecasts for the two kinds overlap, so their yields are
reported side by side without a prediction.

### What one plate can tell (simulated before the run)

Plates were simulated under each forecast in turn (2000 each, a random subset when fewer than
17 candidates are run) and scored by the rules above. The columns give the share of plates in
which the equation's forecast is better (H16 holds), the rival's is better (H16 fails), the two
are not told apart, H17's statement holds, and H18's statement holds:

| if | candidates run | equation better | rival better | not told apart | under a third active in 3 to 5 | half or more active in 1 |
|---|---|---|---|---|---|---|
| the equation is right | 17 | 1.000 | 0.000 | 0.000 | 1.000 | 0.978 |
| the equation is right | 12 | 1.000 | 0.000 | 0.000 | 1.000 | 0.967 |
| the equation is right | 8 | 0.967 | 0.000 | 0.033 | 1.000 | 0.954 |
| there is no lower edge | 17 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| there is no lower edge | 12 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| there is no lower edge | 8 | 0.000 | 0.998 | 0.002 | 0.000 | 1.000 |

### Not known

- Whether the candidates can be bought, and at what purity. Several small alkylphosphines are
  air-sensitive; a ligand that oxidized before the reaction would look like a ligand below the
  edge. PnBu3 among the controls is the check: it gave 38 and 37 % in reactions 1 and 2 in 2021.
- Whether the plate repeats the 2021 yields. LeSueur et al. found bench yields higher than
  plate yields (plate = 0.88 x bench - 8.8 %). The controls, not this relation, decide.

Each hypothesis is reported as held, failed, undecided or not testable, with the reason. None
is dropped or redefined after the analysis.

## Outcome of part 1 (added 2026-12-09 after the analysis; the predictions above are unchanged)

Scored in `KAN_Hydrogenation_Ligands.ipynb` with transferledger 0.3.0, as fixed above.

| | statement | found | verdict |
|---|---|---|---|
| H12 (a) | `unit_ceiling` says "units differ" | knowing the ligand adds +0.181 [0.117, 0.244] | held |
| H12 (b) | ligand block "transfers"; the equation keeps a ligand descriptor; skill above zero | "transfers"; four ligand descriptors; 0.142 [0.086, 0.198] | held |
| H13 (a) | the KAN is below the curves | -1.030 against 0.185 | held |
| H13 (b) | the equation is not better than the random forest | equation minus forest -0.106 [-0.145, -0.066] | held |
| H13 (c) | the equation is better than the threshold analysis | +0.094 [0.048, 0.140] | held |
| H14 | a new kind of ligand is harder than a new ligand | 0.005 against 0.142 | held |
| H15 | for \|ee\| the equation's skill on new ligands is lower than for activity | 0.203 [0.128, 0.278] against 0.142 | failed |

Three of the four held. H15 failed as written. The number it compares does not separate the
ligand from the substrate: the \|ee\| equation is two substrate indicators and one step in an
octant of the buried volume, its substrate block is worth 0.196 [0.129, 0.264] on new ligands
and its ligand block -0.034 [-0.087, 0.020] (verdict "undetermined"), while for activity the
ligand block is worth 0.091 [0.029, 0.153] and the substrate block 0.003. A prediction about the
ligand block would have held; the one that was written did not.

New substrate (no prediction): for activity only the curves tuned for that shift have an
interval above zero (0.181 [0.029, 0.332]); for \|ee\| no rung is told apart from the training
mean.

Part 2 has no outcome: the plate has not been run.

## Note on part 2 (added 2026-12-15, before any plate was run; the predictions and rules above are unchanged)

The simulation under "What one plate can tell" drew each of a ligand's five reactions on its
own from the forecast. The reactions of one ligand are not independent: in the 2021 table,
after the equation's forecast, the ligands still differ by a standard deviation of 1.39 on the
log-odds (`KAN_Table_Factors.ipynb`, section 4; this was looked at after the predictions were
written, so it is post hoc). The plates were simulated again with one level per ligand of that
standard deviation, and of twice it, added to the log-odds of its five reactions. Each cell's
chance of being active is kept at the forecast, so only the dependence changes. With no level
the plates are those of the table above. Shares of 2000 simulated plates, scored by the same
rules:

| level sd | if | candidates run | equation better | rival better | not told apart | under a third active in 3 to 5 | half or more active in 1 |
|---|---|---|---|---|---|---|---|
| 1.39 | the equation is right | 17 | 1.000 | 0.000 | 0.001 | 1.000 | 0.971 |
| 1.39 | the equation is right | 12 | 0.994 | 0.000 | 0.006 | 1.000 | 0.971 |
| 1.39 | the equation is right | 8 | 0.882 | 0.000 | 0.118 | 1.000 | 0.954 |
| 1.39 | there is no lower edge | 17 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| 1.39 | there is no lower edge | 12 | 0.000 | 1.000 | 0.001 | 0.000 | 1.000 |
| 1.39 | there is no lower edge | 8 | 0.000 | 0.980 | 0.021 | 0.000 | 1.000 |
| 2.77 | the equation is right | 17 | 0.996 | 0.000 | 0.004 | 1.000 | 0.973 |
| 2.77 | the equation is right | 12 | 0.961 | 0.000 | 0.039 | 1.000 | 0.967 |
| 2.77 | the equation is right | 8 | 0.796 | 0.000 | 0.203 | 1.000 | 0.948 |
| 2.77 | there is no lower edge | 17 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| 2.77 | there is no lower edge | 12 | 0.000 | 0.996 | 0.004 | 0.000 | 1.000 |
| 2.77 | there is no lower edge | 8 | 0.000 | 0.948 | 0.052 | 0.001 | 1.000 |

(Shares are rounded to three places, so a row can sum to 1.001.)

What this changes: the power stated for the smallest plate the rules allow. With 8 candidates
H16 is decided in the equation's favor in 88 % of plates if the equation is right, not 97 %,
and in 80 % if the dependence is twice what the 2021 table shows. With 12 candidates it is
96 % or more in every case tried, and with all 17 it is 99.6 % or more. So 12 or more
candidates are advised. What it does not change: H16 to H18, the definitions, the controls,
the rule that at least 8 candidates are run, and how each hypothesis is scored. A plate of 8
to 11 still counts; it is more likely to end as "undecided".

## Note on spelling and on the plate (added 2026-12-15)

Three words above were respelled in US English on this date: "catalysed" to "catalyzed",
"summarised" to "summarized" and "oxidised" to "oxidized" (one place each). Nothing else was
changed: no number, no prediction, no rule. The earlier text is in the repository's history.

No bench run of the plate is planned at this time. H16 to H18 stay registered and unscored.
