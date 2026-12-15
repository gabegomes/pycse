"""Numbers for the page "Reaction table factors", read by running KAN_Table_Factors.ipynb.

usage: RANK_RESUME=<folder> FIELD_RESUME=<folder> HYDRO_RESUME=<folder> python table_factors.py [out.json]

The notebook's long steps are read from RANK_RESUME when they are there (two minutes) and
computed when they are not (about two and a half hours on four cores); it runs the code cells of
KAN_Field_Baselines and KAN_Hydrogenation_Ligands in turn, which read FIELD_RESUME and
HYDRO_RESUME. The default output is ../data/table_factors.json.
"""

# ruff: noqa: E402  (imports follow the notebook's cells on purpose)
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.normpath(os.path.join(HERE, "..", "..", "src", "pycse", "examples"))
out = (
    os.path.abspath(sys.argv[1])
    if len(sys.argv) > 1
    else os.path.join(HERE, "..", "data", "table_factors.json")
)
os.chdir(EXAMPLES)  # the notebook opens its two neighbors by name
nb = json.load(open(os.path.join(EXAMPLES, "KAN_Table_Factors.ipynb"), encoding="utf-8"))
ns = {"__name__": "page"}
for i, c in enumerate("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"):
    try:
        exec(compile(c, f"cell{i}", "exec"), ns)
    except Exception as e:  # a cell that fails stops the export
        raise RuntimeError(f"cell {i} failed: {e!r}") from e
import numpy as np

if ns["FAST"]:
    raise SystemExit("RANK_FAST is set: a trial run has no numbers to export")


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def trio(values):
    return [r3(v) for v in values]


TABLE, LADDER, CEILING, LEVEL = (ns[k] for k in ("TABLE", "LADDER", "CEILING", "LEVEL"))
REVEAL, ONE_KNOWN, FAMILY, POWER, BITS = (
    ns[k] for k in ("REVEAL", "ONE_KNOWN", "FAMILY", "POWER", "BITS")
)
FIELD = ns["FIELD"]
data = {"versions": {p: ns["_version"](p) for p in ("transferledger", "pycse")}}

# the tables themselves
data["tables"] = {
    name: {"rows": len(t["y"]), "family": t["family"], "parts": dict(zip(t["parts"], t["sizes"]))}
    for name, t in TABLE.items()
}


def grid(t):
    M = np.full(t["sizes"][:2], np.nan)
    M[t["C"][:, 0], t["C"][:, 1]] = t["y"]
    return M


# phosphines: the 90 x 5 table of yes/no outcomes, each ligand's level and buried volume
t = TABLE["phosphines, active"]
M = grid(t)
level, D = LEVEL["phosphines, active"]
easy = np.argsort(-M.mean(axis=0))  # reactions from the one most ligands are active in
data["phos"] = {
    "reactions": [str(t["levels"]["reaction"][j]) for j in easy],
    "share_active": trio(M.mean(axis=0)[easy]),
    "window": [float(FIELD["LO"]), float(FIELD["HI"])],
    "ligands": [
        {
            "id": str(t["levels"]["ligand"][i]),
            "level": r3(level[i]),
            "vbur": r3(D["pct_Vbur_min"].iloc[i]),
            "row": [int(v) for v in M[i, easy]],
        }
        for i in np.argsort(-level)
    ],
}

# hydrogenation, |ee|: the table, the correlations and the rank-1 model fitted to every pair
t = TABLE["hydrogenation, |ee|"]
M = grid(t)
m1_levels, m1_latent = ns["levels"], ns["latent"]
part_a = m1_levels[0] + m1_latent[0][:, 0] * ns["load"][[0, 1, 2]].mean()
part_b = m1_levels[0] + m1_latent[0][:, 0] * ns["load"][[3, 4]].mean()
data["ee"] = {
    "substrates": [str(s) for s in t["levels"]["substrate"]],
    "mean": trio(np.nanmean(M, axis=0)),
    "corr": [trio(r) for r in ns["wide_ee"].corr(method="spearman").to_numpy()],
    "corr_conversion": [trio(r) for r in ns["wide_conv"].corr(method="spearman").to_numpy()],
    "loading": trio(ns["load"]),
    "part_sd": [r3(part_a.std()), r3(part_b.std())],
    "part_corr": r3(np.corrcoef(part_a, part_b)[0, 1]),
    "ligands": [
        {"a": r3(part_a[i]), "b": r3(part_b[i]), "row": trio(M[i])}
        for i in np.argsort(-part_a)
    ],
}

# section 1: the rank ladder, the comparison with unit_ceiling, the levels against descriptors
data["ladder"] = []
for (name, m), (skill, adds) in LADDER.items():
    s, a = skill.set_index(["model", "rank"]), adds.set_index("adds")
    best = max((k for k in a.index if k.startswith("the molecule")), key=lambda k: a.loc[k, "contribution"])  # fmt: skip
    row = {
        "table": name,
        "molecule": m,
        "n": int(TABLE[name]["sizes"][TABLE[name]["parts"].index(m)]),
        "without": r3(s.loc[("without", 0), "skill"]),
        "ranks": [trio(s.loc[("all", R)]) for R in ns["RANKS"]],
        "level_adds": trio(a.loc["the molecule, as a level"]),
        "rank_adds": [trio(a.loc[f"rank {R} over levels"]) for R in ns["RANKS"][1:]],
        "best": trio(a.loc[best]),
        "best_at": best.split(", ")[1],
    }
    if (name, m) in CEILING:
        c = CEILING[(name, m)]
        for kind in ("additive", "any"):
            r = c._row("identity", kind)
            row["ceiling_" + kind] = trio((r.contribution, r.lo, r.hi))
    data["ladder"].append(row)
data["level_r2"] = {
    name: r3(ns["out_of_fold_r2"](D.to_numpy(float), level)) for name, (level, D) in LEVEL.items()
}
data["scale"], data["entropy"] = {}, {}
for name in ("phosphines, active", "hydrogenation, active"):
    M = grid(TABLE[name])
    order = np.argsort(-M.mean(axis=0))
    patterns, count = np.unique(M[:, order], axis=0, return_counts=True)
    strict = int(sum(c for p, c in zip(patterns, count) if (np.diff(p) <= 0).all()))
    data["scale"][name] = {"patterns": len(count), "in_order": strict, "n": len(M)}
    rate, share = M.mean(axis=0), count / count.sum()
    separate = -(rate * np.log2(rate) + (1 - rate) * np.log2(1 - rate)).sum()
    joint = -(share * np.log2(share)).sum() + (len(count) - 1) / (2 * len(M) * np.log(2))
    data["entropy"][name] = {"one_by_one": r3(separate), "row": r3(joint)}

# section 2: a new molecule with k of its reactions known
data["reveal"] = []
for (name, m), (skill, scored, base) in REVEAL.items():
    t = TABLE[name]
    models = {}
    for model, g in skill.groupby("model"):
        models[model] = {int(r.k): trio((r.skill, r.lo, r.hi)) for r in g.itertuples()}
    data["reveal"].append({
        "table": name, "molecule": m, "scored": int(scored),
        "each": int(round(len(t["y"]) / t["sizes"][t["parts"].index(m)])),
        "n": int(t["sizes"][t["parts"].index(m)]), "models": models,
    })  # fmt: skip
data["one_known"] = {
    name: [
        {"known": str(k), "mean": r3(r["mean outcome there"]),
         "identity": r["identity, levels"], "hybrid": r[ns["HYBRID"]],
         "forest": r[ns["FOREST"] + ", nothing known"]}
        for k, r in table.iterrows()
    ]
    for name, table in ONE_KNOWN.items()
}  # fmt: skip

# section 3: the |ee| ledger within each family of substrates
data["family"] = {}
for name, (rows, ledger) in FAMILY.items():
    sk = ledger.skill.set_index(["rung", "scheme"])
    c = ledger.ceilings["new ligand"]
    keep = {"equation, chosen for new ligand": "equation", "curves, tuned for new ligand": "curves",
            "random forest": "random forest"}  # fmt: skip
    data["family"][name] = {
        "pairs": len(rows),
        "ligands": int(ns["h"].loc[rows, "Ligand#"].nunique()),
        "identity": trio([getattr(c._row("identity", "additive"), k) for k in ("contribution", "lo", "hi")]),
        "new_ligand": {short: trio(sk.loc[(rung, "new ligand"), ["skill", "lo", "hi"]]) for rung, short in keep.items()},
        "seen": {short: r3(sk.loc[(rung, "reference"), "skill"]) for rung, short in keep.items()},
        "verdict": str(ledger.block_verdicts.loc["ligand", "new ligand"]),
    }  # fmt: skip

# section 4: the plate
data["plate"] = {
    "left_over_sd": {k.partition(",")[0]: r3(v) for k, v in ns["LEFT"].items()},
    "n_sim": int(ns["n_sim"]),
    "power": [
        {"sd": float(sd), "if": truth, "candidates": int(n), **{k: r3(v) for k, v in row.items()}}
        for (sd, truth, n), row in POWER.iterrows()
    ],
}

# section 5: bits
data["bits"] = [
    {"table": tname, "known": what, "skill": r3(r["skill"]), "bits": r3(r["bits per reaction"]),
     "of": r3(r["of"])}
    for (tname, what), r in BITS.iterrows()
]  # fmt: skip

with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
print(f"wrote {out}, {os.path.getsize(out) / 1000:.0f} kB")
