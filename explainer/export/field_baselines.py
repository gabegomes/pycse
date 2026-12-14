"""Numbers for figs. 03 and 14 to 16, read by running the code cells of KAN_Field_Baselines.ipynb.

usage: FIELD_RESUME=<folder of kept steps> python field_baselines.py [out.json]

The notebook's long steps are read from FIELD_RESUME when they are there and computed (about two
hours on four cores) when they are not; FIELD_FAST=1 gives a trial with a handful of repeats. The
default output is ../data/field_baselines.json.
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
    else os.path.join(HERE, "..", "data", "field_baselines.json")
)
nb = json.load(open(os.path.join(EXAMPLES, "KAN_Field_Baselines.ipynb"), encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
os.chdir(EXAMPLES)  # the notebook reads KAN_Transfer_Ledger.ipynb from its own folder
ns = {"__name__": "page"}
for i, code in enumerate(cells):
    try:
        exec(compile(code, f"cell{i}", "exec"), ns)
    except Exception as e:  # a cell that fails stops the export
        raise RuntimeError(f"cell {i} failed: {e!r}") from e
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

g = ns.get
FAST = ns["FAST"]


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def r4(v):
    return (
        None if v is None or not np.isfinite(v) else round(float(v), 4)
    )  # the figures round to two places themselves


def structure(smiles):
    """Atoms and bonds for a skeletal drawing: [[x, y, label]], [[i, j, order]]; bond length 1."""
    m = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(m, clearAromaticFlags=True)
    AllChem.Compute2DCoords(m)
    c = m.GetConformer()
    xy = np.array(
        [[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())]
    )
    xy = (xy - xy.mean(axis=0)) / 1.5
    atoms = []
    for a, p in zip(m.GetAtoms(), xy):
        s = a.GetSymbol()
        label = (
            ""
            if s == "C"
            else s
            + (
                "H" + (str(a.GetTotalNumHs()) if a.GetTotalNumHs() > 1 else "")
                if a.GetTotalNumHs()
                else ""
            )
        )
        atoms.append([round(float(p[0]), 2), round(float(-p[1]), 2), label])
    bonds = [
        [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble())] for b in m.GetBonds()
    ]
    return {"a": atoms, "b": bonds}


# ---- every rung on hidden molecules, per table and shift, against the equation chosen for that shift
short, LEDGERS = ns["short"], ns["LEDGERS"]
rungs = {}
for tag, L in LEDGERS.items():
    sk = L.skill.set_index(["rung", "scheme"])
    per = {}
    for s in L.schemes[1:]:
        focal = next(r for r in L.rungs_for(s) if r.startswith("equation"))
        st = L.standings(s, focal)
        rows = [
            {
                "name": "equation",
                "skill": [r4(v) for v in sk.loc[(focal, s), ["skill", "lo", "hi"]]],
                "diff": None,
                "verdict": "focal",
            }
        ]
        for r, v in st.iterrows():
            rows.append(
                {
                    "name": short(r),
                    "skill": [r4(x) for x in sk.loc[(r, s), ["skill", "lo", "hi"]]],
                    "diff": [r4(v.difference), r4(v.lo), r4(v.hi)],
                    "verdict": v.verdict,
                }
            )
        per[s] = {"units": int(len(np.unique(L.units[s]))), "rows": rows}
    rungs[tag] = per

# ---- one cut against the window
L_v, SHIFT, W1, C1 = ns["L_v"], ns["SHIFT"], ns["W1"], ns["C1"]
cmpv = L_v.compare(W1, C1)
CUT, WINDOW = ns["CUT"], ns["WINDOW"]
grid = pd.DataFrame({"pct_Vbur_min": np.linspace(20, 42, 111)})
d, order = ns["d"], list(ns["order"])
is_plain, canon = ns["is_plain"], ns["canon"]
lig = d.groupby("key").agg(
    name=("ligand_name", "first"),
    smiles=("ligand_smiles", "first"),
    v=("v", "first"),
    active=("active", "sum"),
    plain=("plain", "first"),
)
later = (
    ns["new"]
    .groupby("id")
    .agg(
        name=("ligand", "first"),
        v=("vbur", "first"),
        active=("active", "sum"),
        n=("active", "size"),
    )
)
JACK, BOOT = ns["JACK"], ns["BOOT"]
jw, bw = JACK[JACK["form"] == "window"], BOOT[BOOT["form"] == "window"]
skill_rows = {}
for name, p in (("cut", ns["p_cut"]), ("paper", ns["p_paper"]), ("window", ns["p_win"])):
    sv, ba = ns["skill_and_accuracy"](p, ns["yy"], ns["RATE"])
    skill_rows[name] = [r3(sv), r3(ba)]
cutwin = {
    "grid": [round(float(v), 2) for v in grid["pct_Vbur_min"]],
    "pcut": [r3(v) for v in CUT.predict(grid)],
    "pwin": [r3(v) for v in WINDOW.predict(grid)],
    "cut_eq": CUT.equation(),
    "win_eq": WINDOW.equation(),
    "ligands": [
        [round(float(r.v), 2), int(r.active), int(bool(r.plain)), r.name.strip()]
        for r in lig.sort_values("v").itertuples()
    ],
    "later": [
        [round(float(r.v), 2), int(r.active), int(r.n), str(r.name).strip()]
        for r in later.sort_values("v").itertuples()
    ],
    "hidden": {
        s: [r3(cmpv.loc[s, k]) for k in ("difference", "lo", "hi")] + [cmpv.loc[s, "verdict"]]
        for s in cmpv.index
    },
    "later_cmp": {
        k: [r3(v["difference"]), r3(v["lo"]), r3(v["hi"]), int(v["units"])]
        for k, v in ns["cmp_rows"].items()
    },
    "later_skill": skill_rows,
    "edge": {
        "all": [r3(x) for x in ns["refit"](np.arange(len(ns["y_phos"])), ns["g_phos"])[1:]],
        "equation": [ns["LO"], ns["HI"]],
        "jack": [
            r3(jw["lower"].min()),
            r3(jw["lower"].mean()),
            r3(jw["lower"].max()),
            int(len(JACK)),
            int(len(jw)),
        ],
        "jack_upper": [r3(jw["upper"].min()), r3(jw["upper"].mean()), r3(jw["upper"].max())],
        "boot": [r3(v) for v in bw["lower"].quantile([0.025, 0.25, 0.5, 0.75, 0.975])],
        "boot_upper": [r3(v) for v in bw["upper"].quantile([0.025, 0.25, 0.5, 0.75, 0.975])],
        "boot_n": int(len(BOOT)),
        "forms": {k: int(v) for k, v in BOOT["form"].value_counts().items()},
    },
}

# ---- what the lower edge rests on, the candidates, the controls, the simulated plates
wide = d.pivot_table(index="key", columns="rx", values="yield")
line = [round(float(v), 2) for v in (d.groupby("rx")["yield"].max() * 0.25)]
small = lig[lig["v"] < 26.25].sort_values("v")
below = [
    {
        "name": r["name"].strip(),
        "v": round(float(r.v), 2),
        "plain": int(bool(r.plain)),
        "active": int(r.active),
        "y": [round(float(x)) for x in wide.loc[k]],
        "mol": structure(canon(r.smiles)),
    }
    for k, r in small.iterrows()
]
CAND, P_EQ, P_RIVAL = ns["CAND"], ns["P_EQ"], ns["P_RIVAL"]


def aryl(s):
    return int(
        any(
            n.GetIsAromatic()
            for a in Chem.MolFromSmiles(s).GetAtoms()
            if a.GetSymbol() == "P"
            for n in a.GetNeighbors()
        )
    )


cand = [
    {
        "id": int(r["kraken id"]),
        "name": r["ligand"],
        "v": float(r["%Vbur(min)"]),
        "mw": int(r["molar mass"]),
        "aryl": aryl(r["SMILES"]),
        "smiles": r["SMILES"],
        "eq": [r3(v) for v in P_EQ[i]],
        "rival": [r3(v) for v in P_RIVAL[i]],
        "mol": structure(r["SMILES"]),
    }
    for i, r in CAND.iterrows()
]
ctrl = ns["ctrl"]
controls = [
    {
        "name": n,
        "v": round(float(t["v"].iloc[0]), 2),
        "y": [round(float(x)) for x in t.sort_values("rx")["yield"]],
        "smiles": canon(t["ligand_smiles"].iloc[0]),
        "mol": structure(canon(t["ligand_smiles"].iloc[0])),
    }
    for n, t in ctrl.groupby("name")
]
controls.sort(key=lambda c: c["v"])
POWER = ns["POWER"]
bench = {
    "reactions": order,
    "line": line,
    "rate": r3(ns["RATE"]),
    "below": below,
    "cand": cand,
    "controls": controls,
    "expect": {
        "eq": [r3(P_EQ[:, :2].sum()), r3(P_EQ[:, 2:].sum())],
        "rival": [r3(P_RIVAL[:, :2].sum()), r3(P_RIVAL[:, 2:].sum())],
    },
    "power": [
        {"if": k[0], "n": int(k[1]), **{c: r3(v) for c, v in row.items()}}
        for k, row in POWER.iterrows()
    ],
    "n_sim": int(ns["n_sim"]),
    "equation": ns["EQ"].equation(),
    "groups": {
        label: {
            "n": int(d.loc[m, "key"].nunique()),
            "observed": [r3(v) for v in d[m].groupby("rx")["active"].mean()],
            "forecast": [r3(v) for v in d[m].groupby("rx")["forecast"].mean()],
        }
        for label, m in ns["GROUPS_OF_LIGANDS"].items()
    },
}

# ---- fig. 03: the curves actually fitted to the phosphine table
from transferledger.curves import SplineAdditive

X_phos, y_phos = ns["X_phos"], ns["y_phos"]
Z = (X_phos - X_phos.mean()) / X_phos.std(ddof=0)
sa = SplineAdditive(family="binomial").fit(Z.to_numpy(float), y_phos)
curves = {}
for j, name in enumerate(X_phos.columns):
    col = Z.iloc[:, j].to_numpy(float)
    if X_phos.iloc[:, j].nunique() <= 2:
        continue
    gz = np.linspace(col.min(), col.max(), 17)
    G = np.zeros((len(gz), Z.shape[1]))
    G[:, j] = gz
    curves[name] = [r3(v) for v in sa.curves(G)[j]]
fig3 = {"columns": list(X_phos.columns), "curves": curves}
if not os.environ.get("PAGE_NO_KAN"):
    import jax.numpy as jnp

    from pycse.sklearn.kan import b_spline_basis

    kan = ns["ns"]["upper_rungs"](len(Z), Z.shape[1], "binomial")["KAN, one hidden layer"]
    kan.fit(Z.to_numpy(float), y_phos)
    params = kan.optpars_["params"]
    keys = [k for k in params if k.startswith("KANLayer_")]
    width = (kan.grid_range[1] - kan.grid_range[0]) / kan.grid_size
    knots = np.linspace(
        kan.grid_range[0] - kan.spline_order * width,
        kan.grid_range[1] + kan.spline_order * width,
        kan.grid_size + 1 + 2 * kan.spline_order,
    )
    xs = np.linspace(kan.grid_range[0], kan.grid_range[1], 17)
    basis = np.asarray(b_spline_basis(jnp.array(xs), jnp.array(knots), k=kan.spline_order))

    def edges(layer):
        p = params[keys[layer]]
        sw, bw_, sc = (np.asarray(p[k]) for k in ("spline_weight", "base_weight", "spline_scale"))
        silu = xs / (1 + np.exp(-xs))
        return [
            [
                [r3(v) for v in sc[i, j] * (basis @ sw[i, j]) + bw_[i, j] * silu]
                for j in range(sw.shape[1])
            ]
            for i in range(sw.shape[0])
        ]

    fig3["kan"] = {
        "first": edges(0),
        "second": [e[0] for e in edges(1)],
        "columns": list(X_phos.columns),
    }

data = {
    "fast": bool(FAST),
    "rungs": rungs,
    "cutwin": cutwin,
    "bench": bench,
    "fig3": fig3,
    "summary": ns["SUMMARY"].round(3).to_dict("records"),
}
json.dump(data, open(out, "w"), separators=(",", ":"))
print("wrote", out, f"{os.path.getsize(out) / 1000:.0f} kB; tables:", list(rungs))
