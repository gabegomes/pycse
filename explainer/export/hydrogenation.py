"""Numbers for fig. 17, read by running the code cells of KAN_Hydrogenation_Ligands.ipynb.

usage: HYDRO_RESUME=<folder of kept steps> python hydrogenation.py [out.json]

The two ledgers are read from HYDRO_RESUME when they are there and computed (about two and three
quarter hours on four cores) when they are not; HYDRO_FAST=1 gives a trial. The default output is
../data/hydrogenation.json.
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
    else os.path.join(HERE, "..", "data", "hydrogenation.json")
)
nb = json.load(open(os.path.join(EXAMPLES, "KAN_Hydrogenation_Ligands.ipynb"), encoding="utf-8"))
ns = {"__name__": "page"}
for i, c in enumerate("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"):
    try:
        exec(compile(c, f"cell{i}", "exec"), ns)
    except Exception as e:  # a cell that fails stops the export
        raise RuntimeError(f"cell {i} failed: {e!r}") from e
import numpy as np


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def r4(v):
    return (
        None if v is None or not np.isfinite(v) else round(float(v), 4)
    )  # the figure rounds to two places itself


short, L_act, L_ee, table, SHIFT = ns["short"], ns["L_act"], ns["L_ee"], ns["table"], ns["SHIFT"]


def rung_rows(L):
    """Every rung on held-out units, per shift, against the equation chosen for that shift."""
    sk = L.skill.set_index(["rung", "scheme"])
    per = {}
    for s in L.schemes[1:]:
        focal = next(r for r in L.rungs_for(s) if r.startswith("equation"))
        rows = [
            {
                "name": "equation",
                "skill": [r4(v) for v in sk.loc[(focal, s), ["skill", "lo", "hi"]]],
                "diff": None,
                "verdict": "focal",
            }
        ]
        for r, v in L.standings(s, focal).iterrows():
            rows.append(
                {
                    "name": short(r),
                    "skill": [r4(x) for x in sk.loc[(r, s), ["skill", "lo", "hi"]]],
                    "diff": [r4(v.difference), r4(v.lo), r4(v.hi)],
                    "verdict": v.verdict,
                }
            )
        per[s] = {"units": int(len(np.unique(L.units[s]))), "rows": rows}
    return per


TITLES = {
    "H12": "The ligands differ, and a description of the ligand carries to ligands the model has not seen.",
    "H13": "The standing of the model families repeats.",
    "H14": "A new kind of ligand is harder than a new ligand.",
    "H15": "Selectivity is carried less than activity.",
}
PART = {
    "H12a": "the ligands differ",
    "H12b": "the ligand descriptors transfer and the equation keeps one, with skill above zero",
    "H13a": "the KAN is below the curves",
    "H13b": "the equation is not better than the random forest",
    "H13c": "the equation is better than the threshold analysis",
}
c = L_act.ceilings[SHIFT]
top = c.ceiling()
desc = c._row("description", top.kind)
m = "\u2212"


def f2(v):
    return f"{v:.2f}".replace("-", m)


def s2(v):
    return ("+" if v > 0 else "") + f2(v)


EQ, KIND = ns["EQ"], ns["KIND"]
s, lo, hi = ns["interval"](L_act, EQ, SHIFT)
e, elo, ehi = ns["interval"](L_ee, EQ, SHIFT)
cf, ct = (
    L_act.compare(EQ, "random forest").loc[SHIFT],
    L_act.compare(EQ, "threshold analysis").loc[SHIFT],
)
n_lig = len(ns["lig_vars"])
SAY = {
    "H12a": f"Knowing the ligand adds {s2(top.contribution)} on ligands already seen: {c.state()}.",
    "H12b": f"The ligand descriptors: {ns['block']}. The equation keeps {n_lig} of them and scores {f2(s)} [{f2(lo)}, {f2(hi)}] on a hidden ligand.",
    "H13a": f"KAN {f2(ns['kan'])}, curves {f2(ns['curves'])}.",
    "H13b": f"Equation minus forest: {s2(cf['difference'])} [{s2(cf['lo'])}, {s2(cf['hi'])}].",
    "H13c": f"Equation minus one threshold: {s2(ct['difference'])} [{s2(ct['lo'])}, {s2(ct['hi'])}].",
    "H14": f"{f2(ns['k'])} on a hidden kind of ligand, {f2(s)} on a hidden ligand.",
    "H15": f"Selectivity {f2(e)}, activity {f2(s)}, each on a hidden ligand.",
}
predictions = []
for h, title in TITLES.items():
    parts = [p for p in ns["SCORED"] if p["id"].startswith(h)]
    held = [p["held"] for p in parts]
    predictions.append(
        {
            "id": h,
            "short": title,
            "verdict": "held" if all(held) else "failed" if not any(held) else "held in part",
            "parts": [
                {
                    "id": p["id"],
                    "what": PART.get(p["id"], ""),
                    "say": SAY[p["id"]],
                    "found": p["found"],
                    "held": p["held"],
                }
                for p in parts
            ],
        }
    )
assert [p["id"] for p in ns["SCORED"]] == list(SAY), "every scored statement has its sentence"
blocks = L_act.blocks
lig = blocks[(blocks["block"] == "ligand")] if "block" in blocks.columns else blocks
eq = L_act.models[f"equation, chosen for {SHIFT}"]
sk = L_act.skill.set_index(["rung", "scheme"])
data = {
    "fast": bool(ns["FAST"]),
    "ligands": int(table["Ligand#"].nunique()),
    "pairs": int(len(table)),
    "active": r3(table["active"].mean()),
    "descriptors": [len(ns["DESCRIPTORS"]), len([n for n in ns["kept"] if n in ns["DESCRIPTORS"]])],
    "rungs": rung_rows(L_act),
    "ee": rung_rows(L_ee),
    "ee_pairs": int(len(ns["EE_ROWS"])),
    "reference": {
        short(r): r3(sk.loc[(r, "reference"), "skill"]) for r in L_act.rungs_for("reference")
    }
    if hasattr(L_act, "rungs_for")
    else {},
    "ceiling": {
        "state": c.state(),
        "adds": [r3(top.contribution), r3(top.lo), r3(top.hi)],
        "kind": top.kind,
        "description": [r3(desc.contribution), r3(desc.lo), r3(desc.hi)],
        "captured": r3(c.captured()),
    },
    "block_verdicts": {
        b: {s: str(v) for s, v in row.items()} for b, row in L_act.block_verdicts.iterrows()
    },
    "blocks": json.loads(blocks.round(3).to_json(orient="records")),
    "ee_blocks": json.loads(L_ee.blocks.round(3).to_json(orient="records")),
    "ee_block_verdicts": {
        b: {s: str(v) for s, v in row.items()} for b, row in L_ee.block_verdicts.iterrows()
    },
    "ee_equation": L_ee.models[f"equation, chosen for {SHIFT}"].equation(),
    "ee_variables": list(L_ee.models[f"equation, chosen for {SHIFT}"].variables_),
    "equation": eq.equation(),
    "variables": list(eq.variables_),
    "ligand_variables": [v for v in eq.variables_ if ns["COMPONENT"].get(v) == "ligand"],
    "predictions": predictions,
    "numbers": {
        "eq_new": [r3(s), r3(lo), r3(hi)],
        "eq_kind": r3(ns["k"]),
        "ee_new": [r3(e), r3(elo), r3(ehi)],
        "kan": r3(ns["kan"]),
        "curves": r3(ns["curves"]),
        "eq_minus_forest": [r3(cf["difference"]), r3(cf["lo"]), r3(cf["hi"])],
        "eq_minus_threshold": [r3(ct["difference"]), r3(ct["lo"]), r3(ct["hi"])],
    },
    "brief": L_act.brief(),
    "brief_ee": L_ee.brief(),
}
json.dump(data, open(out, "w"), separators=(",", ":"))
print("wrote", out, f"{os.path.getsize(out) / 1000:.0f} kB")
for p in predictions:
    print(p["id"], p["verdict"], [(q["id"], q["held"]) for q in p["parts"]])
