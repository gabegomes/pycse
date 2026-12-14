"""The bench plate of fig. 16 as a table: plate_csv.py ../data/field_baselines.json <out.csv>"""

import csv
import json
import sys

D = json.load(open(sys.argv[1]))
B = D["bench"]
rx = B["reactions"]
head = ["role", "kraken id", "ligand", "SMILES", "%Vbur(min)", "molar mass", "aryl on P"]
head += [f"P(active), equation, reaction {i + 1}" for i in range(5)]
head += [f"P(active), no lower edge, reaction {i + 1}" for i in range(5)]
head += [f"yield of 2021 (%), reaction {i + 1}" for i in range(5)]
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    f.write(
        "# reactions, easiest first (highest mean yield over the 90 ligands of 2021): "
        + "; ".join(f"{i + 1} = {r}" for i, r in enumerate(rx))
        + "\n"
    )
    f.write(
        "# a pair counts as active at or above this yield in percent (a quarter of the best yield of 2021): "
        + "; ".join(f"{i + 1} = {v}" for i, v in enumerate(B["line"]))
        + "\n"
    )
    w.writerow(head)
    for c in B["cand"]:
        w.writerow(
            [
                "candidate",
                c["id"],
                c["name"],
                c["smiles"],
                c["v"],
                c["mw"],
                "yes" if c["aryl"] else "no",
            ]
            + c["eq"]
            + c["rival"]
            + [""] * 5
        )
    for c in B["controls"]:
        w.writerow(["control", "", c["name"], c["smiles"], c["v"], "", ""] + [""] * 10 + c["y"])
print("wrote", sys.argv[2], len(B["cand"]), "candidates,", len(B["controls"]), "controls")
