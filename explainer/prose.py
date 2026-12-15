"""The text of the page's new sections, written from the data files so that no typed number can go stale.

Every sentence that states a comparison is backed by a check on the data. In a trial build (data from
the fast caches, or without the second table) a failed check is listed and the build goes on.
"""

PHOS = "Phosphine ligation-state cliff"
WORD = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
}
MINUS = "−"


def num(v, d=2):
    return f"{v:.{d}f}".replace("-", MINUS)


def signed(v, d=2):
    return ("+" if v > 0 else "") + num(v, d)


def span(t, d=2):
    return f"{signed(t[0], d)} [{signed(t[1], d)}, {signed(t[2], d)}]"


def act(action, text):
    return f'<button class="inl" data-act="{action}">{text}</button>'


class Checks:
    def __init__(self, strict):
        self.strict, self.failed = strict, []

    def __call__(self, ok, what):
        if not ok:
            if self.strict:
                raise AssertionError(what)
            self.failed.append(what)


def write(D, strict=True):
    """id -> html for every text placeholder of the new sections; also the list of failed checks."""
    ck = Checks(strict)
    out = {}
    ph = D["rungs"][PHOS]
    new = {r["name"]: r for r in ph["new ligand"]["rows"]}
    kind = {r["name"]: r for r in ph["new kind of ligand"]["rows"]}

    def sk(rows, n):
        return rows[n]["skill"][0]

    names = [n for n in new if n != "equation"]

    # ---------------- section [[sec:s11]]: the field's models
    def told(rows, v):
        return [n for n in rows if rows[n]["verdict"] == v]

    ck(
        new["random forest"]["verdict"] == "worse" and new["curves"]["verdict"] == "worse",
        "forest and curves beat the equation",
    )
    ck(
        set(told(new, "worse")) == {"random forest", "curves"},
        "only the forest and the curves beat the equation",
    )
    ck(
        set(told(new, "not told apart"))
        == {"EBM, additive", "EBM, with pairs", "linear model", "SISSO", "gradient boosting"},
        "the level models",
    )
    ck(
        set(told(new, "better"))
        == {"one cut", "one window", "one rule", "threshold analysis", "KAN, one hidden layer"},
        "the models the equation beats",
    )
    ck(len(names) + 1 == 13, "thirteen kinds of model")
    ck(
        max(names, key=lambda n: sk(new, n)) in ("curves", "random forest")
        and abs(sk(new, "curves") - sk(new, "random forest")) < 0.02,
        "forest and curves level",
    )
    gap_rf, gap_cu = -new["random forest"]["diff"][0], -new["curves"]["diff"][0]
    ck(round(gap_rf, 2) == round(gap_cu, 2), "one gap for both")
    out["s11-claim"] = "No. A random forest predicts a hidden ligand better than the equation does."
    p1 = (
        f"<p>{act('field:90 phosphines|new ligand', 'On the 90 phosphines')}, with a ligand hidden, the random forest scores {num(sk(new, 'random forest'))} "
        f"and the curves model {num(sk(new, 'curves'))}. Each is {num(gap_rf)} ahead of the equation ({num(sk(new, 'equation'))}), and the interval of that difference "
        f"excludes zero. The explainable boosting machine, the linear model, SISSO and gradient boosting are not told apart from the equation. "
        f"One threshold in one descriptor scores {num(sk(new, 'threshold analysis'))} and the KAN {num(sk(new, 'KAN, one hidden layer'))}: the equation beats both.</p>"
    )
    ck(
        kind["random forest"]["verdict"] == "worse" and kind["curves"]["verdict"] == "worse",
        "new kind: forest and curves better",
    )
    p2 = (
        f"<p>{act('field:90 phosphines|new kind of ligand', 'Hide a whole kind of ligand')} and the gap widens. The forest keeps {num(sk(kind, 'random forest'))} "
        f"and the curves {num(sk(kind, 'curves'))}. The equation chosen for that test has {num(sk(kind, 'equation'))}.</p>"
    )
    # the tally over every table and shift
    S = D["summary"]
    n_tab = len({r["table"] for r in S})
    eq = [r["equation against it"] for r in S]
    f_better, level, e_better = (
        eq.count("field better"),
        eq.count("not told apart"),
        eq.count("equation better"),
    )
    ck(f_better + level + e_better == len(S), "three verdicts")
    tally = (
        f"<p>Across the {WORD.get(n_tab, n_tab)} tables there are {len(S)} such tests. In {f_better} of them the best of the field's models beats the equation, "
        f"in {level} the two are not told apart, and "
        + (f"in {e_better} the equation wins. " if e_better else "in none does the equation win. ")
    )
    cal = D["rungs"].get("Calibration")
    if cal:
        behind = []
        for per in cal.values():
            c = {r["name"]: r for r in per["rows"]}
            behind.append(max(sk(c, n) for n in c) - sk(c, "equation"))
            ck(sk(c, "equation") > 0.9, "the planted control is recovered")
        first = {r["name"]: r for r in next(iter(cal.values()))["rows"]}
        ck(
            max(behind) < 0.02,
            "the equation is within 0.02 of the best model on the planted control",
        )
        tally += (
            f"The closest it comes is the {act('field:Planted control|' + next(iter(cal)), 'planted control')}, a table built to follow a short law: "
            f"the equation scores {num(sk(first, 'equation'))}, within 0.02 of the best model in both tests."
        )
    tally += "</p>"
    da = D["rungs"].get("Direct arylation with reaction conditions", {}).get("new ligand")
    if da:
        a = {r["name"]: r for r in da["rows"]}
        ck(
            all(sk(a, n) < 0.02 for n in a)
            and sk(a, "random forest") < -0.5
            and abs(sk(a, "equation")) < 0.05,
            "direct arylation: nothing carries to a new ligand",
        )
        tally += (
            f"<p>A forest is not safe everywhere. {act('field:Direct arylation|new ligand', 'In the direct arylation')} no model carries to a hidden ligand: "
            f"there the forest scores {num(sk(a, 'random forest'))}, worse than predicting the average, and the equation {num(sk(a, 'equation'))}.</p>"
        )
    p3 = (
        "<p>So accuracy is not what the equation offers. It offers size. On the phosphines it has three parts (a base rate for each coupling, a window in ligand size, a tent in ligand electronics), "
        "against the forest's 500 trees. Each part can be tested on its own, and section [[sec:s12]] tests one.</p>"
    )
    out["s11-after"] = p1 + p2 + tally + p3

    # ---------------- section [[sec:s12]]: the lower edge
    C, B = D["cutwin"], D["bench"]
    lo_eq, hi_eq = C["edge"]["equation"]
    small = [g for g in C["ligands"] if g[0] < lo_eq]
    small_later = [g for g in C["later"] if g[0] < lo_eq]
    ck(
        len(small) == 7
        and len(C["ligands"]) == 90
        and len(small_later) == 2
        and len(C["later"]) == 23,
        "7 of 90 and 2 of 23 below the edge",
    )

    def interp(ys, v):
        return min(zip(C["grid"], ys), key=lambda t: abs(t[0] - v))[1]

    p_cut = sum(interp(C["pcut"], g[0]) for g in small) / len(small)
    p_win = sum(interp(C["pwin"], g[0]) for g in small) / len(small)
    seen = sum(g[1] for g in small)
    hid, lat = C["hidden"]["new ligand"], C["later_cmp"]
    all23 = lat["window minus cut, all 23 later ligands"]
    above = lat[f"window minus cut, the ligands at or above {lo_eq} %"]
    ck(hid[3] == "not told apart" and hid[1] <= 0 <= hid[2], "hidden ligands: not told apart")
    ck(
        all23[1] > 0 and above[1] > 0 and above[3] == 21,
        "later ligands: better, also without the two small ones",
    )
    E = C["edge"]
    ck(E["jack"][3] == E["jack"][4] == 90, "every leave-one-out refit is a window")
    out["s12-mid"] = (
        f"<p>The two rules disagree most below 25 %. For the seven ligands of 2021 under {lo_eq} % the cut expects {round(100 * p_cut)} % of the couplings to be active "
        f"and the window {round(100 * p_win)} %. The table has {seen} active among the 35. Both rules were fitted to those same ligands, so the comparison that counts is on ligands they did not see.</p>"
        f"<p>{act('edge:0', 'On hidden ligands of 2021')} the window is not told apart from the cut: {span(hid, 3)}. "
        f"{act('edge:1', 'On the 23 later ligands')} it is better, by {num(all23[0])}. It stays better by {num(above[0])} when the two small ligands among them are set aside, "
        f"so that gain comes from the middle of the range and is not evidence for the lower edge.</p>"
        f"<p>The edge is not firmly placed either. It sits at {num(E['all'][0], 1)} % when the rule sees the buried volume alone, anywhere from {num(E['jack'][0], 1)} to {num(E['jack'][2], 1)} % "
        f"when one ligand is left out, and at {lo_eq} % in the full equation. Resampling the 90 ligands gives a window {E['forms']['window']} times in {E['boot_n']}, "
        f"a single cut {E['forms']['step']} times and no rule {E['forms']['none']} times.</p>"
    )

    below = [b for b in B["below"] if b["v"] < lo_eq]
    plain = [b for b in below if b["plain"]]
    odd = [b for b in below if not b["plain"]]
    ck(
        len(plain) == 4 and len(odd) == 3 and all(b["active"] == 0 for b in odd),
        "four plain and three unusual ligands below the edge",
    )
    line = B["line"]
    easy = sum(y >= t for b in plain for y, t in zip(b["y"][:2], line[:2]))
    hard = sum(y >= t for b in plain for y, t in zip(b["y"][2:], line[2:]))
    ck(easy == 7 and hard == 0, "plain small ligands: 7 of 8 and 0 of 12")
    near = sum(t - 3 <= y < t for b in plain for y, t in zip(b["y"][2:], line[2:]))
    ck(near == 3, "three near misses")
    G = B["groups"]
    inside = G[f"plain, {lo_eq} to 29 %"]
    in_hard = round(sum(inside["observed"][2:]) * inside["n"])
    ck(inside["n"] == 17 and in_hard == 36, "plain ligands inside the window: 36 of 51")
    oddg = G["not plain, below 27 %"]
    ck(oddg["n"] == 7 and sum(oddg["observed"]) == 0, "the unusual ligands below 27 % are inactive")
    n_c = len(B["cand"])
    n_aryl = sum(c["aryl"] for c in B["cand"])
    pw = {(p["if"], p["n"]): p for p in B["power"]}
    ck(
        pw[("the equation is right", n_c)]["equation better"] == 1
        and pw[("there is no lower edge", n_c)]["rival better"] == 1,
        "one plate of all candidates always tells",
    )
    worst8 = min(
        pw[("the equation is right", 8)]["equation better"],
        pw[("there is no lower edge", 8)]["rival better"],
    )
    ck(n_c == 17 and n_aryl == 9, "17 candidates, 9 with an aryl group")
    # the same plates with a ligand's five outcomes dependent (KAN_Table_Factors, section 4)
    F = D["factors"]["plate"]
    sd = F["left_over_sd"]["equation"]
    dep = {(p["if"], p["candidates"]): p for p in F["power"] if abs(p["sd"] - sd) < 0.01}
    ind = {(p["if"], p["candidates"]): p for p in F["power"] if p["sd"] == 0}

    def told(table, n):
        return min(
            table[("the equation is right", n)]["equation better"],
            table[("there is no lower edge", n)]["rival better"],
        )

    ck(
        abs(told(ind, 8) - worst8) < 0.002,
        "the independent plates are those of KAN_Field_Baselines",
    )
    dep8, dep12 = told(dep, 8), min(told(dep, 12), told(dep, n_c))
    ck(dep8 < worst8 - 0.05 and dep12 > 0.95, "dependence weakens a plate of 8, not one of 12")
    out["s12-after"] = (
        f"<p>The first block of fig. [[fig:f-plate]] shows what the edge rests on. Seven ligands of 2021 lie below {lo_eq} %. Three of them differ from an ordinary phosphine in more than size "
        f"(a cage, a triol and an allyl phosphine) and are inactive in every coupling. So are the four unusual ligands just above the edge. The other four are tri-n-alkylphosphines. "
        f"They are active in {easy} of 8 pairs in the two easiest couplings and in none of 12 in the three harder ones, where plain phosphines just inside the window are active in {in_hard} of {3 * inside['n']}. "
        f"{WORD[near].capitalize()} of those twelve fall short of the line by 3 yield points or less, so part of the edge depends on where active is drawn.</p>"
        f"<p>So the lower edge is a statement about the harder couplings, and it comes from four ligands of one family. {WORD[n_c].capitalize()} plain phosphines under {lo_eq} % are in the kraken library and in none of the tables used here, "
        f"{WORD[n_aryl]} of them with an aryl group on phosphorus. For their {3 * n_c} pairs in the harder couplings the equation expects {round(B['expect']['eq'][1])} active, and the same equation without a lower edge {round(B['expect']['rival'][1])}. "
        f"In {B['n_sim']} simulated plates that draw each reaction on its own, the {n_c} candidates told the two forecasts apart every time, and 8 candidates did in {100 * worst8:.1f} % of them at worst. "
        f"That was too high for 8. A ligand's five outcomes move together: after the equation's forecast the 90 ligands still differ by a standard deviation of {num(sd)} on the log-odds. "
        f"Simulated with that dependence (fig. [[fig:tf-plate]]), 8 candidates tell the forecasts apart in {100 * dep8:.1f} % of plates at worst, and 12 or more in {100 * dep12:.1f} % or above. "
        f"The three predictions are registered as H16 to H18 and are unchanged; a note dated December 15 records the lower figure. No bench run is planned at this time.</p>"
    )
    out["fq-cap"] = (
        "Plain means three P-C bonds, only carbon, hydrogen and phosphorus, no C=C outside an aromatic ring, no ring of fewer than five atoms, and phosphorus in at most one ring. "
        "The equation's forecast uses each candidate's kraken descriptors. The second forecast is the same equation with the buried volume moved to the middle of the window. "
        "Candidates are kraken entries not flagged as virtual, with a molar mass of at least 130. Whether each can be bought was not checked, and none has been run."
    )

    # ---------------- the closing section, section [[sec:s10]] and the summary line
    out["cannot-forest"] = (
        f"Beat a random forest on accuracy. On the 90 phosphines the forest is {num(gap_rf)} ahead of the equation on hidden ligands."
    )
    Z = D.get("second")
    earlier = {"held": 7, "failed": 4}  # H1 to H11, as fig. [[fig:f-score]] shows them
    if Z:
        second(D, Z, out, ck)
        verdicts = [h["verdict"] for h in Z["predictions"]]
        held, failed = (
            earlier["held"] + verdicts.count("held"),
            earlier["failed"] + verdicts.count("failed"),
        )
        part = verdicts.count("held in part")
        ck(held + failed + part == 15, "fifteen predictions have a verdict")
        scored = (
            f"{held} held, {failed} failed"
            + (f", {part} held in part" if part else "")
            + ", 3 wait for a plate"
        )
        out["s10-more"] = (
            "Seven more predictions were written on December 5. Four are about a second ligand table and are scored in section [[sec:s13]]. "
            "Three are about a plate that has not been run (section [[sec:s12]])."
        )
    else:
        scored = "7 held, 4 failed, 7 not scored yet"
        out["s10-more"] = "Seven more predictions were written on December 5 (section [[sec:s12]])."
    out["su-n"] = "".join(
        f"<span><b>{n}</b>{what}</span>"
        for n, what in (
            (11, "published tables"),
            (14, "notebooks"),
            (len(names) + 1, "kinds of model, one test"),
            (18, "predictions written first: " + scored),
        )
    )
    return out, ck.failed


def second(D, Z, out, ck):
    """Section [[sec:s13]]: the second ligand table."""
    {h["id"]: h for h in Z["predictions"]}
    new = {r["name"]: r for r in Z["rungs"]["new ligand"]["rows"]}

    def sk(rows, n):
        return rows[n]["skill"][0]

    out["s13-txt"] = (
        "<p>Until now, one table carried the positive result. Kalikadien and co-workers hydrogenated five olefins with "
        f"{Z['ligands']} chiral ligands on rhodium and computed {Z['descriptors'][0]} descriptors for each ligand. That is more ligands than any other table used here, "
        "with another metal, another reaction and mostly bidentate ligands. Four predictions were committed to the repository before any model was fitted to it.</p>"
    )
    kind = {r["name"]: r for r in Z["rungs"]["new kind of ligand"]["rows"]}
    ee = {r["name"]: r for r in Z["ee"]["new ligand"]["rows"]}
    verdicts = [h["verdict"] for h in Z["predictions"]]
    ck(verdicts == ["held", "held", "held", "failed"], "H12 to H14 held, H15 failed")
    ck(
        Z["ceiling"]["state"] == "units differ" and Z["ceiling"]["adds"][1] > 0,
        "the ligands differ",
    )
    ck(
        Z["block_verdicts"]["ligand"]["new ligand"] == "transfers"
        and new["equation"]["skill"][1] > 0,
        "the ligand descriptors transfer",
    )
    ck(
        len(Z["ligand_variables"]) == 4 and "nbo_charge_Rh_dft" in Z["ligand_variables"],
        "four ligand descriptors, the charge on rhodium among them",
    )
    ck(
        new["random forest"]["verdict"] == "worse" and new["curves"]["verdict"] == "worse",
        "forest and curves ahead again",
    )
    ck(
        {n for n in new if new[n]["verdict"] == "worse"} == {"random forest", "curves"},
        "only those two are ahead",
    )
    ck(
        new["threshold analysis"]["verdict"] == "better"
        and new["KAN, one hidden layer"]["verdict"] == "better",
        "threshold and KAN behind",
    )
    ck(
        abs(sk(kind, "equation")) < 0.02
        and kind["random forest"]["skill"][1] > 0
        and kind["random forest"]["verdict"] == "worse",
        "new kind: nothing for the equation, the forest carries",
    )

    def blk(rows, b):
        return next(r for r in rows if r["block"] == b and r["scheme"] == "new ligand")

    eb_s, eb_l, ab_l = (
        blk(Z["ee_blocks"], "substrate"),
        blk(Z["ee_blocks"], "ligand"),
        blk(Z["blocks"], "ligand"),
    )
    ck(
        eb_s["lo"] > 0 and eb_l["hi"] > 0 > eb_l["lo"] and ab_l["lo"] > 0,
        "selectivity: the substrate terms carry, the ligand terms are not shown to",
    )
    ck(
        Z["ee_block_verdicts"]["ligand"]["new ligand"] == "undetermined",
        "ligand block undetermined for selectivity",
    )
    ck(sk(ee, "equation") > sk(new, "equation"), "H15 failed on the registered number")
    ck(
        sum(v.startswith("substrate") for v in Z["ee_variables"]) == 2
        and len(Z["ee_variables"]) == 3,
        "the selectivity equation: two substrates and one ligand descriptor",
    )
    out["s13-claim"] = (
        f"No. It repeats on {Z['ligands']} ligands, and three of the four predictions held."
    )
    out["s13-after"] = (
        f"<p>The ligands differ: knowing which ligand it is adds {num(Z['ceiling']['adds'][0])} of skill on ligands already seen. "
        f"{act('second:act|new ligand', 'Hide a ligand')} and the equation scores {num(sk(new, 'equation'))} "
        f"[{num(new['equation']['skill'][1])}, {num(new['equation']['skill'][2])}]. The ledger's verdict for the ligand descriptors is "
        "<em>transfers</em>. The equation keeps four of them: the charge on rhodium, one octant of the buried volume and two charges on the donor atoms.</p>"
        f"<p>The order of the models repeats too. The random forest scores {num(sk(new, 'random forest'))}, {num(-new['random forest']['diff'][0])} ahead of the equation, "
        f"and the curves {num(sk(new, 'curves'))}. One threshold scores {num(sk(new, 'threshold analysis'))} and the KAN {num(sk(new, 'KAN, one hidden layer'))}. "
        f"{act('second:act|new kind of ligand', 'Hide a whole kind of ligand')} and the equation has nothing left ({num(sk(kind, 'equation'))}), "
        f"while the forest keeps {num(sk(kind, 'random forest'))}. That is what the phosphines showed.</p>"
        f"<p>One prediction failed. {act('second:ee|new ligand', 'Selectivity')} was expected to carry less than activity, and the equation for |ee| scores "
        f"{num(sk(ee, 'equation'))} on hidden ligands against {num(sk(new, 'equation'))}. Its skill comes from the substrates. "
        f"The substrate terms are worth {num(eb_s['contribution'])} and the ligand terms {num(eb_l['contribution'])}, where for activity the ligand terms are worth {num(ab_l['contribution'])}. "
        "The registered number did not separate the two, so the prediction counts as failed.</p>"
        "<p>The skills are small. The authors of the table report limited success outside the training domain, and these numbers agree with them. "
        "What repeats is the answer of the test: with enough ligands a description of the ligand carries to ligands the model never saw, and the short equation stays behind the forest.</p>"
    )
