// ================= December 2026: the summary, the field's models, the lower edge, the plate, a second table
(function () {
  const tri = (t) => `${sg(t[0])} [${sg(t[1])}, ${sg(t[2])}]`;
  const mix = (col, v) => `color-mix(in srgb, var(--${col}) ${Math.round(clamp(v, 0, 1) * 100)}%, var(--panel))`;

  // ---- a skeletal structure from atoms [x, y, label] and bonds [i, j, order]; one bond is one unit long
  function mol(host, M, label) {
    const W = 132, Hh = 78, pad = 10, xs = M.a.map((a) => a[0]), ys = M.a.map((a) => a[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const k = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1), (Hh - 2 * pad) / Math.max(y1 - y0, 1), 15);
    const X = (v) => W / 2 + (v - (x0 + x1) / 2) * k, Y = (v) => Hh / 2 + (v - (y0 + y1) / 2) * k;
    const s = S("svg", { viewBox: `0 0 ${W} ${Hh}`, class: "mol", role: "img", "aria-label": "Structure of " + label }, host);
    for (const [i, j, order] of M.b) {
      const a = M.a[i], b = M.a[j], ax = X(a[0]), ay = Y(a[1]), dx = X(b[0]) - ax, dy = Y(b[1]) - ay, L = Math.hypot(dx, dy) || 1;
      const t0 = a[2] ? 6 / L : 0, t1 = 1 - (b[2] ? 6 / L : 0), nx = -dy / L, ny = dx / L;
      if (t1 <= t0) continue;
      for (const off of order === 1 ? [0] : order === 2 ? [-1.3, 1.3] : [-2.4, 0, 2.4])
        S("line", { x1: ax + dx * t0 + nx * off, y1: ay + dy * t0 + ny * off, x2: ax + dx * t1 + nx * off, y2: ay + dy * t1 + ny * off }, s);
    }
    M.a.forEach((a, i) => {
      if (!a[2]) return;
      const nb = M.b.filter((b) => b[0] === i || b[1] === i).map((b) => M.a[b[0] === i ? b[1] : b[0]]);
      const flip = a[2].length > 1 && nb.length === 1 && nb[0][0] > a[0] + 0.2;   // the neighbor is to the right: HO, not OH
      const text = flip ? a[2].slice(1) + a[2][0] : a[2], dx = a[2].length > 1 ? (flip ? -1 : 1) * 2.9 * (a[2].length - 1) : 0;
      S("text", { x: X(a[0]) + dx, y: Y(a[1]) + 3.7, "text-anchor": "middle", class: a[2][0] === "P" ? "P" : "" }, s).textContent = text;
    });
    return s;
  }
  // five squares, one per coupling: kind "obs" (active or not), "eq" or "rival" (a probability)
  function squares(host, vals, kind, label, tipf) {
    const r = H("span", "sq5" + (kind === "obs" ? " obs" : ""), null, host);
    vals.forEach((v, i) => {
      const q = H("i", kind === "obs" && v ? "on" : "", null, r);
      if (kind !== "obs") q.style.background = mix(kind === "eq" ? "ink" : "blue", v);
      if (tipf) tipOn(q, tipf(v, i));
    });
    if (label) H("em", "", label, r);
    return r;
  }
  const shortName = (n) => { const t = n.split(" ").filter((w) => w.length >= 3 && w.length <= 8 && /^P|P$/.test(w)); return (n.length > 18 && n.includes(" ") && t.length ? t[0] : n).replace(/-/g, "\u2011"); };
  const ligCard = (host, m, cls) => { const c = H("div", "lig" + (cls || ""), null, host); mol(c, m.mol, m.name); const b = H("b", "", shortName(m.name), c); if (shortName(m.name).length < m.name.length) b.title = m.name; return c; };
  const statTile = (host, l, v, s) => { const d = H("div", "", null, host); H("div", "l", l, d); H("div", "v", v, d); H("div", "s", s, d); };

  // ---- every rung against the equation, on held-out molecules
  const NAMES = { "Phosphine ligation-state cliff": "90 phosphines", "Calibration": "Planted control", "Buchwald-Hartwig amination, DFT descriptors": "C-N coupling",
    "Direct arylation with reaction conditions": "Direct arylation", "Alcohol deoxyfluorination": "Deoxyfluorination" };
  const ORDER = ["one cut", "one window", "one rule", "threshold analysis", "linear model", "SISSO", "equation", "curves", "EBM, additive", "EBM, with pairs", "random forest", "gradient boosting", "KAN, one hidden layer"];
  const nice = (n) => n.replace(", one hidden layer", "");
  function ladder(host, says, set) {
    const rows = set.rows.slice().sort((a, b) => ORDER.indexOf(a.name) - ORDER.indexOf(b.name)), n = rows.length, lo = -0.6;
    const wide = (host.clientWidth || 600) >= 640;
    const F = frame(host, { h: 54 + n * 26, x: [lo, 1], y: [n - 0.5, -0.5], xt: [-0.5, 0, 0.5, 1], ml: wide ? 150 : 112, mr: wide ? 236 : 12, mt: 12, mb: 42, xlab: "skill on molecules the model never saw", label: "Skill of every model on held-out molecules, with intervals" });
    S("line", { class: "zero", x1: F.sx(0), x2: F.sx(0), y1: F.m.t, y2: F.h - F.m.b }, F.s);
    if (wide) { S("text", { x: F.w - F.m.r + 12, y: F.m.t + 2, class: "m" }, F.s).textContent = "skill"; S("text", { x: F.w - F.m.r + 62, y: F.m.t + 2, class: "m" }, F.s).textContent = "equation minus this model"; }
    rows.forEach((r, i) => {
      const [v, a, b] = r.skill, y = F.sy(i), eq = r.verdict === "focal";
      const col = eq ? "var(--ink)" : r.verdict === "worse" ? "var(--blue)" : "var(--faint)";
      if (eq) S("rect", { x: 0, y: y - 13, width: F.w, height: 26, rx: 6, fill: "var(--tile)" }, F.s);
      S("text", { x: F.m.l - 10, y: y + 4, "text-anchor": "end", class: eq ? "s" : "" }, F.s).textContent = nice(r.name);
      if (b > lo) S("line", { x1: F.sx(Math.max(a, lo)), x2: F.sx(Math.min(b, 1)), y1: y, y2: y, stroke: col, "stroke-width": eq ? 2.6 : 1.8, "stroke-linecap": "round" }, F.s);
      if (v >= lo) S("circle", { cx: F.sx(v), cy: y, r: eq ? 5.5 : 4.5, fill: r.verdict === "better" ? "var(--panel)" : col, stroke: col, "stroke-width": 1.8 }, F.s);
      else S("text", { x: F.sx(lo) + 2, y: y + 4, class: "m" }, F.s).textContent = "← " + f2(v);
      const word = eq ? "" : r.verdict === "worse" ? "better than the equation" : r.verdict === "better" ? "worse than the equation" : "not told apart from the equation";
      if (wide) {
        S("text", { x: F.w - F.m.r + 12, y: y + 4, class: "m" + (eq ? " s" : "") }, F.s).textContent = f2(v);
        if (!eq) S("text", { x: F.w - F.m.r + 62, y: y + 4, class: "m" + (r.verdict === "worse" ? " s" : "") }, F.s).textContent = `${sg(r.diff[0])} [${sg(r.diff[1])}, ${sg(r.diff[2])}]`;
      }
      tipOn(S("rect", { class: "hit", x: 0, y: y - 13, width: F.w, height: 26 }, F.s), eq ? `The equation: skill ${ci(r.skill)}. Every other row is compared with it.` : `${cap(nice(r.name))}: skill ${ci(r.skill)}, ${word}. Equation minus this model: ${tri(r.diff)}.`);
    });
    const by = (k) => rows.filter((r) => r.verdict === k).map((r) => nice(r.name));
    const list = (a) => (a.length ? a.join(", ") : "none");
    says.textContent = "";
    for (const [k, t] of [["worse", "Better than the equation: "], ["not told apart", "Not told apart from it: "], ["better", "Worse: "]]) { H("b", "", t, says); says.appendChild(document.createTextNode(list(by(k)) + ". ")); }
    H("span", "", `${set.units} ${set.units > 30 ? "molecules" : "groups"} held out in turn.`, says).style.color = "var(--muted)";
  }
  (function () {
    const tags = Object.keys(NEW.rungs), host = $("#fb-chart"), says = $("#fb-says");
    let ti = 0, si = 0;
    const shifts = () => Object.keys(NEW.rungs[tags[ti]]);
    function draw() {
      pills($("#fb-tables"), tags.map((t) => ({ label: NAMES[t] || t })), ti, (i) => { ti = i; si = 0; draw(); });
      pills($("#fb-shifts"), shifts().map((s) => ({ label: s.replace(/^new /, "a new ") })), si, (i) => { si = i; draw(); });
      ladder(host, says, NEW.rungs[tags[ti]][shifts()[si]]);
    }
    ACT.field = (a) => { const [t, s] = a.split("|"); ti = Math.max(0, tags.findIndex((x) => (NAMES[x] || x) === t)); si = Math.max(0, shifts().indexOf(s)); draw(); reveal("#f-field"); };
    redraws.push(draw); draw();
  })();

  // ---- one cut or a window
  (function () {
    const C = NEW.cutwin, E = C.edge, host = $("#fg-chart"), LO = E.equation[0];
    let later = 0;
    function draw() {
      press($("#fg-pills"), later);
      const F = frame(host, { h: 360, x: [20, 42], y: [0, 1.16], xt: [20, 25, 30, 35, 40], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], yfmt: pct, ml: 48, xlab: "minimum buried volume of the ligand (%)", ylab: "share of the ligand's couplings that are active", label: "One cut and one window over the ligands" });
      for (const [a, b, text] of [[E.jack[0], E.jack[2], "lower edge"], [E.jack_upper[0], E.jack_upper[2], "upper edge"]]) {
        S("rect", { class: "band", x: F.sx(a), y: F.m.t, width: F.sx(b) - F.sx(a), height: F.h - F.m.b - F.m.t }, F.s);
        S("text", { class: "s halo", x: (F.sx(a) + F.sx(b)) / 2, y: F.sy(1.09), "text-anchor": "middle" }, F.s).textContent = F.w > 520 ? `${text}: ${f1(a)} to ${f1(b)} %` : text;
      }
      S("path", { class: "ln f", d: path(C.grid.map((v, i) => [F.sx(v), F.sy(C.pcut[i])])), "stroke-dasharray": "6 4" }, F.s);
      S("path", { class: "ln r", d: path(C.grid.map((v, i) => [F.sx(v), F.sy(C.pwin[i])])) }, F.s);
      const jit = rng(7);
      if (!later) for (const [v, n, plain, name] of C.ligands) { const j = (jit() - 0.5) * 0.03; if (v <= 42) dot(F, v, n / 5 + j, plain ? "a" : "i", `${name}: ${f1(v)} %, active in ${n} of 5${plain ? "" : " (not a plain phosphine)"}`); }
      else for (const [v, n, m, name] of C.later) { const j = (jit() - 0.5) * 0.03; if (v <= 42) dot(F, v, n / m + j, "n", `${name}: ${f1(v)} %, active in ${n} of ${m}`, 5.5); }
      const L = $("#fg-legend"); L.textContent = "";
      const key = (cls, style, text) => { const k = H("span", "key", null, L), i = H("i", "sw " + cls, null, k); if (style) i.setAttribute("style", style); k.appendChild(document.createTextNode(text)); };
      if (!later) { key("i ring", "", "a plain phosphine of 2021"); key("ring", "opacity:.7", "another kind of ligand"); } else key("r ring", "", "a ligand published in 2024, run in two couplings");
      key("ln r", "", "one window"); key("ln", "background:repeating-linear-gradient(90deg, var(--faint) 0 6px, transparent 6px 10px)", "one cut"); key("band", "", "where an edge lands with one ligand left out");
    }
    const st = $("#fg-stat"), h = C.hidden["new ligand"], l = C.later_cmp["window minus cut, all 23 later ligands"];
    const verdict = (a, b) => (a > 0 ? "the window is better" : b < 0 ? "the cut is better" : "not told apart");
    const below = C.ligands.filter((r) => r[0] < LO).length, belowLater = C.later.filter((r) => r[0] < LO).length;
    const s3 = (v) => (v > 0 ? "+" : "") + f3(v);
    statTile(st, "window minus cut, hidden ligands of 2021", s3(h[0]), `[${s3(h[1])}, ${s3(h[2])}]: ${verdict(h[1], h[2])}`);
    statTile(st, "window minus cut, the 23 later ligands", s3(l[0]), `[${s3(l[1])}, ${s3(l[2])}]: ${verdict(l[1], l[2])}`);
    statTile(st, `ligands below ${LO} %`, `${below} of ${C.ligands.length}`, `and ${belowLater} of the ${C.later.length} later ones`);
    statTile(st, "resamples of the 90 that give a window", `${E.forms.window || 0} of ${E.boot_n}`, `a cut in ${E.forms.step || 0}, no rule in ${E.forms.none || 0}`);
    pills($("#fg-pills"), [{ label: "The 90 ligands of 2021" }, { label: "The 23 later ligands" }], 0, (i) => { later = i; draw(); });
    ACT.edge = (a) => { later = +a; draw(); reveal("#f-edge"); };
    redraws.push(draw); draw();
  })();

  // ---- what the lower edge rests on, and the plate
  (function () {
    const B = NEW.bench, rest = $("#fq-rest"), cand = $("#fq-cand"), ctrl = $("#fq-ctrl"), LO = NEW.cutwin.edge.equation[0];
    const rx = (i) => `Coupling ${i + 1} (${B.reactions[i]})`;
    const obs = (c, m) => squares(c, m.y.map((y, i) => (y >= B.line[i] ? 1 : 0)), "obs", `${m.y.filter((y, i) => y >= B.line[i]).length} of 5`, (v, i) => `${rx(i)}: ${m.y[i]} % yield in 2021, ${v ? "active" : "not active"}. The line is at ${B.line[i]} %.`);
    let edge = false;
    for (const m of B.below) {
      if (!edge && m.v >= LO) { edge = true; H("div", "edgebar", `${LO} %: the lower edge of the window`, rest); }
      const c = ligCard(rest, m, m.plain ? "" : " off");
      H("small", "", `${f1(m.v)} % · ${m.plain ? "plain" : "not plain"}`, c); obs(c, m);
    }
    const nb = B.below.filter((m) => m.v < LO);
    $("#fq-restn").textContent = `${nb.length} below the edge, ${nb.filter((m) => m.plain).length} of them plain`;
    $("#fq-candn").textContent = `${B.cand.length} in the kraken library`;
    for (const m of B.controls) { const c = ligCard(ctrl, m); H("small", "", `${f1(m.v)} % · ${m.v < LO ? "below the window" : m.v > NEW.cutwin.edge.equation[1] ? "above it" : "inside it"}`, c); obs(c, m); }
    let show = 2;
    function draw() {
      press($("#fq-pills"), show); cand.textContent = "";
      for (const m of B.cand) {
        const c = ligCard(cand, m);
        H("small", "", `${f1(m.v)} % · ${m.aryl ? "aryl on P" : "alkyl only"}`, c);
        if (show !== 1) squares(c, m.eq, "eq", "", (v, i) => `${rx(i)}: the equation gives ${pct(v)} for an active pair.`);
        if (show !== 0) squares(c, m.rival, "rival", "", (v, i) => `${rx(i)}: with no lower edge, ${pct(v)}.`);
      }
    }
    pills($("#fq-pills"), [{ label: "The equation" }, { label: "No lower edge" }, { label: "Both" }], show, (i) => { show = i; draw(); });
    const pw = (truth, n) => B.power.find((p) => p.if === truth && p.n === n), n = B.cand.length;
    const a = pw("the equation is right", n), b = pw("there is no lower edge", n), a8 = pw("the equation is right", 8), b8 = pw("there is no lower edge", 8);
    const st = $("#fq-stat");
    statTile(st, "active pairs expected in couplings 3 to 5", `${Math.round(B.expect.eq[1])} or ${Math.round(B.expect.rival[1])} of ${n * 3}`, `${f1(B.expect.eq[1])} from the equation, ${f1(B.expect.rival[1])} with no lower edge`);
    const both = (x, y) => (x > 0.9995 && y > 0.9995 ? "every time" : `${pct(x)} and ${pct(y)}`);
    statTile(st, `one plate of all ${n} tells the two forecasts apart`, both(a["equation better"], b["rival better"]), `in ${B.n_sim} simulated plates under each forecast`);
    statTile(st, "a plate of 8 of them", both(a8["equation better"], b8["rival better"]), "of plates: if the equation is right, and if there is no lower edge");
    const P = $("#fq-preds");
    for (const [id, title, text] of [
      ["H16", "The equation's forecast beats the forecast with no lower edge.", "Scored on every candidate pair of the plate. The interval of the difference has to lie above zero."],
      ["H17", "The edge shows in the three harder couplings.", "Fewer than a third of the candidate pairs are active in couplings 3, 4 and 5."],
      ["H18", "It does not show in the easiest coupling.", "At least half of the candidates are active in coupling 1."]]) {
      const d = H("div", "pred", null, P); H("span", "pillv", `${id}: no plate yet`, d); H("b", "", title, d); H("small", "", text, d);
    }
    ACT.plate = (k) => { show = +k; draw(); reveal("#fq-candh"); };
    draw();
  })();

  // ---- a second table with many ligands
  (function () {
    const T = NEW.second;
    if (!T) { for (const id of ["f-second", "s13", "s13-after", "nav13", "src-second"]) { const e = document.getElementById(id); if (e) e.hidden = true; } return; }
    const sets = [T.rungs, T.ee]; let si = 0, ti = 0;
    const keys = () => Object.keys(sets[ti]);
    function draw() {
      press($("#fk-target"), ti);
      pills($("#fk-shifts"), keys().map((s) => ({ label: s.replace(/^new /, "a new ") })), si, (i) => { si = i; draw(); });
      ladder($("#fk-chart"), $("#fk-says"), sets[ti][keys()[si]]);
    }
    pills($("#fk-target"), [{ label: "Active or not" }, { label: "Selectivity, |ee|" }], 0, (i) => { ti = i; si = Math.min(si, keys().length - 1); draw(); });
    const board = $("#fk-board");
    for (const h of T.predictions) {
      const d = H("div", "pred", null, board);
      H("span", "pillv " + (h.verdict === "held" ? "yes" : h.verdict === "failed" ? "no" : ""), `${h.id} ${h.verdict}`, d); H("b", "", h.short, d);
      for (const q of h.parts) {
        const letter = q.id.slice(h.id.length), line = H("small", "", (letter ? `(${letter}) ` : "") + (q.say || q.found) + " ", d);
        H("em", q.held ? "ok" : "ko", q.held ? "Held." : "Failed.", line); tipOn(line, "As the notebook prints it: " + q.found);
      }
    }
    ACT.second = (a) => { const [target, s] = a.split("|"); ti = target === "ee" ? 1 : 0; si = Math.max(0, keys().indexOf(s)); draw(); reveal("#f-second"); };
    redraws.push(draw); draw();
  })();

  // ---- the page in one screen: four thumbnails drawn from the data
  (function () {
    const vb = (w, h) => ({ viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet", "aria-hidden": "true" });
    // 1. every table and hidden component: skill on shuffled reactions, then with the molecules hidden
    const lines = [];
    for (const T of Object.values(DATA.ledger)) for (const sh of T.shifts) { const m = sh.models["gradient boosting"]; lines.push([m.ref[0], m.new[0]]); }
    const s1 = S("svg", vb(240, 84), $("#su-1")), y1 = (v) => 6 + (1 - clamp(v, -0.35, 1)) / 1.35 * 72;
    S("line", { x1: 40, x2: 200, y1: y1(0), y2: y1(0), stroke: "var(--faint)", "stroke-width": 1 }, s1);
    for (const [a, b] of lines) { const fall = b < 0.05; S("line", { x1: 40, y1: y1(a), x2: 200, y2: y1(b), stroke: fall ? "var(--red)" : "var(--ink)", "stroke-width": 1.5, "stroke-linecap": "round", opacity: fall ? 0.85 : 1 }, s1); }
    for (const [x, t, anchor] of [[34, "shuffled", "end"], [206, "hidden", "start"]]) S("text", { x, y: 12, "text-anchor": anchor, style: "font:400 9.5px var(--mono);fill:var(--muted)" }, s1).textContent = t;
    const fell = lines.filter((l) => l[1] < 0.05).length;
    $("#su-1t").textContent = `Often not. Gradient boosting falls to zero or below in ${fell} of ${lines.length} such tests, on five tables.`;
    // 2. the test: whole columns of the table are held back
    const s2 = S("svg", vb(240, 84), $("#su-2")), r2 = rng(5), hid = new Set([3, 9, 14, 20]);
    for (let c = 0; c < 24; c++) for (let r = 0; r < 5; r++) S("rect", { x: 1 + c * 10, y: 8 + r * 14, width: 8, height: 12, rx: 1.5, fill: "var(--ink)", "fill-opacity": (0.08 + 0.8 * Math.pow(r2(), 2.2) * (c > 4 && c < 15 ? 1 : 0.25)).toFixed(2) }, s2);
    for (const c of hid) S("rect", { x: c * 10, y: 6.5, width: 10, height: 71, rx: 2.5, fill: "none", stroke: "var(--red)", "stroke-width": 1.4 }, s2);
    // 3. the window over the 90 ligands
    const C = NEW.cutwin, s3 = S("svg", vb(240, 84), $("#su-3")), x3 = (v) => 6 + ((v - 20) / 22) * 228, y3 = (v) => 76 - v * 66;
    const [wa, wb] = C.edge.equation;
    S("rect", { x: x3(wa), y: 6, width: x3(wb) - x3(wa), height: 72, fill: "var(--red)", opacity: 0.1 }, s3);
    for (const [v, n] of C.ligands) if (v <= 42) S("circle", { cx: x3(v), cy: y3(n / 5), r: 2.2, fill: "var(--ink)", opacity: 0.55 }, s3);
    S("path", { d: path(C.grid.map((v, i) => [x3(v), y3(C.pwin[i])])), fill: "none", stroke: "var(--red)", "stroke-width": 1.8 }, s3);
    for (const v of [wa, wb]) S("text", { x: x3(v), y: 84, "text-anchor": "middle", style: "font:400 9.5px var(--mono);fill:var(--muted)" }, s3).textContent = v;
    const h10 = DATA.score.find((s) => s.id === "H10");
    $("#su-3t").textContent = "Read from 90 ligands screened in 2021. Of 23 ligands published in 2024, 74 % of those inside the window were active and 17 % of those outside."
      + (NEW.second ? ` On ${NEW.second.ligands} hydrogenation ligands a description of the ligand carried again.` : "");
    void h10;
    // 4. the two forecasts for the untested phosphines, couplings 3 to 5 lowest
    const B = NEW.bench, s4 = S("svg", vb(240, 84), $("#su-4")), n4 = B.cand.length, cw = Math.min(6.4, 104 / n4);
    [["eq", "ink", 4, "the equation"], ["rival", "blue", 128, "no lower edge"]].forEach(([k, col, x0, text]) => {
      B.cand.forEach((m, c) => m[k].forEach((v, r) => S("rect", { x: x0 + c * cw, y: 16 + r * 12, width: cw - 1, height: 10.5, rx: 1.2, fill: mix(col, v), stroke: "var(--tile2)", "stroke-width": 0.5 }, s4)));
      S("text", { x: x0, y: 10, style: "font:400 9.5px var(--mono);fill:var(--muted)" }, s4).textContent = text;
    });
    $("#su-4t").textContent = `${n4} small phosphines that no table has tested would settle it. In the three harder couplings one reading expects ${Math.round(B.expect.eq[1])} active pairs of ${n4 * 3}, the other ${Math.round(B.expect.rival[1])}.`;
  })();
})();
