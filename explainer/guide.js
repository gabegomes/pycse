// ================= the guide: the argument in seven steps, what a score means, the words of the page
// Everything here explains; no number is new. The tour reads the phosphine table and the scores of the
// notebooks. The skill figure fits two miniature predictors in the browser, as figs. [[fig:f-sand]] to [[fig:f-shape]] do.

// ---- the terms of the page: one dictionary for the list and for the notes on first use
const TERMS = [
  ["reaction table", "One row per reaction that was run: which molecules were used, numbers that describe them, and the outcome."],
  ["component", "One role in the reaction: ligand, substrate, base, solvent, additive. A table holds several molecules for each."],
  ["descriptor", "A computed number that describes a molecule, such as its buried volume or a partial charge. A model sees descriptors, not names."],
  ["model", "Anything that turns a row of descriptors into a predicted outcome."],
  ["lesson", "A statement a model makes about what helps, such as a window in one descriptor. It is what a screen is run to learn."],
  ["guess", "The forecast that uses no descriptor at all: the average outcome of the reactions the model was fitted on. Every skill is counted from it."],
  ["error", "How far forecasts fall from measurements. For a yield it is the mean squared miss. For a yes/no outcome it is the log loss, which charges most for a confident wrong answer."],
  ["skill", "The share of the guess's error that a model removes, on reactions held back. 1 is perfect, 0 is no better than the guess, below 0 is worse than the guess."],
  ["shuffled test", "Reactions are held back at random. Every molecule still has other reactions among those the model learns from."],
  ["strict test", "Every reaction of some molecules is held back. The model is scored on molecules it never saw, as at the bench."],
  ["interval", "The 95 % range of a skill, found by leaving out one molecule at a time and scoring again. Few molecules give a wide interval."],
  ["group of descriptors", "The descriptors of one component, judged together, because near-duplicates can stand in for each other."],
  ["what a group adds", "The skill the equation loses when that group of descriptors is taken out and the rest is fitted again."],
  ["verdict", "Read from the interval of what a group adds on hidden molecules. Above zero: transfers. Below zero: does not transfer. Across zero: undetermined."],
  ["one rule", "One cut or one window in a single descriptor. The shortest model that is still a lesson."],
  ["equation", "A few named shapes (a line, a step, a window), each on one descriptor, weighted and added. Each term is one lesson."],
  ["curves model", "One free curve for every descriptor, added up. No formula is assumed."],
  ["KAN", "A Kolmogorov-Arnold network: curves feeding curves, so that descriptors can act together."],
  ["ledger", "The list of verdicts: one for each group of descriptors and each kind of new molecule."],
  ["registered prediction", "A prediction written into the repository before the data it concerns were opened."],
  ["hidden molecule", "A molecule whose every reaction was held back while the model was fitted. The model is then scored on it as on a stranger."],
  ["active", "A reaction that counts as working. In the phosphine table: a yield of at least a quarter of the best yield of its coupling. Other tables state their own threshold."],
  ["buried volume", "The share of a sphere around the metal that the ligand fills, in percent, taken for the ligand's least crowded shape. A measure of its size."],
  ["window", "A range of one descriptor inside which the reaction works. It has a lower and an upper edge."],
  ["tree models", "Random forest and gradient boosting: many decision trees whose answers are combined. They can fit almost any pattern and have no formula to read."],
  ["ee", "Enantiomeric excess: how far a product is from an equal mixture of its two mirror-image forms. 0 is an equal mixture, 100 % is one form only."],
];
const DEF = Object.fromEntries(TERMS);

(function () {
  // the list
  const host = $("#terms-list");
  if (host) for (const [k, v] of TERMS) { const d = H("div", "", null, host); H("dt", "", k, d); H("dd", "", v, d); }

  // a note on the first use of a term in each section: dotted underline, shown on hover, focus or tap
  const WORDS = [
    [/\bskills?\b/i, "skill"], [/\b(?:a|the) guess\b/i, "guess"], [/\bshuffled (?:reactions|folds)\b/i, "shuffled test"],
    [/\bstrict (?:test|check)\b/i, "strict test"], [/\bdescriptors?\b/i, "descriptor"], [/\bcomponents?\b/i, "component"],
    [/\bintervals?\b/i, "interval"], [/\bverdicts?\b/i, "verdict"], [/\bledger\b/i, "ledger"], [/\bequation\b/i, "equation"],
    [/\bKANs?\b/, "KAN"], [/\bone rule\b/i, "one rule"], [/\bcurves model\b/i, "curves model"], [/\blessons?\b/i, "lesson"],
    [/\b(?:hidden|held out|left out)\b/i, "hidden molecule"], [/\bactive\b/i, "active"], [/\bburied volume\b/i, "buried volume"], [/\bwindow\b/i, "window"],
    [/\b(?:random forest|gradient boosting)\b/i, "tree models"], [/\|ee\||\bee\b/, "ee"], [/\b(?:does not transfer|transfers|undetermined)\b/, "verdict"],
    [/\bregistered\b/i, "registered prediction"], [/\bgroups? of descriptors\b/i, "group of descriptors"],
  ];
  const pop = H("div", "", null, document.body); pop.id = "def"; pop.hidden = true; pop.setAttribute("role", "tooltip");
  let open = null;
  function show(el) {
    open = el; pop.textContent = ""; H("b", "", el.dataset.term, pop); H("span", "", DEF[el.dataset.term], pop);
    pop.hidden = false;
    const r = el.getBoundingClientRect(), w = Math.min(320, window.innerWidth - 24);
    pop.style.width = w + "px";
    const x = clamp(r.left + r.width / 2 - w / 2, 12, window.innerWidth - w - 12);
    const h = pop.getBoundingClientRect().height, below = r.bottom + 8 + h < window.innerHeight;
    pop.style.left = x + "px"; pop.style.top = (below ? r.bottom + 8 : Math.max(8, r.top - h - 8)) + "px";
  }
  const hide = () => { open = null; pop.hidden = true; };
  let left = 0;                                        // at most two notes in a paragraph
  function mark(node, seen) {
    if (!left) return;
    if (node.nodeType === 3) {
      let text = node.nodeValue, best = null;
      for (const [re, key] of WORDS) { if (seen.has(key)) continue; const m = re.exec(text); if (m && (!best || m.index < best[0].index)) best = [m, key]; }
      if (!best) return;
      const [m, key] = best, after = node.splitText(m.index); after.nodeValue = after.nodeValue.slice(m[0].length);
      const t = document.createElement("span"); t.className = "term"; t.textContent = m[0]; t.dataset.term = key; t.tabIndex = 0; t.setAttribute("role", "button"); t.setAttribute("aria-label", `${m[0]}: ${DEF[key]}`);
      after.parentNode.insertBefore(t, after); seen.add(key); if (key === "group of descriptors") seen.add("descriptor"); left--; mark(after, seen);
    } else if (node.nodeType === 1 && !/^(A|BUTTON|CODE|B|SMALL|svg)$/.test(node.nodeName) && !node.classList.contains("term")) for (const c of [...node.childNodes]) mark(c, seen);
  }
  let seen = new Set();
  for (const el of $$(".l-page > *")) {
    if (el.matches(".sec")) seen = new Set();          // each section explains its words once
    if (el.id === "s-score" || el.id === "terms" || el.matches(".chap, .brief, .sum")) { if (el.id === "s-score") seen = new Set(WORDS.map((w) => w[1])); continue; }
    for (const p of el.matches(".txt") ? $$("p", el) : el.matches(".sec") ? $$(".txt p", el) : $$("figcaption", el)) { left = 2; mark(p, seen); }
  }
  document.addEventListener("pointerover", (ev) => { const t = ev.target.closest && ev.target.closest(".term"); if (t) show(t); else if (open && !pop.contains(ev.target)) hide(); });
  document.addEventListener("focusin", (ev) => { const t = ev.target.closest && ev.target.closest(".term"); if (t) show(t); else hide(); });
  document.addEventListener("click", (ev) => { const t = ev.target.closest && ev.target.closest(".term"); if (t) show(t); else hide(); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") hide(); });
  window.addEventListener("scroll", hide, { passive: true });
})();

// ================= the tour: the whole argument on the phosphine table
(function () {
  const P = DATA.phos, host = $("#ft-grid"), W = P.window, rows = [...P.reactions].sort((a, b) => b.active - a.active);
  const n = rows[0].pts.length, vs = rows[0].pts.map((p) => p[0]), inWin = (v) => v >= W[0] && v <= W[1];
  const L = DATA.ledger.ligand.shifts[0], M = L.models;
  const lad = NEW.factors && NEW.factors.ladder.find((t) => t.table === "phosphines, active");
  const r = rng(11), cellT = new Set(), colT = new Set();
  while (cellT.size < 90) cellT.add(Math.floor(r() * n * rows.length));
  while (colT.size < 18) colT.add(Math.floor(r() * n));
  // the lesson counted in the table, and on the ligands published later (active there: a yield of 10 % or more)
  const c = { in: [0, 0], out: [0, 0], lin: [0, 0], lout: [0, 0] };
  for (const R of rows) {
    for (const p of R.pts) { const k = inWin(p[0]) ? c.in : c.out; k[0] += p[2]; k[1]++; }
    for (const [v, y] of R.new || []) { const k = inWin(v) ? c.lin : c.lout; k[0] += y >= 10 ? 1 : 0; k[1]++; }
  }
  const share = (k) => pct(k[0] / k[1]), later = rows.find((R) => R.new && R.new.length).new.length;
  const act = c.in[0] + c.out[0];

  const stat = (host, big, text) => { const d = H("div", "tstat", null, host); H("b", "", big, d); H("span", "", text, d); };
  function board(host, hidden) {
    H("p", "sb-d", "Skill is the share of a blind guess's error that a model removes. 1 is perfect. 0 is no better than always saying the average.", host);
    const b = H("div", "sb", null, host), head = H("div", "sb-r sb-h", null, b);
    H("span", "", "skill of", head); H("span", "", "on shuffled reactions", head); H("span", "", "on hidden ligands", head);
    const list = [["equation", M.equation], ["curves", M.curves], ["gradient boosting", M["gradient boosting"]]];
    if (lad) list.unshift(["names only, no chemistry", { ref: lad.ranks[0], new: null }]);
    for (const [name, v] of list) {
      const row = H("div", "sb-r", null, b); H("span", "sb-n", name, row);
      for (const [val, cls, on] of [[v.ref, "", true], [v.new, " h", hidden]]) {
        const cell = H("span", "sb-c" + cls, null, row);
        if (!on) { H("em", "", "?", cell); continue; }
        if (!val) { H("em", "", "no answer", cell); continue; }
        H("i", "", null, H("span", "trk", null, cell)).style.width = (clamp(val[0], 0, 0.62) / 0.62 * 100).toFixed(1) + "%"; H("b", "", f2(val[0]), cell);
      }
    }
  }
  const NICE = { "ligand sterics": "Size of the ligand", "ligand electronics": "Electronics of the ligand", "substrate pair": "Which coupling it is" };
  const STEPS = [
    { k: "A screen", h: "Ninety ligands, five couplings, 450 reactions.",
      p: "Each phosphine ligand was tried in five nickel-catalyzed Suzuki couplings. One tile is one reaction, and a darker tile is a higher yield. The ligands run from small on the left to bulky on the right.",
      x: (e) => { stat(e, String(n * rows.length), "reactions in the table"); stat(e, String(act), "of them count as active: the yield reaches a quarter of the best yield of its coupling"); } },
    { k: "A lesson", h: "A model fitted to the table says where the active ligands are.",
      p: `It says: a ligand works when its buried volume, a measure of its size, lies between ${W[0]} and ${W[1]} %. A statement of this kind is what a screen is run to learn. This page calls it a lesson.`,
      x: (e) => { stat(e, share(c.in), "of the reactions inside the window are active"); stat(e, share(c.out), "of those outside"); } },
    { k: "The question", h: "Will the lesson hold for a ligand that is not in the table?",
      p: "The next ligand has not been run. A model can describe the 90 ligands it has seen very well and still be wrong about the 91st. The goal of this page is to tell which lessons deserve trust before that ligand is run.",
      x: (e) => { const a = H("div", "tcase", null, e); H("b", "", "If the model learned why ligands work,", a); H("span", "", "the lesson holds for the next one.", a);
        const b = H("div", "tcase", null, e); H("b", "", "If it learned which ligands work,", b); H("span", "", "it has nothing to say about the next one.", b); } },
    { k: "The usual check", h: "Hold back reactions at random. Every ligand stays in view.",
      p: "A fifth of the reactions is held back, the model is fitted to the rest and predicts the ones held back. The outlined tiles are one such draw. Each of their ligands still has other reactions in the fit, so a model can pass by remembering ligands. One that is given only the ligands' names scores as high as the best of the others.",
      x: (e) => board(e, false) },
    { k: "The strict check", h: "Hold back whole ligands. Now the model meets strangers.",
      p: "Every reaction of a fifth of the ligands is held back, which is the situation at the bench. The names-only model has no answer. What the others keep is what they learned from the descriptors. With 90 ligands they keep most of it. In most tables they do not.",
      x: (e) => board(e, true) },
    { k: "A verdict", h: "Take one lesson out and score again.",
      p: `Without the size descriptors the equation loses ${f2(L.cells["ligand sterics"][0])} of skill on hidden ligands, and the interval stays above zero. So the lesson about size gets the verdict "transfers". Every group of descriptors in every table is judged this way, and the list of verdicts is the ledger.`,
      x: (e) => { const hd = H("div", "tver tv-h", null, e); H("span", "", "group of descriptors", hd); H("span", "", "skill it adds, ligands hidden", hd); H("span", "", "verdict", hd);
        for (const [name, v] of Object.entries(L.cells)) { const d = H("div", "tver", null, e); H("b", "", NICE[name] || cap(name), d); H("span", "", sci(v), d); H("span", "pillv " + (v[3] === "transfers" ? "yes" : v[3] === "does not transfer" ? "no" : ""), v[3], d); } } },
    { k: "New ligands", h: `${later} phosphines published three years later.`,
      p: `They are not among the 90, and were run in two of the five couplings. The window was applied to them unchanged, and the prediction had been written down first. The red-edged tiles are those ligands, placed where their size puts them.`,
      x: (e) => { stat(e, share(c.lin), `of their ${c.lin[1]} reactions inside the window were active`); stat(e, share(c.lout), `of the ${c.lout[1]} outside`); } },
  ];
  let step = 0, first = true;
  const sbar = $("#ft-steps");
  STEPS.forEach((s, i) => { const b = H("button", "", null, sbar); b.type = "button"; H("small", "", "STEP " + (i + 1), b); H("b", "", s.k, b); b.addEventListener("click", () => go(i)); });
  function draw() {
    host.textContent = "";
    const w = host.clientWidth, wide = w > 720, gut = wide ? 200 : 0, ghost = wide ? 46 : 22, top = 30, cw = (w - gut - ghost) / n, ch = wide ? 24 : 18, gap = cw > 6 ? 1.6 : 0.7;
    const h = top + rows.length * ch + 42, s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "The phosphine table as a grid of 450 tiles, one per reaction, shaded by yield" }, host);
    const lesson = step === 1 || step === 2 || step >= 5, dimOut = step === 1 || step === 5, laterOn = step === 6;
    const i0 = vs.findIndex((x) => x >= W[0]), i1 = vs.length - 1 - [...vs].reverse().findIndex((x) => x <= W[1]);
    const bx0 = gut + i0 * cw, bx1 = gut + (i1 + 1) * cw - gap;
    if (lesson) {
      S("path", { class: "br", d: `M${bx0},${top - 5} v-7 H${bx1} v7` }, s);
      S("text", { class: "s", x: (bx0 + bx1) / 2, y: top - 17, "text-anchor": "middle" }, s).textContent = wide ? `buried volume ${W[0]} to ${W[1]} %` : `${W[0]} to ${W[1]} %`;
    }
    let k = 0;
    rows.forEach((R, ri) => {
      const has = R.new && R.new.length;
      if (wide) S("text", { class: "m" + (laterOn && has ? " s" : ""), x: gut - 10, y: top + ri * ch + ch / 2 + 4, "text-anchor": "end", opacity: laterOn && !has ? 0.45 : 1 }, s).textContent = R.chip;
      R.pts.forEach((p, ci2) => {
        const x = gut + ci2 * cw, y = top + ri * ch, id = ri * n + ci2;
        let o = 0.06 + 0.94 * Math.pow(p[1] / 100, 0.8);
        if (laterOn) o *= has ? 0.3 : 0.14; else if (dimOut && !inWin(p[0])) o *= 0.45;
        const rect = S("rect", { class: "c", x, y, width: cw - gap, height: ch - gap, rx: 1.5, "fill-opacity": o.toFixed(3) }, s);
        if (first) rect.setAttribute("style", `animation:pop .45s both;animation-delay:${ci2 * 6}ms`);
        tipOn(rect, `Buried volume ${p[0]} %, yield ${p[1]} %. ${cap(R.full)}.`);
        if (step === 3 && cellT.has(id)) S("rect", { class: "t", x: x - 0.4, y: y - 0.4, width: cw - gap + 0.8, height: ch - gap + 0.8, rx: 1.5, "pointer-events": "none", style: `animation-delay:${(k++ * 5)}ms` }, s);
      });
      if (laterOn && has) {
        let slot = -1;
        for (const [v, yv, name] of [...R.new].sort((a, b) => a[0] - b[0])) {
          slot = Math.max(slot + 1, vs.filter((x) => x < v).length - 0.5);
          const x = gut + slot * cw, y = top + ri * ch;
          const t = S("rect", { class: "nw", x, y, width: cw - gap, height: ch - gap, rx: 1.5, "fill-opacity": (0.06 + 0.94 * Math.pow(Math.min(yv, 100) / 100, 0.8)).toFixed(3), style: `animation-delay:${(k++ * 30)}ms` }, s);
          tipOn(t, `${name}, published in 2024: buried volume ${v} %, yield ${yv} %.`);
        }
      }
    });
    if (step === 4) for (const col of [...colT].sort((a, b) => a - b)) S("rect", { class: "t", x: gut + col * cw - 0.6, y: top - 1, width: cw - gap + 1.2, height: rows.length * ch - gap + 2, rx: 2, "pointer-events": "none", style: `animation-delay:${(k++ * 25)}ms` }, s);
    if (step === 2) {                                   // the ligand nobody has run
      const gx = gut + n * cw + (wide ? 16 : 6), gw = Math.max(cw - gap, wide ? 12 : 8);
      rows.forEach((R, ri) => S("rect", { class: "gh", x: gx, y: top + ri * ch, width: gw, height: ch - gap, rx: 1.5, style: `animation-delay:${ri * 70}ms` }, s));
      S("text", { class: "s", x: gx + gw / 2, y: top - 8, "text-anchor": "middle" }, s).textContent = "?";
    }
    const yb = top + rows.length * ch + 4;
    for (const mark of wide ? [22, 24, 26, 28, 30, 32, 35, 40, 50] : [22, 26, 30, 35, 50]) {
      const i = vs.findIndex((x) => x >= mark); if (i < 0) continue;
      S("line", { class: "axis", x1: gut + i * cw, x2: gut + i * cw, y1: yb, y2: yb + 4 }, s);
      S("text", { x: gut + i * cw, y: yb + 16, "text-anchor": "middle" }, s).textContent = mark;
    }
    S("text", { x: w, y: yb + 36, "text-anchor": "end" }, s).textContent = wide ? "90 ligands in order of minimum buried volume (%)" : "90 ligands by buried volume (%)";
    S("text", { x: 0, y: yb + 36 }, s).textContent = "yield 0";
    [0, 25, 50, 75, 100].forEach((y, i) => S("rect", { class: "c", x: 44 + i * 11, y: yb + 27, width: 9, height: 9, rx: 1.5, "fill-opacity": (0.06 + 0.94 * Math.pow(y / 100, 0.8)).toFixed(2) }, s));
    S("text", { x: 44 + 5 * 11 + 3, y: yb + 36 }, s).textContent = "100 %";
    first = false;
  }
  function go(i) {
    step = clamp(i, 0, STEPS.length - 1);
    const st = STEPS[step];
    [...sbar.children].forEach((b, j) => { b.setAttribute("aria-pressed", String(j === step)); b.classList.toggle("done", j < step); });
    $("#ft-k").textContent = `step ${step + 1} of ${STEPS.length}`; $("#ft-h").textContent = st.h; $("#ft-p").textContent = st.p;
    const x = $("#ft-x"); x.textContent = ""; st.x(x);
    $("#ft-prev").disabled = step === 0; $("#ft-next").textContent = step === STEPS.length - 1 ? "Start again" : "Next step";
    draw();
  }
  $("#ft-prev").addEventListener("click", () => go(step - 1));
  $("#ft-next").addEventListener("click", () => go(step === STEPS.length - 1 ? 0 : step + 1));
  sbar.addEventListener("keydown", (ev) => { if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") { go(step + (ev.key === "ArrowRight" ? 1 : -1)); sbar.children[step].focus(); ev.preventDefault(); } });
  redraws.push(draw); go(0);
})();

// ================= what skill measures: hidden ligands, the guess, a model, and the share of the error removed
(function () {
  const R = DATA.phos.reactions.find((q) => q.roman === "II") || DATA.phos.reactions[0], pts = R.pts, n = pts.length, host = $("#sk-chart");
  const KINDS = [
    { id: "guess", label: "The guess itself", say: "the guess" },
    { id: "near", label: "Copy the most similar ligand", say: "copying" },
    { id: "rule", label: "One rule: a window of size", say: "the rule" },
  ];
  let seed = 4, round = 0, kind = 2, shown = new Set([0]);
  const mean = (a) => a.reduce((u, v) => u + v, 0) / a.length;
  function folds() {
    const r = rng(seed), idx = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    return [0, 1, 2, 3, 4].map((k) => idx.filter((_, i) => i % 5 === k));
  }
  function fitRule(tr) {                              // the window on buried volume that leaves the least squared error
    const xs = [...new Set(tr.map((i) => pts[i][0]))].sort((a, b) => a - b), cuts = xs.slice(1).map((v, i) => (v + xs[i]) / 2);
    const ord = [...tr].sort((a, b) => pts[a][0] - pts[b][0]), ys = ord.map((i) => pts[i][1]), xo = ord.map((i) => pts[i][0]);
    const c1 = [0], c2 = [0]; ys.forEach((y, i) => { c1.push(c1[i] + y); c2.push(c2[i] + y * y); });
    const pos = cuts.map((cut) => xo.findIndex((x) => x > cut)), N = ys.length;
    let best = null;
    for (let a = 0; a < cuts.length; a++) for (let b = a + 1; b < cuts.length; b++) {
      const i = pos[a], j = pos[b], ni = j - i, no = N - ni; if (ni < 3 || no < 3) continue;
      const si = c1[j] - c1[i], so = c1[N] - si, sse = c2[N] - si * si / ni - so * so / no;
      if (!best || sse < best.sse) best = { sse, a: cuts[a], b: cuts[b], hi: si / ni, lo: so / no };
    }
    return best;
  }
  function run(k, hid) {
    const set = new Set(hid), tr = [...Array(n).keys()].filter((i) => !set.has(i)), g = mean(tr.map((i) => pts[i][1]));
    let f, rule = null;
    if (k === "guess") f = () => g;
    else if (k === "near") f = (x) => { let b = tr[0]; for (const i of tr) if (Math.abs(pts[i][0] - x) < Math.abs(pts[b][0] - x)) b = i; return pts[b][1]; };
    else { rule = fitRule(tr); f = (x) => (x > rule.a && x < rule.b ? rule.hi : rule.lo); }
    const pred = hid.map((i) => f(pts[i][0]));
    const sg2 = hid.reduce((u, i) => u + (pts[i][1] - g) ** 2, 0), sm = hid.reduce((u, i, j) => u + (pts[i][1] - pred[j]) ** 2, 0);
    return { g, pred, rule, sg: sg2, sm, eg: sg2 / hid.length, em: sm / hid.length, skill: 1 - sm / sg2, ntr: tr.length };
  }
  function draw() {
    const F5 = folds(), hid = F5[round], K = KINDS[kind], res = F5.map((h) => run(K.id, h)), cur = res[round], set = new Set(hid);
    const F = frame(host, { h: 330, x: [20, 46], y: [0, 100], yt: [0, 25, 50, 75, 100], xt: [20, 25, 30, 35, 40, 45], xlab: "minimum buried volume of the ligand (%)", ylab: "yield (%)", mr: 16, label: "Yield against ligand size, with the hidden ligands, the guess and a model's forecasts" });
    const cx = (v) => F.sx(Math.min(v, 46));
    pts.forEach((p, i) => { if (!set.has(i)) S("circle", { class: "d f", cx: cx(p[0]), cy: F.sy(p[1]), r: 3 }, F.s); });
    S("line", { class: "gl", x1: F.m.l, x2: F.w - F.m.r, y1: F.sy(cur.g), y2: F.sy(cur.g) }, F.s);
    S("text", { class: "halo s", x: F.w - F.m.r - 4, y: F.sy(cur.g) - 7, "text-anchor": "end" }, F.s).textContent = `the guess, ${Math.round(cur.g)} %`;
    if (cur.rule) {
      const q = cur.rule;
      S("path", { class: "ln r", d: path([[F.m.l, F.sy(q.lo)], [F.sx(q.a), F.sy(q.lo)], [F.sx(q.a), F.sy(q.hi)], [F.sx(q.b), F.sy(q.hi)], [F.sx(q.b), F.sy(q.lo)], [F.w - F.m.r, F.sy(q.lo)]]) }, F.s);
    }
    hid.forEach((i, j) => {
      const p = pts[i], x = cx(p[0]), y = F.sy(p[1]);
      S("line", { class: "ms g", x1: x - 2.5, x2: x - 2.5, y1: y, y2: F.sy(cur.g) }, F.s);
      if (K.id !== "guess") {
        S("line", { class: "ms r", x1: x + 2.5, x2: x + 2.5, y1: y, y2: F.sy(cur.pred[j]) }, F.s);
        if (K.id === "near") S("line", { class: "ln r", x1: x - 3, x2: x + 8, y1: F.sy(cur.pred[j]), y2: F.sy(cur.pred[j]) }, F.s);
      }
    });
    hid.forEach((i, j) => dot(F, Math.min(pts[i][0], 46), pts[i][1], "a", `Hidden ligand: buried volume ${pts[i][0]} %, measured yield ${pts[i][1]} %. The guess says ${Math.round(cur.g)} %` + (K.id === "guess" ? "." : `, ${K.id === "near" ? "its nearest neighbor gave" : "the rule says"} ${Math.round(cur.pred[j])} %.`), 5));
    // the arithmetic
    const m = $("#sk-math"); m.textContent = "";
    const top = Math.max(cur.eg, cur.em);
    for (const [name, e, cls] of [["the guess misses by", cur.eg, "g"], [K.id === "guess" ? "the guess misses by" : cap(K.say) + " misses by", cur.em, "r"]]) {
      const row = H("div", "er", null, m); H("span", "", name, row);
      const bar = H("span", "eb", null, row); H("i", cls, null, bar).style.width = (e / top * 100).toFixed(1) + "%";
      H("b", "", Math.round(e).toLocaleString("en-US"), row); H("small", "", `mean squared miss, or about ${Math.round(Math.sqrt(e))} points of yield per ligand`, row);
    }
    const eq = H("p", "sk-eq", null, m);
    eq.append("skill = 1 − "); H("i", "r", Math.round(cur.em).toLocaleString("en-US"), eq); eq.append(" / "); H("i", "g", Math.round(cur.eg).toLocaleString("en-US"), eq); eq.append(" = "); H("b", "", f2(cur.skill), eq);
    const says = K.id === "guess" ? "The guess removes none of its own error. By definition its skill is 0."
      : cur.skill > 0.005 ? `${cap(K.say)} removes ${Math.round(cur.skill * 100)} % of the guess's error on these ${hid.length} ligands.`
      : cur.skill < -0.005 ? `${cap(K.say)} misses by more than the guess does. Saying the average would have been the better forecast for these ${hid.length} ligands.`
      : `${cap(K.say)} does no better than the guess on these ${hid.length} ligands.`;
    H("p", "sk-say", says, m);
    // the five rounds on the scale of skill
    const st = $("#sk-strip"); st.textContent = "";
    const w = Math.max(240, st.clientWidth), h = 74, lo = -1, x = (v) => 14 + (clamp(v, lo, 1) - lo) / (1 - lo) * (w - 28);
    const s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "The skill of each round on a scale from below zero to one" }, st);
    S("line", { class: "axis", x1: x(lo), x2: x(1), y1: 30, y2: 30 }, s);
    for (const [v, t] of [[-1, "−1"], [-0.5, "−0.5"], [0, "0: the guess"], [0.5, "0.5"], [1, "1: perfect"]]) {
      S("line", { class: v === 0 ? "zero" : "axis", x1: x(v), x2: x(v), y1: v === 0 ? 14 : 26, y2: 34 }, s);
      S("text", { class: v === 0 || v === 1 ? "s" : "", x: x(v), y: 50, "text-anchor": v === 1 ? "end" : v === -1 ? "start" : "middle" }, s).textContent = t;
    }
    S("text", { x: x(-0.5), y: 66, "text-anchor": "middle" }, s).textContent = w > 520 ? "worse than the guess" : "worse";
    S("text", { x: x(0.5), y: 66, "text-anchor": "middle" }, s).textContent = w > 520 ? "better than the guess" : "better";
    res.forEach((q, i) => { if (!shown.has(i)) return;
      const off = q.skill < lo, g = S("g", {}, s);
      if (off) S("path", { d: `M${x(lo) - 9},30 l8,-5 v10 z`, fill: i === round ? "var(--red)" : "var(--faint)" }, g);
      else S("circle", { cx: x(q.skill), cy: 30, r: i === round ? 6.5 : 4.5, fill: i === round ? "var(--red)" : "var(--faint)", stroke: "var(--panel)", "stroke-width": 1.5 }, g);
      tipOn(g, `Round ${i + 1}: skill ${f2(q.skill)}`); });
    const all = shown.size === 5, pooled = 1 - res.reduce((u, q) => u + q.sm, 0) / res.reduce((u, q) => u + q.sg, 0);
    if (all) { tipOn(S("path", { d: `M${x(pooled)},22 l6,-9 h-12 z`, fill: "var(--ink)" }, s), `All five rounds pooled: skill ${f2(pooled)}`); S("text", { class: "s", x: x(pooled), y: 9, "text-anchor": "middle" }, s).textContent = "all five"; }
    $("#sk-round").textContent = all ? `All five rounds: every ligand has been hidden once. Pooled, the skill is ${f2(pooled)}. The rounds ran from ${f2(Math.min(...res.map((q) => q.skill)))} to ${f2(Math.max(...res.map((q) => q.skill)))}.`
      : `Round ${round + 1} of 5: ${hid.length} ligands hidden, skill ${f2(cur.skill)}. Hide the next fifth and the number changes.`;
    $("#sk-next").textContent = all ? "Shuffle the ligands and start again" : "Hide the next fifth";
    press($("#sk-kinds"), kind);
  }
  pills($("#sk-kinds"), KINDS, kind, (i) => { kind = i; draw(); });
  $("#sk-next").addEventListener("click", () => { if (shown.size === 5) { seed++; round = 0; shown = new Set([0]); } else { round = (round + 1) % 5; shown.add(round); } draw(); });
  redraws.push(draw); draw();
  // for scale: three results of the study
  const A = DATA.ledger.arylation.shifts[0].models["gradient boosting"], E = DATA.ledger.ligand.shifts[0].models.equation;
  const ex = $("#sk-real");
  for (const [v, t] of [[A.ref[0], "gradient boosting on shuffled reactions of the direct arylation table"], [E.new[0], "the equation on hidden phosphines"], [A.new[0], "the same gradient boosting on a hidden ligand of the direct arylation table"]]) { const d = H("div", "", null, ex); H("b", "", f2(v), d); H("span", "", t, d); }
})();

// ================= from a score to a verdict: the rule of the package, on a handle that can be dragged
(function () {
  const host = $("#vd-chart"), LO = -1.3, HI = 0.6, TOL = 0.005;
  const T = DATA.ledger, cell = (t, s, b) => T[t].shifts.find((q) => q.name === s).cells[b];
  const CASES = [
    { label: "Size, 90 phosphines", v: cell("ligand", "new ligand", "ligand sterics"), say: "the size descriptors of the ligand, 90 ligands hidden in turn" },
    { label: "Electronics, 90 phosphines", v: cell("ligand", "new ligand", "ligand electronics"), say: "the electronic descriptors of the ligand, the same 90 ligands" },
    { label: "Alcohol, 37 alcohols", v: cell("deoxyf", "new alcohol", "alcohol"), say: "the descriptors of the alcohol in the deoxyfluorination table" },
    { label: "Base, 3 bases", v: cell("buchwald", "new base", "base"), say: "the descriptors of the base in the C-N coupling table, which has three bases" },
  ];
  let p = CASES[0].v[0], lo = CASES[0].v[1], hi = CASES[0].v[2], cur = 0, drag = null, geo = null;
  const side = () => (lo > 0 && p >= TOL ? "transfers" : hi < 0 && p <= -TOL ? "does not transfer" : "undetermined");
  for (const c of CASES) console.assert(c.v[3] === (c.v[1] > 0 && c.v[0] >= TOL ? "transfers" : c.v[2] < 0 && c.v[0] <= -TOL ? "does not transfer" : "undetermined"), "verdict rule", c.label);
  function draw() {
    host.textContent = "";
    const w = Math.max(260, host.clientWidth), h = 190, ml = 12, mr = 12, x = (v) => ml + (clamp(v, LO, HI) - LO) / (HI - LO) * (w - ml - mr), inv = (px) => LO + (px - ml) / (w - ml - mr) * (HI - LO);
    const s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "group", "aria-label": "An effect and its interval on an axis of skill, with the verdict it gets" }, host), v = side();
    geo = { x, inv };
    const col = v === "transfers" ? "var(--ink)" : v === "does not transfer" ? "var(--red)" : "var(--faint)";
    S("rect", { x: x(LO), y: 44, width: x(0) - x(LO), height: 86, fill: "var(--red)", opacity: 0.05 }, s);
    S("rect", { x: x(0), y: 44, width: x(HI) - x(0), height: 86, fill: "var(--ink)", opacity: 0.045 }, s);
    S("text", { class: "m", x: x(LO) + 4, y: 60 }, s).textContent = w > 560 ? "the group makes forecasts worse" : "worse";
    S("text", { class: "m", x: x(HI) - 4, y: 60, "text-anchor": "end" }, s).textContent = w > 560 ? "the group makes forecasts better" : "better";
    S("line", { class: "zero", x1: x(0), x2: x(0), y1: 36, y2: 136 }, s);
    S("line", { class: "axis", x1: x(LO), x2: x(HI), y1: 136, y2: 136 }, s);
    for (const t of [-1, -0.5, 0, 0.5]) { S("line", { class: "axis", x1: x(t), x2: x(t), y1: 136, y2: 140 }, s); S("text", { x: x(t), y: 154, "text-anchor": "middle" }, s).textContent = minus(t); }
    S("text", { x: (x(LO) + x(HI)) / 2, y: 176, "text-anchor": "middle" }, s).textContent = w > 560 ? "skill the group of descriptors adds, with its molecules hidden" : "skill the group adds, molecules hidden";
    S("line", { x1: x(lo), x2: x(hi), y1: 96, y2: 96, stroke: col, "stroke-width": 3, "stroke-linecap": "round" }, s);
    if (lo < LO) S("path", { d: `M${x(LO) - 1},96 l9,-6 v12 z`, fill: col }, s);
    for (const [k, val] of [["lo", lo], ["hi", hi]]) {
      if (val < LO) continue;
      S("line", { x1: x(val), x2: x(val), y1: 84, y2: 108, stroke: col, "stroke-width": 3, "stroke-linecap": "round" }, s);
      S("rect", { class: "grab", x: x(val) - 14, y: 72, width: 28, height: 48, "data-k": k, tabindex: 0, role: "slider", "aria-label": k === "lo" ? "Lower end of the interval" : "Upper end of the interval", "aria-valuemin": LO, "aria-valuemax": HI, "aria-valuenow": val.toFixed(2) }, s);
    }
    S("circle", { cx: x(p), cy: 96, r: 8, fill: col, stroke: "var(--panel)", "stroke-width": 2 }, s);
    S("rect", { class: "grab", x: x(p) - 13, y: 80, width: 26, height: 32, "data-k": "p", tabindex: 0, role: "slider", "aria-label": "The effect", "aria-valuemin": LO, "aria-valuemax": HI, "aria-valuenow": p.toFixed(2) }, s);
    S("text", { class: "s", x: clamp(x(p), 70, w - 70), y: 30, "text-anchor": "middle" }, s).textContent = `${sg(p)} [${sg(lo)}, ${sg(hi)}]`;
    const out = $("#vd-out"); out.textContent = "";
    H("span", "pillv big " + (v === "transfers" ? "yes" : v === "does not transfer" ? "no" : ""), v, out);
    H("span", "", v === "transfers" ? "The whole interval lies above zero. With its molecules hidden, the group still improves the forecasts. The lesson can be taken to a new molecule."
      : v === "does not transfer" ? "The whole interval lies below zero. With its molecules hidden, the group makes the forecasts worse. It helped only because it told the molecules apart."
      : "The interval reaches across zero. The table cannot say whether the group helps or hurts for a new molecule. That is a statement about the evidence, and section [[sec:s9]] asks whether more molecules would settle it.", out);
    $("#vd-case").textContent = cur == null ? "Your own setting. Pick a case to return to a measured one." : `Measured: ${CASES[cur].say}.`;
    press($("#vd-cases"), cur == null ? -1 : cur);
  }
  function move(k, val, key) {
    val = clamp(val, LO + 0.02, HI - 0.02); cur = null;
    if (k === "p") { const d = val - p; if (lo + d < LO + 0.01 || hi + d > HI - 0.01) return; p = val; lo += d; hi += d; }
    else if (k === "lo") lo = Math.min(val, p - 0.01); else hi = Math.max(val, p + 0.01);
    draw();
    if (key) { const e = $(`#vd-chart [data-k="${k}"]`); if (e) e.focus(); }
  }
  host.addEventListener("pointerdown", (ev) => {
    const k = ev.target.dataset && ev.target.dataset.k; if (!k) return;
    const box = host.querySelector("svg").getBoundingClientRect(), at = (k === "p" ? p : k === "lo" ? lo : hi);
    drag = { k, off: ev.clientX - (box.left + geo.x(at)) }; ev.preventDefault();
  });
  window.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const box = host.querySelector("svg").getBoundingClientRect(); move(drag.k, geo.inv(ev.clientX - box.left - drag.off));
  });
  for (const name of ["pointerup", "pointercancel"]) window.addEventListener(name, () => { drag = null; });
  host.addEventListener("keydown", (ev) => {
    const k = ev.target.dataset && ev.target.dataset.k; if (!k || !/^Arrow(Left|Right)$/.test(ev.key)) return;
    move(k, (k === "p" ? p : k === "lo" ? lo : hi) + (ev.key === "ArrowRight" ? 0.02 : -0.02), true); ev.preventDefault();
  });
  pills($("#vd-cases"), CASES, 0, (i) => { cur = i; [p, lo, hi] = CASES[i].v; draw(); });
  redraws.push(draw); draw();
})();

// ================= the map of the page: two more thumbnails
(function () {
  const vb = (w, h) => ({ viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet", "aria-hidden": "true" });
  const a = $("#su-5"), b = $("#su-6");
  if (a) {                                             // a new molecule's row: one reaction measured, the rest asked for
    const s = S("svg", vb(240, 84), a), r = rng(9);
    for (let row = 0; row < 5; row++) for (let col = 0; col < 12; col++) {
      const mine = row === 3, known = mine && col === 2;
      S("rect", { x: 30 + col * 15.4, y: 6 + row * 14.6, width: 13, height: 12, rx: 1.5, fill: mine && !known ? "none" : "var(--ink)", "fill-opacity": mine ? (known ? 0.85 : 1) : (0.08 + 0.7 * Math.pow(r(), 2)).toFixed(2),
        stroke: mine ? "var(--red)" : "none", "stroke-width": 1.4, "stroke-dasharray": mine && !known ? "2.5 2" : "none" }, s);
    }
  }
  if (b) {                                             // one command, one report
    const s = S("svg", vb(240, 84), b);
    S("rect", { x: 4, y: 10, width: 232, height: 64, rx: 8, fill: "var(--tile)" }, s);
    S("text", { x: 16, y: 36, style: "font:500 11.5px var(--mono);fill:var(--ink)" }, s).textContent = "$ transferledger run table.csv";
    S("text", { x: 16, y: 56, style: "font:400 10.5px var(--mono);fill:var(--muted)" }, s).textContent = "report.html  ledger.json  equation.py";
  }
})();
