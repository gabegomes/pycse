// ================= the models: how each is wired (fig 03), and three toys fitted in the browser (fig 04 to 06)
(function () {
  // ---- fig 03: the same 15 numbers in, one prediction out. Wiring as fitted to the phosphine table.
  (function () {
    const GROUP = "ssssseeeeeerrrr", COL = { s: "var(--red)", e: "var(--blue)", r: "var(--faint)" };
    const NAME = ["minimum buried volume", "buried volume, averaged over conformers", "Sterimol B1", "Sterimol B5", "Sterimol L", "HOMO energy", "LUMO energy",
      "electrostatic potential minimum", "NBO charge on P", "pyramidalization at P", "dipole moment",
      "flag: 4-chloroanisole with 4-CF3-phenylboronic acid", "flag: 4-chloroanisole with 4-CO2Et-phenylboronic acid", "flag: 4-chloroanisole with mesitylboronic acid", "flag: 4-chloroanisole with phenylboronic acid"];
    const XI = 12, yi = (i) => 10 + i * 7.43, INK = "var(--ink)", FAINT = "var(--faint)";
    const ln = (s, d, c, w, o) => S("path", { d, fill: "none", stroke: c || FAINT, "stroke-width": w || 1, opacity: o == null ? 1 : o, "stroke-linecap": "round", "stroke-linejoin": "round" }, s);
    const bez = (x1, y1, x2, y2) => { const m = ((x1 + x2) / 2).toFixed(1); return `M${x1},${y1.toFixed(1)}C${m},${y1.toFixed(1)} ${m},${y2.toFixed(1)} ${x2},${y2.toFixed(1)}`; };
    function inputs(s, used) {
      for (let i = 0; i < 15; i++) {
        S("circle", { cx: XI, cy: yi(i), r: 2.7, fill: COL[GROUP[i]], opacity: !used || used.has(i) ? 1 : 0.25 }, s);
        tipOn(S("rect", { x: 0, y: yi(i) - 3.7, width: 24, height: 7.4, fill: "transparent" }, s), NAME[i]);
      }
    }
    function output(s, x) {
      ln(s, `M${x},62H317`, INK, 1.3); ln(s, "M313,58.3L318,62L313,65.7", INK, 1.3);
      S("circle", { cx: 328, cy: 62, r: 5, fill: INK }, s);
    }
    const plus = (s, x, y, r) => { S("circle", { cx: x, cy: y, r, fill: "var(--panel)", stroke: INK, "stroke-width": 1.3 }, s); ln(s, `M${x - r * 0.45},${y}h${r * 0.9}M${x},${y - r * 0.45}v${r * 0.9}`, INK, 1.2); };
    const times = (s, x, y, r) => { S("circle", { cx: x, cy: y, r, fill: "var(--panel)", stroke: INK, "stroke-width": 1.3 }, s); const q = r * 0.36; ln(s, `M${x - q},${y - q}l${2 * q},${2 * q}M${x - q},${y + q}l${2 * q},${-2 * q}`, INK, 1.2); };
    const box = (s, x, y, w, h, c, sw) => S("rect", { x, y: y - h / 2, width: w, height: h, rx: Math.min(4, h / 3), fill: "var(--panel)", stroke: c || INK, "stroke-width": sw || 1.3 }, s);
    function glyph(s, kind, x, y, w, h, sw) {
      const p = Math.min(4, h * 0.22), l = x + p, r = x + w - p, t = y - h / 2 + p, b = y + h / 2 - p, u = (r - l) / 6, m = (l + r) / 2;
      const d = { window: `M${l},${b}H${l + u}C${l + 1.7 * u},${b} ${l + 1.3 * u},${t} ${l + 2 * u},${t}H${l + 4 * u}C${l + 4.7 * u},${t} ${l + 4.3 * u},${b} ${l + 5 * u},${b}H${r}`,
        tent: `M${l},${b}L${m},${t}L${r},${b}`, line: `M${l},${b}L${r},${t}`, flat: `M${l},${y}H${r}`, step: `M${l},${b}H${m}V${t}H${r}` }[kind];
      ln(s, d, INK, sw || 1.5);
    }
    function squig(s, x, y, w, amp, seed, sw) {
      const q = rng(seed), n = 4, P = []; for (let i = 0; i <= n; i++) P.push([x + (i * w) / n, y + (q() - 0.5) * 2 * amp]);
      let d = `M${P[0][0].toFixed(1)},${P[0][1].toFixed(1)}`;
      for (let i = 0; i < n; i++) { const a = P[Math.max(0, i - 1)], b = P[i], c = P[i + 1], e = P[Math.min(n, i + 2)];
        d += `C${(b[0] + (c[0] - a[0]) / 6).toFixed(1)},${(b[1] + (c[1] - a[1]) / 6).toFixed(1)} ${(c[0] - (e[0] - b[0]) / 6).toFixed(1)},${(c[1] - (e[1] - b[1]) / 6).toFixed(1)} ${c[0].toFixed(1)},${c[1].toFixed(1)}`; }
      ln(s, d, INK, sw || 1);
    }
    // a curve as fitted to the phosphine table: sampled values, one common number of units per pixel
    const F3 = NEW.fig3, E = DATA.eq, sig = (v) => 1 / (1 + Math.exp(-v));
    const span = (v) => Math.max(...v) - Math.min(...v);
    function real(s, vals, x, y, w, upp, sw, col) {
      const mid = (Math.max(...vals) + Math.min(...vals)) / 2;
      ln(s, path(vals.map((v, i) => [x + (i * w) / (vals.length - 1), y - (v - mid) / upp])), col || INK, sw || 1);
    }
    const sample = (f, lo, hi, n) => Array.from({ length: n }, (_, i) => f(lo + ((hi - lo) * i) / (n - 1)));
    const vb = [Math.min(...E.vbur), Math.max(...E.vbur)];
    const SHAPE = {
      window: sample((x) => sig((x - E.window[0]) / E.window[2]) - sig((x - E.window[1]) / E.window[2]), vb[0], vb[1], 60),
      tent: sample((x) => -Math.abs(x - E.vee[0]) / E.vee[1], E.vminRange[0], E.vminRange[1], 40),
      line: sample((x) => -(x - E.lin[0]) / E.lin[1], E.vminRange[0], E.vminRange[1], 2),
      rule: sample((x) => sig(E.rule[0] + E.rule[1] * (sig((x - E.window[0]) / E.window[2]) - sig((x - E.window[1]) / E.window[2]))), vb[0], vb[1], 60),
    };
    function shape(s, kind, x, y, w, h) { const p = Math.min(4, h * 0.22); real(s, SHAPE[kind], x + p, y, w - 2 * p, span(SHAPE[kind]) / (h - 2 * p), 1.5); }
    const CUP = Math.max(...Object.values(F3.curves).map(span)) / 5.2;         // the largest curve fills its box
    const K2 = F3.kan.second, KUP = Math.max(...K2.map(span)) / 8.4;
    const K1 = F3.kan.first[0].reduce((a, b) => (span(b) > span(a) ? b : a));  // buried volume into one middle sum
    function tree(s, x0, op) {
      const g = S("g", { opacity: op }, s), ys = [25, 41, 57, 73, 90], X = (d, j) => x0 + ((j + 0.5) * 54.4) / (1 << d);
      for (let d = 0; d < 4; d++) for (let j = 0; j < 1 << d; j++) for (const c of [2 * j, 2 * j + 1]) S("line", { x1: X(d, j), y1: ys[d], x2: X(d + 1, c), y2: ys[d + 1], stroke: FAINT, "stroke-width": 0.8 }, g);
      for (let d = 0; d < 4; d++) for (let j = 0; j < 1 << d; j++) S("circle", { cx: X(d, j), cy: ys[d], r: d < 3 ? 2.3 : 1.6, fill: "var(--panel)", stroke: INK, "stroke-width": 1 }, g);
      for (let j = 0; j < 16; j++) S("rect", { x: X(4, j) - 1.2, y: ys[4] - 1.2, width: 2.4, height: 2.4, fill: INK }, g);
    }
    const draw = {
      guess(s) { inputs(s, new Set()); box(s, 140, 62, 60, 34); glyph(s, "flat", 140, 62, 60, 34); output(s, 200); },
      rule(s) { inputs(s, new Set([0])); ln(s, bez(15, yi(0), 140, 62), COL.s, 1.3); box(s, 140, 62, 60, 34); shape(s, "rule", 140, 62, 60, 34); output(s, 200); },
      equation(s) {
        inputs(s, new Set([0, 7, 11, 12, 13, 14]));
        const yb = 103;                                                      // the four flags meet in one strand
        for (const f of [11, 12, 13, 14]) ln(s, bez(15, yi(f), 120, yb), COL.r, 1);
        ln(s, bez(120, yb, 250, 68), COL.r, 1.6);                            // base rate: the flags, straight to the sum
        ln(s, bez(120, yb, 189, 88), COL.r, 1); ln(s, bez(130, 17, 189, 84), COL.s, 1);   // the product: window times flag
        ln(s, bez(15, yi(0), 86, 17), COL.s, 1.3); ln(s, bez(15, yi(7), 86, 45), COL.e, 1.3); ln(s, bez(15, yi(7), 86, 70), COL.e, 1.3);
        ln(s, bez(130, 17, 250, 56), COL.s, 1.3); ln(s, bez(130, 45, 250, 60), COL.e, 1.3); ln(s, bez(130, 70, 250, 64), COL.e, 1.3);
        ln(s, bez(201, 86, 250, 66), INK, 1);
        for (const [k, y] of [["window", 17], ["tent", 45], ["line", 70]]) { box(s, 86, y, 44, 21); shape(s, k, 86, y, 44, 21); }
        times(s, 195, 86, 6.5); plus(s, 258, 62, 8.5); output(s, 266.5);
      },
      curves(s) {
        inputs(s);
        for (let i = 0; i < 15; i++) {
          ln(s, `M15,${yi(i).toFixed(1)}H64`, COL[GROUP[i]], 0.9, 0.8); ln(s, bez(104, yi(i), 242, 62), FAINT, 0.8);
          box(s, 64, yi(i), 40, 6.3, FAINT, 0.8);
          if (GROUP[i] === "r") ln(s, `M68,${(yi(i) + 1.5).toFixed(1)}h16v-3h16`, INK, 1); else real(s, F3.curves[F3.columns[i]], 68, yi(i), 32, CUP);
        }
        plus(s, 250, 62, 8.5); output(s, 258.5);
      },
      kan(s) {
        inputs(s);
        const hy = [21, 48, 76, 103], by = [33, 52, 72, 91];
        for (let i = 0; i < 15; i++) for (const y of hy) S("line", { x1: 15, y1: yi(i), x2: 143, y2: y, stroke: COL[GROUP[i]], "stroke-width": 0.7, opacity: 0.5 }, s);
        hy.forEach((y, k) => { ln(s, bez(157, y, 188, by[k]), FAINT, 0.9); ln(s, bez(224, by[k], 250, 62), FAINT, 0.9); box(s, 188, by[k], 36, 11, FAINT, 0.9); real(s, K2[k], 192, by[k], 28, KUP, 1.1); plus(s, 150, y, 7); });
        S("circle", { cx: 80, cy: 31, r: 15.5, fill: "var(--panel)", stroke: INK, "stroke-width": 1.2 }, s); real(s, K1, 69, 31, 22, span(K1) / 14, 1.5); ln(s, "M91.5,41.5l7,7", INK, 1.8);
        plus(s, 258, 62, 8.5); output(s, 266.5);
      },
      trees(s) {
        inputs(s);
        ln(s, "M24,114V8.5H199.2V21", FAINT, 0.9); ln(s, "M71.2,8.5V21M135.2,8.5V21", FAINT, 0.9);
        ln(s, "M71.2,96V108H262V70", FAINT, 0.9); ln(s, "M135.2,96V108M199.2,96V108", FAINT, 0.9);
        [44, 108, 172].forEach((x, k) => tree(s, x, 1 - k * 0.25));
        S("text", { x: 242, y: 58, "text-anchor": "middle", "font-size": 13, "font-family": "var(--mono)", fill: "var(--muted)" }, s).textContent = "…";
        S("text", { x: 242, y: 74, "text-anchor": "middle", "font-size": 9.5, "font-family": "var(--mono)", fill: "var(--muted)" }, s).textContent = "300";
        plus(s, 262, 62, 8.5); output(s, 270.5);
      },
    };
    const RUNGS = [
      { m: "guess", name: "a guess", n: 1, count: "1 number", sub: "the average",
        text: "Ignores the descriptors. It always answers with the average of the reactions it was fitted on. Every skill on this page is counted from here: 0 is this guess, 1 is a perfect answer." },
      { m: "rule", name: "one rule", n: 5, count: "5 numbers", sub: "two edges, a width, two levels", code: "transfer_ledger(X, y, shift, rule=True)", more: ["#s8", "Section [[sec:s8]] tests one on new ligands."],
        text: "One descriptor, and one window or step on it. Here: a ligand inside the window is likely to work, a ligand outside is not. It fits in a sentence, and one new ligand can contradict it." },
      { m: "equation", name: "an equation", n: 15, count: "15 numbers", sub: "11 weights, 4 for the shapes", code: "PieceModel(family=\"binomial\").fit(X, y)", more: ["#s6", "Section [[sec:s6]] takes this one apart."],
        text: "A few named shapes, each on one descriptor, weighted and added. A product lets the window count for more in some substrate pairs than in others. This one uses 6 of the 15 columns." },
      { m: "curves", name: "curves", n: 159, count: "about 160 numbers", sub: "14 heights for each of 11 curves, 5 levels", code: "SplineAdditive(n_knots=12)", more: ["#s3", "Section [[sec:s3]] takes one curve apart."],
        text: "One free curve for every descriptor. Read each descriptor off its own curve, then add the readings. No formula is assumed, and no two descriptors can act together." },
      { m: "kan", name: "a KAN", n: 512, count: "512 numbers", sub: "64 curves, 8 numbers each", code: "KAN(layers=(15, 4, 1), grid_size=3)", more: ["#s5", "Section [[sec:s5]] reads four of them."],
        text: "Curves feeding curves. Every descriptor sends a curve to each of 4 middle sums, and each sum passes through one more curve. The middle layer lets descriptors act together. Without it, a KAN is the curves model." },
      { m: "trees", name: "gradient boosting", n: 9300, count: "up to 9,300 numbers", sub: "300 trees, each up to 15 questions and 16 answers", code: "GradientBoostingClassifier(n_estimators=300, max_depth=4)",
        text: "300 small trees of yes-or-no questions, such as whether the buried volume is below 31 %. Each tree is fitted to the error the earlier ones left, and added at a tenth of its size. With enough of them, every ligand can get an answer of its own." },
    ];
    const host = $("#fa-rows"), axis = $("#fa-axis"), bars = [];
    for (const R of RUNGS) {
      const row = H("div", "rung", null, host), th = H("div", "th", null, row), tx = H("div", "tx", null, row), nb = H("div", "nb", null, row);
      draw[R.m](S("svg", { viewBox: "0 0 340 124", role: "img", "aria-label": `Wiring of ${R.name}: 15 inputs on the left, one prediction on the right` }, th));
      H("h4", "", R.name, tx); const p = H("p", "", R.text, tx);
      if (R.more) { p.appendChild(document.createTextNode(" ")); const a = H("a", "", R.more[1], p); a.href = R.more[0]; }
      if (R.code) H("code", "", R.code, tx);
      bars.push([nb, R]);
    }
    const MARK = [[90, "90 ligands"], [450, "450 reactions"]];
    function scale(w) { return (v) => 4 + (Math.log10(v) / 4) * (w - 8); }
    function drawBars() {
      const w = Math.max(160, bars[0][0].clientWidth || 250), x = scale(w);
      axis.textContent = "";
      H("div", "hl", "numbers the fit may adjust", axis);
      const a = S("svg", { width: w, height: 46, viewBox: `0 0 ${w} 46`, role: "img", "aria-label": "Scale for the bars, from 1 to 10,000, each step ten times more. Marked: the 90 ligands and 450 reactions of the table." }, axis);
      MARK.forEach(([v, t], i) => { S("line", { x1: x(v), x2: x(v), y1: 15, y2: 46, stroke: INK, "stroke-width": 1, "stroke-dasharray": "2 3" }, a); S("text", { class: "s", x: x(v) + (i ? 4 : -4), y: 11, "text-anchor": i ? "start" : "end" }, a).textContent = t; });
      [1, 10, 100, 1000, 10000].forEach((v, i) => { S("line", { x1: x(v), x2: x(v), y1: 38, y2: 46, stroke: FAINT, "stroke-width": 1 }, a); S("text", { class: "halo", x: x(v), y: 33, "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle" }, a).textContent = v.toLocaleString("en-US"); });
      for (const [nb, R] of bars) {
        nb.textContent = "";
        H("div", "ct", R.count, nb);
        const s = S("svg", { width: w, height: 22, viewBox: `0 0 ${w} 22`, role: "img", "aria-label": `${R.count}, against 90 ligands and 450 reactions in the table` }, nb);
        for (const v of [1, 10, 100, 1000, 10000]) S("line", { x1: x(v), x2: x(v), y1: 0, y2: 22, stroke: "var(--rule)", "stroke-width": 1 }, s);
        S("rect", { x: x(1) - 2, y: 5, width: Math.max(5, x(R.n) - x(1) + 2), height: 12, rx: 3, fill: INK }, s);
        for (const [v] of MARK) { S("line", { x1: x(v), x2: x(v), y1: 0, y2: 22, stroke: "var(--panel)", "stroke-width": 3 }, s); S("line", { x1: x(v), x2: x(v), y1: 0, y2: 22, stroke: INK, "stroke-width": 1, "stroke-dasharray": "2 3" }, s); }
        H("div", "sb", R.sub, nb);
      }
    }
    redraws.push(drawBars); drawBars();
  })();

  // ---- shared by the three toys: one reaction of the phosphine table, and a little linear algebra
  const R = DATA.phos.reactions[0], X = R.pts.map((p) => p[0]), Y = R.pts.map((p) => p[1]), LO = 21, HI = 58, N = X.length;
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length, Sg = (z) => 1 / (1 + Math.exp(-z));
  function knots(K) { const t = [LO, LO, LO, LO]; for (let i = 1; i <= K - 4; i++) t.push(LO + (i * (HI - LO)) / (K - 3)); t.push(HI, HI, HI, HI); return t; }
  function bas(i, k, x, t) {
    if (k === 0) return (t[i] <= x && x < t[i + 1]) || (x >= HI && t[i] < HI && t[i + 1] >= HI) ? 1 : 0;
    const d1 = t[i + k] - t[i], d2 = t[i + k + 1] - t[i + 1];
    return (d1 > 0 ? ((x - t[i]) / d1) * bas(i, k - 1, x, t) : 0) + (d2 > 0 ? ((t[i + k + 1] - x) / d2) * bas(i + 1, k - 1, x, t) : 0);
  }
  const row = (x, K, t) => { const r = [], v = clamp(x, LO, HI); for (let i = 0; i < K; i++) r.push(bas(i, 3, v, t)); return r; };
  function solve(A, b) {
    const m = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < m; c++) {
      let p = c; for (let r = c + 1; r < m; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]]; const d = M[c][c] || 1e-12;
      for (let r = c + 1; r < m; r++) { const f = M[r][c] / d; if (f) for (let k = c; k <= m; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = new Array(m).fill(0);
    for (let r = m - 1; r >= 0; r--) { let s = M[r][m]; for (let k = r + 1; k < m; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-12); }
    return x;
  }
  function lsq(rows, y, ridge) {
    const m = rows[0].length, A = Array.from({ length: m }, () => new Array(m).fill(0)), b = new Array(m).fill(0);
    rows.forEach((r, i) => { for (let p = 0; p < m; p++) { b[p] += r[p] * y[i]; for (let q = 0; q < m; q++) A[p][q] += r[p] * r[q]; } });
    for (let p = 0; p < m; p++) A[p][p] += ridge || 0;
    return solve(A, b);
  }
  const skill = (y, p, ref) => { let a = 0, b = 0; y.forEach((v, i) => { a += (v - p[i]) ** 2; b += (v - ref) ** 2; }); return 1 - a / (b || 1e-12); };
  function spline(xs, ys, K) { const t = knots(K), c = lsq(xs.map((x) => row(x, K, t)), ys, 1e-4); return { K, t, c, f: (x) => row(x, K, t).reduce((s, v, i) => s + v * c[i], 0) }; }
  const grid = (m) => { const o = []; for (let i = 0; i <= m; i++) o.push(LO + (i * (HI - LO)) / m); return o; };
  const AX = { x: [LO, HI], y: [-10, 105], xt: [25, 30, 35, 40, 45, 50, 55], yt: [0, 20, 40, 60, 80, 100] };
  const BASE = 8;   // the curve handed from fig 05 to fig 06

  // ---- fig 05: a curve is a row of bumps, each with a height
  (function () {
    const host = $("#fc-chart"), Ks = [5, 8, 14, 24], YLO = -25, YHI = 105;
    let K = BASE, t = knots(K), c = spline(X, Y, K).c, els = null, F = null;
    const xs = grid(180), cy = (v) => F.sy(clamp(v, YLO, YHI));
    function update() {
      const y0 = F.sy(0).toFixed(1);
      els.bumps.forEach((b, k) => b.setAttribute("d", path(xs.map((x, i) => [F.sx(x), cy(c[k] * els.rows[i][k])])) + `L${F.sx(HI).toFixed(1)},${y0}L${F.sx(LO).toFixed(1)},${y0}Z`));
      els.sum.setAttribute("d", path(xs.map((x, i) => [F.sx(x), cy(els.rows[i].reduce((s, v, k) => s + v * c[k], 0))])));
      els.handles.forEach((h, k) => { h.setAttribute("cy", cy(c[k] * els.peak[k][1])); h.setAttribute("aria-valuenow", Math.round(c[k] * els.peak[k][1])); });
      const q = skill(Y, els.data.map((r) => r.reduce((s, v, k) => s + v * c[k], 0)), mean(Y));
      $("#fc-big").textContent = q <= 0 ? "0 %" : pct(q);
      $("#fc-lbl").textContent = q <= 0 ? "of the spread in yield explained. This line does no better than a flat one at the average." : `of the spread in yield explained by this line. It has ${K} heights to set.`;
    }
    function build() {
      F = frame(host, Object.assign({}, AX, { h: 380, y: [YLO, YHI], xlab: "minimum buried volume of the ligand (%)", ylab: "yield (%)", label: "A curve built from bumps, over the yields of 90 phosphines in one reaction" }));
      const rows = xs.map((x) => row(x, K, t)), small = K > 14 || F.w < 520;
      els = { bumps: [], handles: [], rows, data: X.map((x) => row(x, K, t)) };
      els.peak = c.map((_, k) => { let b = 0; rows.forEach((r, i) => { if (r[k] > rows[b][k]) b = i; }); return [xs[b], rows[b][k]]; });   // where each bump stands tallest, and how tall at height 1
      for (let k = 0; k < K; k++) els.bumps.push(S("path", { class: "bump" }, F.s));
      for (let j = 0; j < N; j++) S("circle", { class: "d i", cx: F.sx(X[j]), cy: F.sy(Y[j]), r: 3.5 }, F.s);
      els.sum = S("path", { class: "ln" }, F.s);
      els.peak.forEach(([x, top], k) => {
        const h = S("circle", { class: "handle", cx: F.sx(x), cy: 0, r: small ? 5.5 : 7.5, tabindex: 0, role: "slider", "aria-orientation": "vertical", "aria-label": `Height of bump ${k + 1} of ${K}`, "aria-valuemin": YLO, "aria-valuemax": YHI }, F.s);
        let on = false;
        const set = (ev) => { const r = F.s.getBoundingClientRect(), py = ((ev.clientY - r.top) * F.h) / r.height; c[k] = clamp(YLO + ((F.h - F.m.b - py) / (F.h - F.m.t - F.m.b)) * (YHI - YLO), YLO, YHI) / top; update(); };
        h.addEventListener("pointerdown", (ev) => { on = true; h.setPointerCapture(ev.pointerId); ev.preventDefault(); });
        h.addEventListener("pointermove", (ev) => { if (on) set(ev); });
        h.addEventListener("pointerup", () => { on = false; }); h.addEventListener("pointercancel", () => { on = false; });
        h.addEventListener("keydown", (ev) => { const d = { ArrowUp: 3, ArrowDown: -3 }[ev.key]; if (d) { c[k] = clamp(c[k] * top + d, YLO, YHI) / top; update(); ev.preventDefault(); } });
        els.handles.push(h);
      });
      update();
    }
    const refit = () => { t = knots(K); c = spline(X, Y, K).c; build(); };
    pills($("#fc-k"), Ks.map((k) => ({ label: `${k} bumps` })), Ks.indexOf(K), (i) => { K = Ks[i]; press($("#fc-k"), i); refit(); });
    $("#fc-fit").addEventListener("click", refit);
    $("#fc-flat").addEventListener("click", () => { c = c.map(() => mean(Y)); update(); });
    ACT.bumps = (a) => { K = +a; press($("#fc-k"), Ks.indexOf(K)); refit(); reveal("#f-curve"); };
    redraws.push(build); build();
  })();

  // ---- fig 06: from a free curve to a named shape
  (function () {
    const base = spline(X, Y, BASE), f = X.map(base.f), fm = mean(f), sst = f.reduce((s, v) => s + (v - fm) ** 2, 0);
    const u = [...new Set(X)].sort((a, b) => a - b), r = u[u.length - 1] - u[0], mids = u.slice(1).map((v, i) => (v + u[i]) / 2);
    const cand = (m) => { const o = []; for (let i = 0; i < m; i++) o.push(mids[Math.round((i * (mids.length - 1)) / (m - 1))]); return [...new Set(o)]; };
    const below = (c) => u.filter((v) => v < c).length, side = (c) => Math.min(below(c), u.length - below(c)) >= 3;   // an edge needs three ligands on each side
    function best(build, G) {
      let b = null;
      for (const th of G) { const rows = X.map((x) => [1, ...build(x, th)]), w = lsq(rows, f, 1e-9); let sse = 0; rows.forEach((q, i) => { sse += (q.reduce((s, v, j) => s + v * w[j], 0) - f[i]) ** 2; }); if (!b || sse < b.sse) b = { sse, th, w }; }
      b.f = (x) => [1, ...build(clamp(x, u[0], u[u.length - 1]), b.th)].reduce((s, v, j) => s + v * b.w[j], 0); b.q = 1 - b.sse / sst; return b;
    }
    const c60 = cand(60).filter(side), c24 = cand(24).filter(side), wins = [], quad = [], steps = [], exps = [];
    for (let i = 0; i < c24.length; i++) for (let j = i + 1; j < c24.length; j++) for (const w of [0.004, 0.03, 0.15]) if (c24[j] - c24[i] >= 4 * w * r && below(c24[j]) - below(c24[i]) >= 3) wins.push([c24[i], c24[j], w * r]);
    for (let i = 0; i <= 80; i++) quad.push([u[0] - 0.5 * r + (i * 2 * r) / 80]);
    for (const a of c60) for (const w of [0.004, 0.012, 0.03, 0.07, 0.15, 0.3]) steps.push([a, w * r]);
    for (let i = 0; i < 14; i++) { const k = Math.pow(8, i / 13) / r; exps.push([k], [-k]); }
    const num = (v) => minus(Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)), bv = "buried volume";
    const forms = [
      { name: "line", fit: best((x) => [x], [[]]), say: () => "one slope across the whole range", piece: () => bv },
      { name: "exponential", fit: best((x, th) => [Math.exp(th[0] * (x - (th[0] > 0 ? u[u.length - 1] : u[0])))], exps), say: (th) => (th[0] > 0 ? "rising faster and faster" : "falling away from the small end"), piece: (th) => `exp(${num(th[0])} × (${bv} − ${(th[0] > 0 ? u[u.length - 1] : u[0]).toFixed(1)}))` },
      { name: "squared distance", fit: best((x, th) => [(x - th[0]) ** 2], quad), say: (th) => `turning at ${th[0].toFixed(1)} %`, piece: (th) => `(${bv} − ${th[0].toFixed(1)})²` },
      { name: "tent", fit: best((x, th) => [Math.abs(x - th[0]), x], c60.map((a) => [a])), say: (th) => `bending at ${th[0].toFixed(1)} %`, piece: (th) => [`|${bv} − ${th[0].toFixed(1)}|`, bv] },
      { name: "step", fit: best((x, th) => [Sg((x - th[0]) / th[1])], steps), say: (th) => `stepping at ${th[0].toFixed(1)} %`, piece: (th) => `S((${bv} − ${th[0].toFixed(1)}) / ${th[1].toFixed(2)})` },
      { name: "window", fit: best((x, th) => [Sg((x - th[0]) / th[2]) - Sg((x - th[1]) / th[2])], wins), say: (th) => `open from ${th[0].toFixed(1)} to ${th[1].toFixed(1)} %`, piece: (th) => `W(${bv}; ${th[0].toFixed(1)}, ${th[1].toFixed(1)}, ${th[2].toFixed(2)})` },
    ];
    let taken = forms.findIndex((m) => m.fit.q >= 0.97);
    if (taken < 0) taken = forms.reduce((b, m, i) => (m.fit.q > forms[b].fit.q ? i : b), 0);
    let cur = taken;
    const host = $("#fh-chart"), tiles = $("#fh-tiles"), xs = grid(180);
    function big() {
      const F = frame(host, Object.assign({ h: 300, xlab: "minimum buried volume of the ligand (%)", ylab: "yield (%)", label: "The fitted curve and a named shape laid over it" }, AX)), m = forms[cur];
      for (let j = 0; j < N; j++) S("circle", { class: "d i", cx: F.sx(X[j]), cy: F.sy(Y[j]), r: 3 }, F.s);
      S("path", { class: "ln f", d: path(xs.map((x) => [F.sx(x), F.sy(clamp(base.f(x), -10, 105))])), "stroke-width": 7, opacity: 0.55 }, F.s);
      S("path", { class: "ln r", d: path(xs.map((x) => [F.sx(x), F.sy(clamp(m.fit.f(x), -10, 105))])) }, F.s);
      $("#fh-big").textContent = pct(Math.max(0, m.fit.q));
      $("#fh-lbl").textContent = `of the curve is followed by ${m.name === "exponential" ? "an" : "a"} ${m.name}, ${m.say(m.fit.th)}.` + (cur === taken ? (m.fit.q >= 0.97 ? " It is the first shape to reach 97 %, so it is taken." : " No shape reaches 97 %, so this one, the best, is taken.") : "");
      $("#fh-note").textContent = { window: "W(x; a, b, w) is 1 between a and b and 0 outside, with edges of width w.", step: "S(t) climbs from 0 to 1 around t = 0.", tent: "A tent comes with a straight line, so its two sides can have different slopes." }[m.name] || "";
      const P = [].concat(m.piece(m.fit.th)), w = m.fit.w, eq = $("#fh-piece"); eq.textContent = "";
      H("b", "", "yield", eq); eq.appendChild(document.createTextNode(` = ${num(w[0])}`));
      P.forEach((p, i) => { eq.appendChild(document.createTextNode(` ${w[i + 1] < 0 ? "−" : "+"} ${num(Math.abs(w[i + 1]))} × `)); H(i ? "span" : "i", "", p, eq); });
      [...tiles.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === cur)));
    }
    forms.forEach((m, i) => {
      const b = H("button", "tile", null, tiles); b.type = "button";
      H("span", "nm", `${i + 1}  ${m.name}`, b);
      const sp = H("span", "sp", null, b); sp.style.display = "block";
      const s = S("svg", { viewBox: "0 0 100 44", preserveAspectRatio: "none", "aria-hidden": "true" }, sp), lo = Math.min(...f) - 6, hi = Math.max(...f) + 6;
      const P = (fn) => path(xs.map((x) => [((x - LO) / (HI - LO)) * 100, 42 - ((clamp(fn(x), lo, hi) - lo) / (hi - lo)) * 40]));
      S("path", { d: P(base.f), fill: "none", stroke: "var(--faint)", "stroke-width": 4, opacity: 0.5, "vector-effect": "non-scaling-stroke" }, s);
      S("path", { d: P(m.fit.f), fill: "none", stroke: "var(--red)", "stroke-width": 1.6, "vector-effect": "non-scaling-stroke" }, s);
      const vd = H("span", "vd", null, b), d = H("span", "dots", null, vd); H("i", i === taken ? "on" : "", null, d);
      vd.appendChild(document.createTextNode(`follows ${pct(Math.max(0, m.fit.q))}` + (i === taken ? ", taken" : "")));
      b.addEventListener("click", () => { cur = i; big(); });
    });
    window.__shapes = () => forms.map((m) => [m.name, +m.fit.q.toFixed(4), m.fit.th.map((v) => +v.toFixed(3)), m.fit.w.map((v) => +v.toFixed(3))]);
    redraws.push(big); big();
  })();

  // ---- fig 04: give each model a few ligands, then show it the rest
  (function () {
    const host = $("#fx-panels"), slider = $("#fx-n"), out = $("#fx-nout"), Ks = [5, 12];
    let seed = 3, ki = 1, show = false, tally = null, tallyKey = "";
    function split(sd, m) { const q = rng(sd), idx = X.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(q() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } return [idx.slice(0, m), idx.slice(m)]; }
    function sorted(xs, ys) { const o = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]); return [o.map((i) => xs[i]), o.map((i) => ys[i])]; }
    function fitWindow(xs, ys) {
      const [sx, sy] = sorted(xs, ys), m = sx.length, ps = [0]; for (const v of sy) ps.push(ps[ps.length - 1] + v);
      // the tool's support rule: sizes closer than 2 % of the range count as one, and a window needs three inside and three outside
      const res = 0.02 * (sx[m - 1] - sx[0]) || 1, cell = sx.map((v) => Math.floor((v - sx[0]) / res)), cc = [0];
      for (let i = 0; i < m; i++) cc.push(cc[i] + (i === 0 || cell[i] !== cell[i - 1] ? 1 : 0));
      let b = null;
      for (let i = 0; i < m; i++) { if (i > 0 && sx[i] === sx[i - 1]) continue;
        for (let j = i + 1; j <= m; j++) { if (j < m && sx[j] === sx[j - 1]) continue; const nin = j - i, nout = m - nin;
          const inside = 1 + cc[j] - cc[i + 1], outside = (i > 0 ? cc[i] : 0) + (j < m ? 1 + cc[m] - cc[j + 1] : 0); if (inside < 3 || outside < 3) continue;
          const sin = ps[j] - ps[i], so = ps[m] - sin, g = (sin * sin) / nin + (so * so) / nout;
          if (!b || g > b.g) b = { g, a: i === 0 ? -1e9 : (sx[i] + sx[i - 1]) / 2, b: j === m ? 1e9 : (sx[j] + sx[j - 1]) / 2, hi: sin / nin, lo: so / nout }; } }
      if (!b) { const avg = mean(sy); return () => avg; }
      return (x) => (x > b.a && x < b.b ? b.hi : b.lo);
    }
    function fitTrees(xs, ys) {
      const [sx, sy] = sorted(xs, ys), m = sx.length, f0 = mean(sy), res = sy.map((v) => v - f0), st = [], lr = 0.2;
      for (let k = 0; k < 150; k++) {
        let tot = 0; for (const v of res) tot += v;
        let cs = 0, bi = -1, bg = -1, bl = 0, br = 0;
        for (let i = 1; i < m; i++) { cs += res[i - 1]; if (sx[i] > sx[i - 1]) { const l = cs / i, q = (tot - cs) / (m - i), g = i * l * l + (m - i) * q * q; if (g > bg) { bg = g; bi = i; bl = l; br = q; } } }
        if (bi < 0) break;
        st.push([(sx[bi] + sx[bi - 1]) / 2, lr * bl, lr * br]); for (let i = 0; i < m; i++) res[i] -= i < bi ? lr * bl : lr * br;
      }
      return (x) => { let s = f0; for (const [c, l, q] of st) s += x < c ? l : q; return s; };
    }
    const MODELS = [
      { name: "one rule", sub: () => "The best single window: one level inside, one outside.", fit: fitWindow },
      { name: "a free curve", sub: () => `A row of ${Ks[ki]} bumps with nothing to hold it smooth. The tool's curves carry a penalty that this toy leaves out.`, fit: (xs, ys) => spline(xs, ys, Math.min(Ks[ki], xs.length)).f },
      { name: "gradient boosting", sub: () => "150 one-question trees added up: a staircase with a step wherever one helps.", fit: fitTrees },
    ];
    function run(sd, m) {
      const [a, b] = split(sd, m), xa = a.map((i) => X[i]), ya = a.map((i) => Y[i]), xb = b.map((i) => X[i]), yb = b.map((i) => Y[i]), ref = mean(ya);
      return { a, b, fits: MODELS.map((M) => { const fn = M.fit(xa, ya), g = (x) => clamp(fn(x), -50, 150); return { g, own: skill(ya, xa.map(g), ref), rest: skill(yb, xb.map(g), ref) }; }) };
    }
    function draw() {
      const m = +slider.value; out.textContent = m;
      const key = m + "|" + ki;
      if (key !== tallyKey) { tally = MODELS.map(() => 0); for (let d = 0; d < 40; d++) run(1000 + d, m).fits.forEach((q, i) => { if (q.rest > 0) tally[i]++; }); tallyKey = key; }
      const one = run(seed, m), xs = grid(220);
      host.textContent = "";
      MODELS.forEach((M, i) => {
        const p = H("div", "pan", null, host); H("h4", "", M.name, p); H("p", "sub", M.sub(), p);
        const F = frame(H("div", "chart", null, p), Object.assign({ h: 230, ml: 30, mr: 6, mt: 22, mb: 38, xlab: "buried volume (%)", ylab: "yield (%)", label: `${M.name} fitted on ${m} ligands` }, AX, { xt: [25, 35, 45, 55], yt: [0, 50, 100] }));
        if (show) for (const j of one.b) S("circle", { class: "d i", cx: F.sx(X[j]), cy: F.sy(Y[j]), r: 3 }, F.s);
        S("path", { class: "ln r", d: path(xs.map((x) => [F.sx(x), F.sy(clamp(one.fits[i].g(x), -10, 105))])), "stroke-width": 2 }, F.s);
        for (const j of one.a) S("circle", { class: "d a", cx: F.sx(X[j]), cy: F.sy(Y[j]), r: 4 }, F.s);
        const dl = H("dl", "", null, p), add = (k, v, cls) => { H("dt", "", k, dl); H("dd", cls || "", v, dl); };
        add(`skill on its own ${m}`, f2(one.fits[i].own));
        add(`skill on the other ${N - m}`, show ? f2(one.fits[i].rest) : "hidden", show ? (one.fits[i].rest > 0 ? "" : "neg") : "off");
        add("beats the guess on the rest in", show ? `${tally[i]} of 40 draws` : "hidden", show ? "" : "off");
      });
      $("#fx-show").setAttribute("aria-pressed", String(show)); $("#fx-show").textContent = show ? `Hide the other ${N - m}` : `Show the other ${N - m} ligands`;
      press($("#fx-k"), ki);
    }
    let timer = 0;
    slider.addEventListener("input", () => { out.textContent = slider.value; clearTimeout(timer); timer = setTimeout(draw, 40); });
    $("#fx-draw").addEventListener("click", () => { seed++; draw(); });
    $("#fx-show").addEventListener("click", () => { show = !show; draw(); });
    pills($("#fx-k"), Ks.map((k) => ({ label: `${k} bumps` })), ki, (i) => { ki = i; draw(); });
    ACT.sand = (a) => { slider.value = a; show = true; draw(); reveal("#f-sand"); };
    window.__sand = (m, k) => { const keep = ki; ki = k; const t = MODELS.map(() => 0); for (let d = 0; d < 40; d++) run(1000 + d, m).fits.forEach((q, i) => { if (q.rest > 0) t[i]++; }); ki = keep; return t; };
    redraws.push(draw); draw();
  })();
})();
