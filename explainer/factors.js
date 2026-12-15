"use strict";
// Figures of the page "Reaction table factors". Every number comes from D (data/table_factors.json).
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = "http://www.w3.org/2000/svg";
function S(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs || {}) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function T(parent, x, y, str, attrs) { const e = S("text", Object.assign({ x, y }, attrs || {}), parent); e.textContent = str; return e; }
function H(tag, cls, text, parent) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; }
const minus = (s) => String(s).replace(/-/g, "−");
const zero = (v, d) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v);
const f2 = (v) => minus(zero(v, 2).toFixed(2)), f3 = (v) => minus(zero(v, 3).toFixed(3)), f1 = (v) => minus(zero(v, 1).toFixed(1));
const ci = (t) => `${f2(t[0])} [${f2(t[1])}, ${f2(t[2])}]`;
const pct = (v) => Math.round(v * 100) + " %";

// ---- tooltip
const tip = $("#tip");
function showTip(ev, text) {
  tip.textContent = text; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY - r.height - 12;
  if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
  if (y < 8) y = ev.clientY + 16;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };
function tipOn(node, text, enter, leave) {
  const t = typeof text === "function" ? text : () => text;
  const on = (ev) => { showTip(ev, t()); if (enter) enter(); };
  node.addEventListener("pointermove", on); node.addEventListener("pointerdown", on);
  node.addEventListener("pointerleave", () => { hideTip(); if (leave) leave(); });
}
window.addEventListener("scroll", hideTip, { passive: true });

function pills(host, labels, current, onPick) {
  host.textContent = ""; host.style.display = "contents";
  labels.forEach((label, i) => {
    const b = H("button", "pill", label, host);
    b.type = "button"; b.setAttribute("aria-pressed", String(i === current));
    b.addEventListener("click", () => { $$("button", host).forEach((o, j) => o.setAttribute("aria-pressed", String(j === i))); onPick(i); });
  });
}
function canvas(el, h) { el.textContent = ""; const w = Math.max(240, el.clientWidth); return [S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}` }, el), w]; }
const DRAW = [];
const figure = (fn) => { DRAW.push(fn); fn(); };

// ---- lookups
const ladder = (table, molecule) => D.ladder.find((r) => r.table === table && (!molecule || r.molecule === molecule));
const power = (sd, truth, n) => D.plate.power.filter((r) => r.if === truth && r.candidates === n).sort((a, b) => a.sd - b.sd)[sd];
const PHOS = "phosphines, active", HACT = "hydrogenation, active", HEE = "hydrogenation, |ee|";
const RIGHT = "the equation is right";

// ---- numbers in the text
const NUM = {
  phosLevels: f2(ladder(PHOS).ranks[0][0]), phosRank: f3(ladder(PHOS).rank_adds[0][0]),
  phosScale: `${D.scale[PHOS].in_order} of ${D.scale[PHOS].n}`, phosPatterns: String(D.scale[PHOS].patterns),
  eeRank1: ci(ladder(HEE).rank_adds[0]),
  famApairs: String(D.family["SM1 to SM3"].pairs), famBpairs: String(D.family["SM4 and SM5"].pairs), famAid: ci(D.family["SM1 to SM3"].identity),
  sdEq: f2(D.plate.left_over_sd.equation), nSim: String(D.plate.n_sim),
  pl17: pct(power(1, RIGHT, 17)["equation better"]), pl12: pct(power(1, RIGHT, 12)["equation better"]),
  pl8: pct(power(1, RIGHT, 8)["equation better"]), pl8ind: pct(power(0, RIGHT, 8)["equation better"]),
  version: D.versions.transferledger,
};
for (const e of $$("[data-n]")) { const v = NUM[e.dataset.n]; if (v == null) throw new Error("no number for " + e.dataset.n); e.textContent = v; }

// ---- a row of marks with intervals, on one axis
function rowsChart(el, rows, opt) {
  opt = opt || {};
  const stacked = el.clientWidth < 520, vw = 124, lw = stacked ? 0 : (opt.label || 190);
  const hs = rows.map((r) => (stacked ? 18 : 0) + 20 * r.marks.length + 10);
  const [svg, W] = canvas(el, hs.reduce((a, b) => a + b, 0) + 26);
  const all = rows.flatMap((r) => r.marks.flatMap((m) => m.v.filter((x) => x != null)));
  const lo = opt.min != null ? opt.min : Math.min(0, ...all), hi = opt.max != null ? opt.max : Math.max(...all);
  const pad = (hi - lo) * 0.04, x0 = lw + 6, x1 = W - vw - 8;
  const sx = (v) => x0 + ((Math.max(lo - pad, Math.min(hi + pad, v)) - (lo - pad)) / (hi - lo + 2 * pad)) * (x1 - x0);
  const bottom = hs.reduce((a, b) => a + b, 0);
  const step = (hi - lo) > 1.2 ? 0.5 : (hi - lo) > 0.5 ? 0.2 : 0.1;
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    S("line", { class: Math.abs(v) < 1e-9 ? "zero" : "grid", x1: sx(v), x2: sx(v), y1: 0, y2: bottom }, svg);
    T(svg, sx(v), bottom + 16, f1(v), { class: "m", "text-anchor": "middle" });
  }
  let y = 0;
  rows.forEach((r, i) => {
    if (stacked) T(svg, 0, y + 13, r.label, { class: "s halo" }); else T(svg, lw - 6, y + 19, r.label, { "text-anchor": "end", class: r.strong ? "s" : "" });
    r.marks.forEach((m, j) => {
      const cy = y + (stacked ? 18 : 0) + 15 + 20 * j, c = m.cls || "";
      if (m.v[1] != null) S("line", { class: "wh " + c, x1: sx(m.v[1]), x2: sx(m.v[2]), y1: cy, y2: cy }, svg);
      S("circle", { class: "d " + c, cx: sx(m.v[0]), cy, r: 5 }, svg);
      T(svg, W, cy + 4, m.v[1] != null ? ci(m.v) : f2(m.v[0]), { class: "m", "text-anchor": "end" });
      if (m.tip) tipOn(S("rect", { class: "hit", x: x0, y: cy - 10, width: x1 - x0, height: 20 }, svg), m.tip);
    });
    y += hs[i];
  });
}
function barsChart(el, rows, max, unit) {
  const stacked = el.clientWidth < 520, lw = stacked ? 0 : 210, vw = 96, rh = stacked ? 40 : 26;
  const [svg, W] = canvas(el, rows.length * rh + 4);
  const x0 = lw + 6, x1 = W - vw - 8, sx = (v) => ((Math.max(0, v)) / max) * (x1 - x0);
  rows.forEach((r, i) => {
    const y = i * rh + (stacked ? 16 : 0);
    if (stacked) T(svg, 0, y - 3, r.label, { class: "s" }); else T(svg, lw - 6, y + 15, r.label, { "text-anchor": "end" });
    S("rect", { class: "track", x: x0, y: y + 4, width: sx(r.track != null ? r.track : max), height: 14, rx: 3 }, svg);
    if (r.v > 0) S("rect", { class: "bar " + (r.cls || ""), x: x0, y: y + 4, width: Math.max(2, sx(r.v)), height: 14, rx: 3 }, svg);
    T(svg, W, y + 15, f2(r.v) + (unit || ""), { class: "m", "text-anchor": "end" });
    if (r.tip) tipOn(S("rect", { class: "hit", x: x0, y, width: x1 - x0, height: rh }, svg), r.tip);
  });
}
function worth(row, word) {
  return [
    { label: "unit_ceiling, additive curves", marks: [{ v: row.ceiling_additive, cls: "f" }] },
    { label: "unit_ceiling, gradient boosting", marks: [{ v: row.ceiling_any, cls: "f" }] },
    { label: "identity model, level only", marks: [{ v: row.level_adds }] },
    { label: "identity model, " + (row.best_at === "as a level" ? "best rank: level only" : "best: " + row.best_at.replace("at rank", "rank")), strong: true, marks: [{ v: row.best, cls: "r" }] },
  ].map((r) => { r.marks[0].tip = `What knowing the ${word} adds to the skill on hidden cells: ${ci(r.marks[0].v)}`; return r; });
}

// ---- fig. 01: the model as blocks
(function scheme() {
  const tile = (g, x, y, cls, op) => S("rect", Object.assign({ class: cls, x, y, width: 16, height: 16, rx: 2 }, op != null ? { opacity: op } : {}), g);
  const lev = [5, 4, 4, 3, 1, 0], ease = [1, 0.8, 0.6, 0.45, 0.25];
  for (let r = 0; r < 6; r++) for (let c = 0; c < 5; c++) tile($("#sch-table"), 20 + 19 * c, 34 + 19 * r, c < lev[r] ? "t1" : "t0");
  for (let r = 0; r < 6; r++) tile($("#sch-col"), 258, 34 + 19 * r, "t1", 0.15 + 0.17 * lev[r]);
  for (let c = 0; c < 5; c++) tile($("#sch-row"), 330 + 19 * c, 82, "t1", ease[c]);
  [0.9, 0.2, 0.7, 0.35, 0.95, 0.5].forEach((o, r) => tile($("#sch-u"), 484, 34 + 19 * r, "tr", o));
  [0.9, 0.85, 0.75, 0.2, 0.3].forEach((o, c) => tile($("#sch-v"), 540 + 19 * c, 82, "tb", o));
})();

// ---- fig. 02: three ways to hide
(function hide3() {
  const cards = [
    ["the ledger (already in use)", false, "Hide whole molecules", "Nothing of a hidden molecule is known, so only its descriptors can say anything about it.", "Asks: does the description transfer to a new molecule?", (r, c) => (r >= 6 ? 1 : 0)],
    ["identity model", true, "Hide scattered cells", "Every molecule keeps some reactions in training, so its label is enough. No descriptor is used.", "Asks: how much does a molecule's identity hold, and in how many numbers?", (r, c) => (c === (2 * r + 1) % 5 ? 1 : 0)],
    ["k known reactions", true, "Hide the molecule, put k reactions back", "The new molecule has run k reactions (here k = 1). Its other reactions are scored.", "Asks: how many experiments is a description worth?", (r, c) => (r >= 6 ? (c === (r === 6 ? 1 : 3) ? 2 : 1) : 0)],
  ];
  for (const [small, isNew, head, text, asks, state] of cards) {
    const card = H("div", "hcard", null, $("#hide3"));
    const sm = H("small", null, small, card); if (isNew) H("span", "new", "new", sm);
    H("b", null, head, card);
    const svg = S("svg", { width: 190, height: 156, viewBox: "0 0 190 156", role: "img", "aria-label": head }, card);
    for (let r = 0; r < 8; r++) for (let c = 0; c < 5; c++) {
      const k = state(r, c), a = { class: "k" + k, x: 19 * c + (k === 1 ? 0.75 : 0), y: 19 * r + (k === 1 ? 0.75 : 0), width: k === 1 ? 14.5 : 16, height: k === 1 ? 14.5 : 16, rx: 2 };
      S("rect", a, svg);
    }
    T(svg, 104, 12, "molecules"); T(svg, 104, 25, "in the table");
    if (small !== "identity model") { T(svg, 104, 126, "new"); T(svg, 104, 139, "molecules"); }
    H("span", null, text, card); H("div", "asks", asks, card);
  }
})();

// ---- fig. 03: the phosphine table
const phos = { order: 0, hot: null };
const PL = D.phos.ligands;
const phosOrders = [PL.map((_, i) => i), PL.map((_, i) => i).sort((a, b) => PL[a].vbur - PL[b].vbur), PL.map((_, i) => i).sort((a, b) => PL[a].id.localeCompare(PL[b].id))];
const ligTip = (l) => `${l.id}: active in ${l.row.reduce((a, b) => a + b, 0)} of 5. Level ${f1(l.level)}, buried volume ${f1(l.vbur)} %.`;
function setHot(i) { phos.hot = i; $$("#phos-grid .hl, #phos-scatter .d").forEach((e) => { if (e.classList.contains("hl")) e.setAttribute("visibility", +e.dataset.i === i ? "visible" : "hidden"); else e.classList.toggle("hot", +e.dataset.i === i); }); }
function drawPhosGrid() {
  const el = $("#phos-grid"), wide = el.clientWidth > 640, g = wide ? 150 : 16, rh = 20;
  const [svg, W] = canvas(el, 5 * rh + 4), w = (W - g) / PL.length, order = phosOrders[phos.order];
  D.phos.reactions.forEach((name, r) => {
    const t = T(svg, g - 8, r * rh + 14, wide ? `coupling ${r + 1} · ${pct(D.phos.share_active[r])} active` : String(r + 1), { "text-anchor": "end", class: "m" });
    tipOn(t, `${name}: ${pct(D.phos.share_active[r])} of the ligands are active.`);
  });
  order.forEach((i, pos) => {
    const l = PL[i], x = g + pos * w;
    l.row.forEach((v, r) => S("rect", { class: v ? "c1" : "c0", x, y: r * rh, width: Math.max(1, w - (w > 5 ? 1.5 : 0.5)), height: rh - 2, rx: w > 6 ? 1.5 : 0 }, svg));
    S("rect", { class: "hl", "data-i": i, x: x - 1, y: -1.5, width: w + 0.5, height: 5 * rh + 1, visibility: "hidden" }, svg);
    tipOn(S("rect", { class: "hit", x, y: 0, width: w, height: 5 * rh }, svg), () => ligTip(l), () => setHot(i), () => setHot(null));
  });
}
function drawPhosScatter() {
  const [svg, W] = canvas($("#phos-scatter"), 270), m = { l: 40, r: 8, t: 26, b: 38 };
  const xs = PL.map((l) => l.vbur), ys = PL.map((l) => l.level);
  const xa = Math.floor(Math.min(...xs) - 1), xb = Math.ceil(Math.max(...xs) + 1), ya = Math.floor(Math.min(...ys)) - 0.5, yb = Math.ceil(Math.max(...ys)) + 0.5;
  const sx = (v) => m.l + ((v - xa) / (xb - xa)) * (W - m.l - m.r), sy = (v) => m.t + (1 - (v - ya) / (yb - ya)) * (270 - m.t - m.b);
  const [w0, w1] = D.phos.window;
  S("rect", { class: "band", x: sx(w0), y: m.t, width: sx(w1) - sx(w0), height: 270 - m.t - m.b }, svg);
  for (const v of [w0, w1]) S("line", { class: "bedge", x1: sx(v), x2: sx(v), y1: m.t, y2: 270 - m.b }, svg);
  for (let v = Math.ceil(ya / 2) * 2; v <= yb; v += 2) { S("line", { class: v === 0 ? "zero" : "grid", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, svg); T(svg, m.l - 6, sy(v) + 4, minus(v), { class: "m", "text-anchor": "end" }); }
  for (let v = Math.ceil(xa / 5) * 5; v <= xb; v += 5) T(svg, sx(v), 270 - m.b + 16, String(v), { class: "m", "text-anchor": "middle" });
  T(svg, (m.l + W - m.r) / 2, 266, "minimum buried volume, %", { "text-anchor": "middle" });
  T(svg, m.l, 13, "level (log-odds), fitted without descriptors");
  PL.forEach((l, i) => tipOn(S("circle", { class: "d", "data-i": i, cx: sx(l.vbur), cy: sy(l.level), r: 4.5 }, svg), () => ligTip(l), () => setHot(i), () => setHot(null)));
}
pills($("#phos-order"), ["the fitted level", "buried volume", "name"], 0, (i) => { phos.order = i; drawPhosGrid(); });
figure(drawPhosGrid); figure(drawPhosScatter);
figure(() => rowsChart($("#phos-worth"), worth(ladder(PHOS), "ligand"), { min: 0, max: 0.6 }));

// ---- fig. 04: the |ee| table
const ee = { order: 0 };
const EL = D.ee.ligands;
const famMean = (l, cols) => { const v = cols.map((c) => l.row[c]).filter((x) => x != null); return v.length ? v.reduce((p, q) => p + q, 0) / v.length : -1; };
const eeOrders = [[0, 1, 2], [3, 4]].map((cols) => EL.map((_, i) => i).sort((i, j) => famMean(EL[j], cols) - famMean(EL[i], cols)));
function drawEeGrid() {
  const el = $("#ee-grid"), wide = el.clientWidth > 640, g = wide ? 150 : 34, rh = 20;
  const [svg, W] = canvas(el, 5 * rh + 9), w = (W - g) / EL.length, order = eeOrders[ee.order];
  D.ee.substrates.forEach((s, r) => T(svg, g - 8, r * rh + (r > 2 ? 19 : 14), wide ? `${s} · mean |ee| ${f2(D.ee.mean[r])}` : s, { "text-anchor": "end", class: "m" }));
  order.forEach((i, pos) => {
    const l = EL[i], x = g + pos * w;
    l.row.forEach((v, r) => {
      if (v == null) return;
      const a = { x, y: r * rh + (r > 2 ? 5 : 0), width: w + 0.3, height: rh - 2, "shape-rendering": "crispEdges" };
      S("rect", Object.assign({ class: "c0" }, a), svg); S("rect", Object.assign({ class: "c1", opacity: Math.max(0, Math.min(1, v)).toFixed(2) }, a), svg);
    });
    tipOn(S("rect", { class: "hit", x, y: 0, width: w, height: 5 * rh + 5 }, svg), () => "|ee|: " + D.ee.substrates.map((s, r) => `${s} ${l.row[r] == null ? "none" : f2(l.row[r])}`).join(", "));
  });
}
function drawEeCorr() {
  const el = $("#ee-corr"), n = 5, g = 42, c = Math.min(58, (Math.max(240, el.clientWidth) - g) / n);
  const [svg] = canvas(el, g + n * c + 6);
  D.ee.substrates.forEach((s, i) => { T(svg, g + i * c + c / 2, g - 10, s, { class: "m", "text-anchor": "middle" }); T(svg, g - 8, g + i * c + c / 2 + 4, s, { class: "m", "text-anchor": "end" }); });
  D.ee.corr.forEach((row, i) => row.forEach((v, j) => {
    const o = Math.max(0, v) * 0.9;
    S("rect", { class: "c0", x: g + j * c + 1, y: g + i * c + 1, width: c - 2, height: c - 2, rx: 3 }, svg);
    S("rect", { class: "c1", opacity: o.toFixed(2), x: g + j * c + 1, y: g + i * c + 1, width: c - 2, height: c - 2, rx: 3 }, svg);
    const t = T(svg, g + j * c + c / 2, g + i * c + c / 2 + 4, f2(v), { class: "m", "text-anchor": "middle" });
    t.style.fill = o > 0.5 ? "var(--panel)" : "var(--ink)";
  }));
  S("rect", { class: "hl", x: g - 1.5, y: g - 1.5, width: 3 * c + 3, height: 3 * c + 3, rx: 5 }, svg);
  S("rect", { class: "hl", x: g + 3 * c - 1.5, y: g + 3 * c - 1.5, width: 2 * c + 3, height: 2 * c + 3, rx: 5 }, svg);
}
pills($("#ee-order"), ["SM1 to SM3", "SM4 and SM5"], 0, (i) => { ee.order = i; drawEeGrid(); });
figure(drawEeGrid); figure(drawEeCorr);
figure(() => rowsChart($("#ee-worth"), worth(ladder(HEE), "ligand"), { min: 0, max: 0.45 }));

// ---- fig. 05: one ledger per family of substrates
function famRows(f) {
  const rows = [{ label: "the ligand's identity, every ligand seen", strong: true, marks: [{ v: f.identity }] }];
  for (const k of ["random forest", "curves", "equation"]) rows.push({ label: `${k}, new ligand`, marks: [{ v: f.new_ligand[k], cls: "r", tip: `${k}: ${f2(f.seen[k])} on ligands seen in training, ${ci(f.new_ligand[k])} on a new ligand` }] });
  return rows;
}
figure(() => rowsChart($("#fam-a"), famRows(D.family["SM1 to SM3"]), { min: -0.1, max: 0.7, label: 230 }));
figure(() => rowsChart($("#fam-b"), famRows(D.family["SM4 and SM5"]), { min: -0.1, max: 0.7, label: 230 }));

// ---- fig. 06: the rank ladder
const TABLES = Object.keys(D.tables), lad = { pick: 2 };
const SHORT = { [PHOS]: "phosphines, active", [HACT]: "hydrogenation, active", [HEE]: "hydrogenation, |ee|", "deoxyfluorination, yield": "deoxyfluorination", "direct arylation, yield": "direct arylation", "Buchwald-Hartwig, yield": "Buchwald-Hartwig" };
const LREAD = {
  [PHOS]: (r) => `One number per ligand: a trait adds ${f3(r.rank_adds[0][0])}.`,
  [HACT]: (r) => `Close to one number: a trait adds ${ci(r.rank_adds[0])}, which is not told from zero.`,
  [HEE]: (r) => `Two numbers: one trait adds ${ci(r.rank_adds[0])}, more than the level itself (${f2(r.level_adds[0])}).`,
};
function drawLadder() {
  const [svg, W] = canvas($("#lad-chart"), 300), m = { l: 36, r: 16, t: 14, b: 30 }, names = ["levels only", "1 trait", "2 traits", "3 traits"];
  const sx = (i) => m.l + 26 + (i / 3) * (W - m.l - m.r - 52), sy = (v) => m.t + (1 - v) * (300 - m.t - m.b);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) { S("line", { class: "grid", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, svg); T(svg, m.l - 6, sy(v) + 4, f2(v), { class: "m", "text-anchor": "end" }); }
  names.forEach((n, i) => T(svg, sx(i), 300 - 8, n, { "text-anchor": "middle" }));
  const line = (name, hot) => {
    const r = ladder(name), pts = r.ranks.map((v, i) => `${sx(i)},${sy(v[0])}`).join(" ");
    S("polyline", { class: "ln " + (hot ? "r" : "f"), points: pts }, svg);
    r.ranks.forEach((v, i) => {
      if (hot) { S("line", { class: "wh r", x1: sx(i), x2: sx(i), y1: sy(v[1]), y2: sy(v[2]) }, svg); T(svg, sx(i) + 8, sy(v[0]) - 8, f2(v[0]), { class: "s halo" }); }
      tipOn(S("circle", { class: "d " + (hot ? "r" : "f"), cx: sx(i), cy: sy(v[0]), r: hot ? 5 : 4 }, svg), `${SHORT[name]}, ${names[i]}: ${ci(v)}`);
    });
  };
  TABLES.forEach((n, i) => { if (i !== lad.pick) line(n, false); }); line(TABLES[lad.pick], true);
  const name = TABLES[lad.pick], r = ladder(name), others = D.ladder.filter((o) => o.table === name && o.molecule !== r.molecule);
  $("#lad-sub").textContent = `What knowing the ${r.molecule} is worth (${r.n} ${r.molecule}s)`;
  rowsChart($("#lad-worth"), worth(r, r.molecule), { min: 0, max: 1 });
  const read = LREAD[name] ? LREAD[name](r) : `Interactions matter: two traits add ${ci(r.rank_adds[1])} over levels. Boosting finds more than a low rank does here.`;
  $("#lad-read").textContent = read + (others.length ? " As a level, the other components add: " + others.map((o) => `${o.molecule} ${f2(o.level_adds[0])} (${o.n})`).join(", ") + "." : "");
}
pills($("#lad-pick"), TABLES.map((n) => SHORT[n]), lad.pick, (i) => { lad.pick = i; drawLadder(); });
figure(drawLadder);

// ---- fig. 07: a new molecule with k reactions known
const REV = D.reveal, rev = { pick: 7 };
const RNAME = { [PHOS + "|ligand"]: "phosphine", [HACT + "|ligand"]: "hydrogenation ligand, activity", [HEE + "|ligand"]: "hydrogenation ligand, |ee|", "deoxyfluorination, yield|alcohol": "alcohol",
  "deoxyfluorination, yield|sulfonyl fluoride": "sulfonyl fluoride", "direct arylation, yield|ligand": "ligand, direct arylation", "Buchwald-Hartwig, yield|additive": "additive", "Buchwald-Hartwig, yield|aryl halide": "aryl halide" };
const rname = (r) => RNAME[r.table + "|" + r.molecule];
const FOREST = "description (random forest)", HYBRID = "description + a level for the molecule", IDL = "identity, levels", ID1 = "identity, rank 1";
function drawReveal() {
  const r = REV[rev.pick], M = r.models, ks = Object.keys(M[IDL]).map(Number).sort((a, b) => a - b);
  const [svg, W] = canvas($("#rev-chart"), 320), m = { l: 44, r: 20, t: 12, b: 40 };
  const series = [[IDL, "b", ""], [ID1, "b", " dash"], [FOREST, "", ""], [HYBRID, "r", ""]];
  const lowest = Math.min(0, ...series.flatMap(([n]) => ks.map((k) => M[n][k][0]))), ya = Math.floor(lowest * 4 - 0.4) / 4, yb = 1;
  const sx = (i) => m.l + 20 + (i / (ks.length - 1)) * (W - m.l - m.r - 40), sy = (v) => m.t + (1 - (v - ya) / (yb - ya)) * (320 - m.t - m.b);
  for (let v = Math.ceil(ya * 4) / 4; v <= yb + 1e-9; v += ya < -0.5 ? 0.5 : 0.25) { S("line", { class: Math.abs(v) < 1e-9 ? "zero" : "grid", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, svg); T(svg, m.l - 6, sy(v) + 4, f2(v), { class: "m", "text-anchor": "end" }); }
  ks.forEach((k, i) => T(svg, sx(i), 320 - m.b + 17, String(k), { class: "m", "text-anchor": "middle" }));
  T(svg, (m.l + W - m.r) / 2, 316, `reactions of the new ${r.molecule} already known (of ${r.each})`, { "text-anchor": "middle" });
  const d0 = M[FOREST][0];
  S("rect", { class: "iband", x: m.l, y: sy(Math.min(yb, d0[2])), width: W - m.l - m.r, height: sy(Math.max(ya, d0[1])) - sy(Math.min(yb, d0[2])) }, svg);
  S("line", { class: "ln dash", x1: m.l, x2: W - m.r, y1: sy(d0[0]), y2: sy(d0[0]), style: "stroke-width:1.5" }, svg);
  for (const [n, c, dash] of series) {
    S("polyline", { class: `ln ${c}${dash}`, points: ks.map((k, i) => `${sx(i)},${sy(M[n][k][0])}`).join(" ") }, svg);
    ks.forEach((k, i) => tipOn(S("circle", { class: "d " + c, cx: sx(i), cy: sy(M[n][k][0]), r: dash ? 3.5 : 4.5 }, svg), `${n}${dash ? " (one trait)" : ""}, ${k} known: ${ci(M[n][k])}`));
  }
  const name = rname(r);
  $("#rev-big").textContent = `${f2(d0[0])} → ${f2(M[IDL][1][0])}`;
  $("#rev-read").textContent = `Skill on a new ${name}'s other reactions: from its description alone (${ci(d0)}), then from one known reaction and no descriptor (${ci(M[IDL][1])}). `
    + `Description plus a level from one known reaction: ${f2(M[HYBRID][1][0])}. The table has ${r.n} of them, ${r.each} reactions each.`;
}
pills($("#rev-pick"), REV.map(rname), rev.pick, (i) => { rev.pick = i; drawReveal(); });
figure(drawReveal);

// ---- fig. 08: which reaction to run first
const FIRST = Object.keys(D.one_known), first = { pick: 0 };
const FCAP = {
  [PHOS]: "For a phosphine, a coupling from the middle of the scale says most about the other four. The easiest and the hardest say least.",
  [HACT]: "For activity in hydrogenation no substrate stands out, and one known reaction adds little to the description.",
  [HEE]: "For |ee|, one of SM1 to SM3 says a lot about the others. SM4 or SM5 adds nothing to the description.",
};
const parse = (s) => s.match(/-?\d+\.\d+/g).map(Number);
function drawFirst() {
  const name = FIRST[first.pick], yes = D.tables[name].family === "binomial";
  rowsChart($("#first-chart"), D.one_known[name].map((r) => ({
    label: `${r.known} · ${yes ? pct(r.mean) + " active" : "mean " + f2(r.mean)}`,
    marks: [{ v: parse(r.identity), cls: "b", tip: `No descriptor, this reaction known: ${r.identity}` }, { v: parse(r.hybrid), cls: "r", tip: `Description plus a level from this reaction: ${r.hybrid}. Description alone on the same rows: ${r.forest}` }],
  })), { min: 0, max: 0.6, label: 300 });
  $("#first-cap").textContent = FCAP[name] + " Blue: no descriptor, that one reaction known. Red: the description plus a level fitted from it. Skill on the ligand's other reactions.";
}
pills($("#first-pick"), FIRST.map((n) => SHORT[n]), 0, (i) => { first.pick = i; drawFirst(); });
figure(drawFirst);

// ---- fig. 09: the plate
(function plateScheme() {
  const a = [[1, 0, 1, 0, 0], [0, 1, 0, 0, 1], [1, 0, 0, 1, 0], [0, 1, 1, 0, 0]], b = [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], sign = ["+", "−", "+", "−"];
  const grid = (g, x0, rows, lev) => rows.forEach((row, r) => {
    const y = 44 + r * 44;
    T(g, x0, y + 17, `ligand ${r + 1}`, { class: "m" });
    if (lev) { S("circle", { class: "box", cx: x0 + 78, cy: y + 12, r: 11 }, g); T(g, x0 + 78, y + 17, sign[r], { class: "h", "text-anchor": "middle" }); }
    row.forEach((v, c) => S("rect", { class: v ? "t1" : "t0", x: x0 + (lev ? 100 : 70) + c * 26, y, width: 22, height: 22, rx: 3 }, g));
  });
  grid($("#pl-a"), 10, a, false); grid($("#pl-b"), 280, b, true);
})();
function drawPlate() {
  const [svg, W] = canvas($("#pl-chart"), 250), m = { l: 44, r: 18, t: 10, b: 40 }, ns = [8, 12, 17], ya = 0.7;
  const sx = (n) => m.l + 62 + ((n - 8) / 9) * (W - m.l - m.r - 88), sy = (v) => m.t + (1 - (v - ya) / (1 - ya)) * (250 - m.t - m.b);
  for (const v of [0.7, 0.8, 0.9, 1]) { S("line", { class: "grid", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, svg); T(svg, m.l - 6, sy(v) + 4, pct(v), { class: "m", "text-anchor": "end" }); }
  ns.forEach((n) => T(svg, sx(n), 250 - m.b + 17, String(n), { class: "m", "text-anchor": "middle" }));
  T(svg, (m.l + W - m.r) / 2, 246, "candidates on the plate", { "text-anchor": "middle" });
  ["", "r", "b"].forEach((c, s) => {
    const v = ns.map((n) => power(s, RIGHT, n));
    S("polyline", { class: "ln " + c, points: v.map((p, i) => `${sx(ns[i])},${sy(p["equation better"])}`).join(" ") }, svg);
    v.forEach((p, i) => tipOn(S("circle", { class: "d " + c, cx: sx(ns[i]), cy: sy(p["equation better"]), r: 4.5 }, svg), `${ns[i]} candidates, ligand level sd ${f2(p.sd)}: the equation is shown better in ${(100 * p["equation better"]).toFixed(1)} % of plates; not told apart in ${(100 * p["not told apart"]).toFixed(1)} %.`));
    T(svg, sx(8) - 9, sy(v[0]["equation better"]) + 4, pct(v[0]["equation better"]), { class: "s halo", "text-anchor": "end" });
  });
}
figure(drawPlate);

// ---- fig. 10: bits
const BT = [PHOS, HACT], bits = { pick: 0 };
function drawBits() {
  const name = BT[bits.pick], rows = D.bits.filter((r) => r.table === name && !/ 0 of its/.test(r.known)), of = rows[0].of;
  barsChart($("#bits-chart"), rows.map((r) => {
    const rung = r.known.startsWith("new ");
    return { label: rung ? r.known.replace(/^new \w+: /, "") : r.known.replace("its description and", "description +").replace("no description and", "no description,").replace(" of its reactions", " known"),
      v: r.bits, track: r.of, cls: rung ? "" : r.known.startsWith("no") ? "b" : "r", tip: `${r.known}: skill ${f2(r.skill)}, ${f2(r.bits)} of ${f2(r.of)} bits per reaction` };
  }), of, "");
  $("#bits-cap").textContent = `Of the ${f2(of)} bits per reaction that the baseline leaves open for a new ligand. Black: the ledger's rungs, nothing of the ligand measured. Blue: no descriptor, one or two of its reactions known. Red: descriptors plus one or two known reactions.`;
}
pills($("#bits-pick"), BT.map((n) => SHORT[n]), 0, (i) => { bits.pick = i; drawBits(); });
figure(drawBits);
figure(() => barsChart($("#ent-chart"), BT.flatMap((n) => [
  { label: `${SHORT[n].split(",")[0]}: five reactions, one by one`, v: D.entropy[n].one_by_one, cls: "f" },
  { label: `${SHORT[n].split(",")[0]}: the row of five`, v: D.entropy[n].row },
]), 5, " bits"));

let timer = null, lastW = window.innerWidth;
window.addEventListener("resize", () => { if (window.innerWidth === lastW) return; lastW = window.innerWidth; clearTimeout(timer); timer = setTimeout(() => DRAW.forEach((f) => f()), 120); });
