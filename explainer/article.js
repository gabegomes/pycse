"use strict";
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = "http://www.w3.org/2000/svg";
function S(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs || {}) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function H(tag, cls, text, parent) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; }
const minus = (s) => String(s).replace(/-/g, "−");
const f2 = (v) => minus(v.toFixed(2)), f1 = (v) => minus(v.toFixed(1)), f3 = (v) => minus(v.toFixed(3));
const sg = (v) => (v > 0 ? "+" : "") + f2(v);
const ci = (t) => `${f2(t[0])} [${f2(t[1])}, ${f2(t[2])}]`;
const sci = (t) => `${sg(t[0])} [${sg(t[1])}, ${sg(t[2])}]`;
const pct = (v) => Math.round(v * 100) + " %";
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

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
function tipOn(node, text) {
  const t = typeof text === "function" ? text : () => text;
  node.addEventListener("pointermove", (ev) => showTip(ev, t()));
  node.addEventListener("pointerdown", (ev) => showTip(ev, t()));
  node.addEventListener("pointerleave", hideTip);
}
window.addEventListener("scroll", hideTip, { passive: true });

function pills(host, items, current, onPick, cls) {
  host.textContent = "";
  items.forEach((it, i) => {
    const b = H("button", "pill " + (cls || "sm"), it.label, host);
    b.type = "button"; b.disabled = !!it.disabled; if (it.hidden) b.hidden = true;
    b.setAttribute("aria-pressed", String(i === current));
    b.addEventListener("click", () => onPick(i));
  });
}
const press = (host, i) => [...host.children].forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));

// ---- a plot frame: gridlines, axis, ticks, titles
function frame(host, o) {
  host.textContent = "";
  const w = Math.max(240, host.clientWidth || 600), h = o.h || 340;
  const m = { l: o.ml == null ? 44 : o.ml, r: o.mr == null ? 14 : o.mr, t: o.mt == null ? 22 : o.mt, b: o.mb == null ? 42 : o.mb };
  const s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": o.label || "" }, host);
  const sx = (v) => m.l + ((v - o.x[0]) / (o.x[1] - o.x[0])) * (w - m.l - m.r);
  const sy = (v) => h - m.b - ((v - o.y[0]) / (o.y[1] - o.y[0])) * (h - m.t - m.b);
  for (const t of o.yt || []) {
    S("line", { class: t === 0 && o.zero ? "zero" : "grid", x1: m.l, x2: w - m.r, y1: sy(t), y2: sy(t) }, s);
    S("text", { x: m.l - 7, y: sy(t) + 4, "text-anchor": "end" }, s).textContent = o.yfmt ? o.yfmt(t) : minus(t);
  }
  const step = w < 440 && (o.xt || []).length > 6 ? 2 : 1;
  (o.xt || []).forEach((t, i) => {
    if (i % step) return;
    S("line", { class: "axis", x1: sx(t), x2: sx(t), y1: h - m.b, y2: h - m.b + 4 }, s);
    S("text", { x: sx(t), y: h - m.b + 17, "text-anchor": "middle" }, s).textContent = o.xfmt ? o.xfmt(t) : minus(t);
  });
  S("line", { class: "axis", x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b }, s);
  if (o.xlab) S("text", { x: (m.l + w - m.r) / 2, y: h - 6, "text-anchor": "middle" }, s).textContent = o.xlab;
  if (o.ylab) S("text", { x: 2, y: m.t - 9 }, s).textContent = o.ylab;
  return { s, sx, sy, w, h, m };
}
function dot(F, x, y, cls, text, r) {
  const g = S("g", {}, F.s);
  S("circle", { class: "d " + cls, cx: F.sx(x), cy: F.sy(y), r: r || 4.5 }, g);
  if (text) tipOn(S("circle", { class: "hit", cx: F.sx(x), cy: F.sy(y), r: 10 }, g), text);
  return g;
}
const path = (pts) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
const redraws = [];
const ACT = {};
function reveal(sel) { const e = $(sel), r = e.getBoundingClientRect(); if (r.top < 60 || r.top > window.innerHeight * 0.55) e.scrollIntoView({ behavior: "smooth", block: "start" }); }
document.addEventListener("click", (ev) => { const b = ev.target.closest("[data-act]"); if (!b) return; const [k, a] = b.dataset.act.split(":"); if (ACT[k]) ACT[k](a); });
let rt = 0, lastW = window.innerWidth;
window.addEventListener("resize", () => { if (window.innerWidth === lastW) return; lastW = window.innerWidth; clearTimeout(rt); rt = setTimeout(() => redraws.forEach((f) => f()), 120); });

// ================= header: the gray tiles of the group site, at rest
(function () {
  const s = $("#amb");
  s.style.width = "100%";
  function draw() {
    s.textContent = "";
    const w = s.clientWidth || 1080, sz = w < 600 ? 46 : 74, gap = Math.round(sz * 0.22), r = rng(21);
    s.setAttribute("viewBox", `0 0 ${w} 420`);
    for (let y = 8; y < 420; y += sz + gap) for (let x = ((w + gap) % (sz + gap)) / 2; x < w - sz / 2; x += sz + gap) {
      const u = r(), o = u < 0.5 ? 0 : u < 0.78 ? 0.025 : u < 0.93 ? 0.05 : 0.085;
      if (o && (x > w * 0.66 || y < 60)) S("rect", { x, y, width: sz, height: sz, rx: 2, "fill-opacity": o }, s);
    }
  }
  redraws.push(draw); draw();
})();

// ================= fig 01: one reaction table
(function () {
  const P = DATA.phos, host = $("#ft-grid"), W = P.window, rows = [...P.reactions].sort((a, b) => b.active - a.active);
  const n = rows[0].pts.length, lig = DATA.ledger.ligand.shifts[0].models.curves, btns = $$("#f-table .ctl .pill");
  let mode = "all", first = true;
  const r = rng(11), cellT = new Set(), colT = new Set();
  while (cellT.size < 90) cellT.add(Math.floor(r() * n * rows.length));
  while (colT.size < 18) colT.add(Math.floor(r() * n));
  const vs = rows[0].pts.map((p) => p[0]);
  function draw() {
    host.textContent = "";
    const w = host.clientWidth, wide = w > 720, gut = wide ? 200 : 0, top = 30, cw = (w - gut) / n, ch = wide ? 24 : 18, gap = cw > 6 ? 1.6 : 0.7;
    const h = top + rows.length * ch + 42;
    const s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "The phosphine table as a grid of 450 tiles, one per reaction, shaded by yield" }, host);
    let k = 0;
    const i0 = vs.findIndex((x) => x >= W[0]), i1 = vs.length - 1 - [...vs].reverse().findIndex((x) => x <= W[1]);
    const bx0 = gut + i0 * cw, bx1 = gut + (i1 + 1) * cw - gap;
    S("path", { class: "br", d: `M${bx0},${top - 5} v-7 H${bx1} v7` }, s);
    S("text", { class: "s", x: (bx0 + bx1) / 2, y: top - 17, "text-anchor": "middle" }, s).textContent = wide ? "buried volume 25.1 to 31.4 %" : "25.1 to 31.4 %";
    rows.forEach((R, ri) => {
      if (wide) S("text", { class: "m", x: gut - 10, y: top + ri * ch + ch / 2 + 4, "text-anchor": "end" }, s).textContent = R.chip;
      R.pts.forEach((p, c) => {
        const x = gut + c * cw, y = top + ri * ch, id = ri * n + c;
        const rect = S("rect", { class: "c", x, y, width: cw - gap, height: ch - gap, rx: 1.5, "fill-opacity": (0.06 + 0.94 * Math.pow(p[1] / 100, 0.8)).toFixed(3) }, s);
        if (first) rect.setAttribute("style", `animation:pop .45s both;animation-delay:${c * 6}ms`);
        tipOn(rect, `Buried volume ${p[0]} %, yield ${p[1]} %. ${cap(R.full)}.`);
        if (mode === "shuf" && cellT.has(id)) S("rect", { class: "t", x: x - 0.4, y: y - 0.4, width: cw - gap + 0.8, height: ch - gap + 0.8, rx: 1.5, "pointer-events": "none", style: `animation-delay:${(k++ * 5)}ms` }, s);
      });
    });
    if (mode === "hide") for (const c of [...colT].sort((a, b) => a - b)) S("rect", { class: "t", x: gut + c * cw - 0.6, y: top - 1, width: cw - gap + 1.2, height: rows.length * ch - gap + 2, rx: 2, "pointer-events": "none", style: `animation-delay:${(k++ * 25)}ms` }, s);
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
    const act = rows.reduce((a, R) => a + R.pts.filter((p) => p[2]).length, 0);
    const txt = {
      all: [String(n * rows.length), `reactions, ${act} of them active. A model's job is to say which.`],
      shuf: [f2(lig.ref[0]), "skill on reactions held back at random, a fifth at a time. One such draw is outlined. Every ligand is still in the training rows."],
      hide: [f2(lig.new[0]), "skill on the reactions of hidden ligands, a fifth of the ligands at a time. One such draw is outlined. The model never saw them, and here it still works."],
    }[mode];
    $("#ft-big").textContent = txt[0]; $("#ft-lbl").textContent = txt[1]; first = false;
    btns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  }
  btns.forEach((b) => b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  redraws.push(draw); draw();
})();

// ================= fig 02: the same model, tested two ways
(function () {
  const host = $("#fs-chart"), models = ["gradient boosting", "curves", "equation"], rows = [];
  for (const [key, T] of Object.entries(DATA.ledger)) for (const sh of T.shifts) rows.push({ key, T, sh });
  let m = 0, hot = -1;
  function spread(items, gap, lo, hi) {
    items.sort((a, b) => a.y - b.y);
    let prev = -1e9;
    for (const it of items) { it.ly = Math.max(it.y, prev + gap, lo); prev = it.ly; }
    let next = hi + gap;
    for (let i = items.length - 1; i >= 0; i--) { items[i].ly = Math.min(items[i].ly, next - gap); next = items[i].ly; }
  }
  function draw() {
    host.textContent = "";
    const w = host.clientWidth, wide = w > 720, h = wide ? 470 : 430, L = wide ? 262 : 84, R = wide ? 300 : 150, top = 34, bot = 16, lo = -1.15, hi = 1;
    const s = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Skill on shuffled reactions against skill with a component hidden, for every table" }, host);
    const x1 = L, x2 = w - R, sy = (v) => top + ((hi - v) / (hi - lo)) * (h - top - bot);
    for (const t of [-1, -0.5, 0, 0.5, 1]) {
      S("line", { class: t === 0 ? "zero" : "grid", x1: x1 - 6, x2: x2 + 6, y1: sy(t), y2: sy(t) }, s);
      S("text", { x: 0, y: sy(t) + 4, class: "m" }, s).textContent = minus(t);
      if (t === 0 && wide) S("text", { x: 0, y: sy(t) + 19 }, s).textContent = "below: worse than guessing the average";
    }
    S("text", { class: "s", x: x1, y: 14, "text-anchor": wide ? "end" : "middle" }, s).textContent = wide ? "shuffled reactions" : "shuffled";
    S("text", { class: "s", x: x2, y: 14, "text-anchor": wide ? "start" : "middle" }, s).textContent = wide ? "one component hidden" : "hidden";
    S("line", { class: "axis", x1, x2: x1, y1: top - 6, y2: h - bot }, s); S("line", { class: "axis", x1: x2, x2, y1: top - 6, y2: h - bot }, s);
    const key = models[m], left = {}, right = [];
    rows.forEach((r, i) => {
      const v = r.sh.models[key], a = v.ref[0], b = v.new[0], off = b < lo, fall = b < 0.05;
      const g = S("g", { style: `cursor:pointer;opacity:${hot < 0 || hot === i ? 1 : 0.18}` }, s);
      const yb = off ? h - bot + 2 : sy(b);
      S("line", { class: "ln " + (fall ? "r" : ""), x1, y1: sy(a), x2, y2: yb, "stroke-width": hot === i ? 3 : 2 }, g);
      if (off) S("path", { d: `M${x2 - 5},${yb - 7} L${x2},${yb + 2} L${x2 + 5},${yb - 7} z`, fill: "var(--red)" }, g);
      else S("circle", { cx: x2, cy: yb, r: 4, class: "d " + (fall ? "n" : "a") }, g);
      S("circle", { cx: x1, cy: sy(a), r: 4, class: "d a" }, g);
      const hit = S("line", { x1, y1: sy(a), x2, y2: yb, stroke: "transparent", "stroke-width": 14 }, g);
      const own = r.sh.own.map((bk) => r.sh.cells[bk][3]).join(", ");
      tipOn(hit, `${r.T.label}, ${r.sh.unit} hidden (${r.sh.n} in the table). ${cap(key)}: ${f2(a)} on shuffled reactions, ${ci(v.new)} hidden. Own descriptors: ${own}.`);
      hit.addEventListener("pointerenter", () => { if (hot !== i) { hot = i; draw(); } });
      hit.addEventListener("click", () => window.showLedger && window.showLedger(r.key, r.sh.name));
      (left[r.key] = left[r.key] || { y: sy(a), label: r.T.label, v: a });
      right.push({ y: yb, i, fall, label: `${r.sh.unit}${wide ? ` (${r.sh.n})` : ""}`, tab: r.T.label.split(",")[0].replace(" (control)", ""), v: b });
    });
    host.onpointerleave = () => { if (hot >= 0) { hot = -1; draw(); } };
    const ls = Object.values(left); spread(ls, 16, top, h - bot);
    for (const l of ls) {
      S("line", { class: "grid", x1: x1 - 5, x2: x1 - 12, y1: l.y, y2: l.ly }, s);
      S("text", { x: x1 - 15, y: l.ly + 4, "text-anchor": "end" }, s).textContent = wide ? `${l.label}  ${f2(l.v)}` : f2(l.v);
    }
    spread(right, 15, top, h - bot + 2);
    for (const q of right) {
      S("line", { class: "grid", x1: x2 + 6, x2: x2 + 13, y1: q.y, y2: q.ly }, s);
      const t = S("text", { x: x2 + 16, y: q.ly + 4, class: hot === q.i ? "s" : "" }, s);
      t.textContent = `${f2(q.v)}  ${q.label}`;
      if (wide) S("tspan", { fill: "var(--faint)" }, t).textContent = "  " + q.tab;
    }
  }
  pills($("#fs-pills"), models.map((k) => ({ label: cap(k) })), 0, (i) => { m = i; press($("#fs-pills"), i); draw(); });
  ACT.slope = (a) => { const [key, shift] = a.split("|"); m = 0; press($("#fs-pills"), 0); hot = rows.findIndex((r) => r.key === key && r.sh.name === shift); draw(); reveal("#f-slope"); };
  redraws.push(draw); draw();
})();

// ================= fig 03: how it connects (thumbnails drawn from the data)
(function () {
  const P = DATA.phos.reactions, K = DATA.kan.ligand.features, vb = (h) => ({ viewBox: `0 0 150 ${h}`, preserveAspectRatio: "xMidYMid meet", "aria-hidden": "true" });
  function grid(host, test) {
    const s = S("svg", vb(54), host), cols = 22, rs = [...P].sort((a, b) => b.active - a.active);
    for (let c = 0; c < cols; c++) for (let r = 0; r < rs.length; r++) {
      const p = rs[r].pts[Math.floor((c * 90) / cols) + 2];
      S("rect", { x: c * 6.8, y: r * 10.4 + 1, width: 5.6, height: 9, rx: 1, fill: "var(--ink)", "fill-opacity": (0.06 + 0.94 * Math.pow(p[1] / 100, 0.8)).toFixed(2) }, s);
    }
    if (test) for (const c of [3, 9, 16]) S("rect", { x: c * 6.8 - 0.8, y: 0, width: 7.2, height: 53, rx: 1.5, fill: "none", stroke: "var(--red)", "stroke-width": 1.4 }, s);
  }
  grid($("#th-table"), false); grid($("#th-test"), true);
  const sc = S("svg", vb(54), $("#th-curves"));
  [["pct_Vbur_min", 2], ["V_min", 80]].forEach(([k, x0]) => {
    const f = K.find((q) => q.key === k), lo = Math.min(...f.y), hi = Math.max(...f.y);
    S("path", { d: path(f.y.map((v, i) => [x0 + (i / (f.y.length - 1)) * 66, 48 - ((v - lo) / (hi - lo)) * 40])), fill: "none", stroke: "var(--ink)", "stroke-width": 1.8, "stroke-linejoin": "round" }, sc);
    S("line", { x1: x0, x2: x0 + 66, y1: 51, y2: 51, stroke: "var(--faint)", "stroke-width": 1 }, sc);
  });
  const se = S("svg", vb(54), $("#th-eq"));
  [["var(--faint)", 4], ["var(--red)", 56], ["var(--blue)", 108]].forEach(([c, x], i) => {
    S("rect", { x, y: 14, width: 30, height: 26, rx: 5, fill: c }, se);
    if (i) S("text", { x: x - 11, y: 33, "text-anchor": "middle", "font-size": 18, "font-family": "var(--mono)", fill: "var(--ink)" }, se).textContent = "+";
  });
  const sv = S("svg", vb(54), $("#th-verdict"));
  S("rect", { x: 4, y: 14, width: 30, height: 26, rx: 5, fill: "var(--ink)" }, sv);
  S("rect", { x: 57, y: 15, width: 28, height: 24, rx: 5, fill: "none", stroke: "var(--red)", "stroke-width": 2 }, sv);
  S("rect", { x: 109, y: 15, width: 28, height: 24, rx: 5, fill: "none", stroke: "var(--faint)", "stroke-width": 2 }, sv);
  for (const t of DATA.truth) { const tr = H("tr", "", null, $("#truth-body")); for (const k of ["q", "truth", "spline", "kan"]) H("td", "", minus(t[k]), tr); }
})();

// ================= fig 04: a model, taken apart
(function () {
  const K = DATA.kan, keys = Object.keys(K), tiles = $("#fm-tiles"), big = $("#fm-big");
  const word = { Complex: "no simple shape", "Inverted U": "inverted U", "U-shaped": "U shape" };
  const nice = (sh) => word[sh] || sh.toLowerCase();
  let t = 0, cur = 0;
  function consensus(f) { const c = {}; for (const s of f.folds) c[s] = (c[s] || 0) + 1; const best = Object.keys(c).sort((a, b) => c[b] - c[a])[0]; return [best, c[best]]; }
  function yrange(T, f) {
    let lo = Math.min(...f.y, ...f.lo), hi = Math.max(...f.y, ...f.hi);
    if (T.ylab.includes("yield")) { lo = Math.max(lo, -60); hi = Math.min(hi, 110); }
    const pad = (hi - lo) * 0.08 || 1; return [lo - pad, hi + pad];
  }
  const interp = (f, x) => { for (let i = 1; i < f.x.length; i++) if (x <= f.x[i]) { const u = (x - f.x[i - 1]) / ((f.x[i] - f.x[i - 1]) || 1); return f.y[i - 1] + u * (f.y[i] - f.y[i - 1]); } return f.y[f.y.length - 1]; };
  function drawTiles() {
    const T = K[keys[t]];
    tiles.textContent = "";
    T.features.forEach((f, i) => {
      const b = H("button", "tile", null, tiles); b.type = "button"; b.setAttribute("aria-pressed", String(i === cur));
      H("span", "nm", f.name, b);
      const sp = H("span", "sp", null, b); sp.style.display = "block";
      const s = S("svg", { viewBox: "0 0 100 44", preserveAspectRatio: "none", "aria-hidden": "true" }, sp), [lo, hi] = yrange(T, f);
      const X = (j) => ((f.x[j] - f.x[0]) / ((f.x[f.x.length - 1] - f.x[0]) || 1)) * 100, Y = (v) => 42 - ((clamp(v, lo, hi) - lo) / (hi - lo)) * 40;
      S("path", { class: "e", d: path(f.hi.map((v, j) => [X(j), Y(v)]).concat(f.lo.map((v, j) => [X(j), Y(v)]).reverse())) + "Z" }, s);
      S("path", { class: "l", d: path(f.y.map((v, j) => [X(j), Y(v)])), "vector-effect": "non-scaling-stroke" }, s);
      const [best, cnt] = consensus(f), vd = H("span", "vd", null, b), d = H("span", "dots", null, vd);
      for (const sh of f.folds) H("i", sh === best ? "on" : "off", null, d);
      vd.appendChild(document.createTextNode(`${cnt}/5 ${nice(best)}`));
      b.addEventListener("click", () => { cur = i; drawTiles(); drawBig(); });
    });
    const by = $("#fm-byname"); by.hidden = !T.byname; by.textContent = "";
    if (T.byname) {
      const c = H("div", "chart", null, by), s = S("svg", { width: 150, height: 150, viewBox: "0 0 150 150", role: "img", "aria-label": "Mean yield per ligand, observed against the model" }, c);
      const q = (v) => 22 + (v / 60) * 120;
      S("line", { class: "axis", x1: 22, x2: 142, y1: 128, y2: 128 }, s); S("line", { class: "axis", x1: 22, x2: 22, y1: 8, y2: 128 }, s);
      S("line", { class: "grid", x1: q(0), y1: 150 - q(0), x2: q(60), y2: 150 - q(60) }, s);
      for (const [name, o, p] of T.byname) tipOn(S("circle", { class: "d a", cx: q(o), cy: 150 - q(p), r: 4 }, s), `${name}: observed ${o} %, model ${p} %`);
      S("text", { x: 82, y: 146, "text-anchor": "middle" }, s).textContent = "observed mean yield";
      S("text", { x: 26, y: 14 }, s).textContent = "the model's";
      H("div", "", "Each dot is one of the twelve ligands: its mean yield in the table, and the model's mean prediction for it on shuffled reactions. They all sit on the diagonal. The model knows every ligand by name.", by);
    }
  }
  function drawBig() {
    const T = K[keys[t]], f = T.features[cur], [lo, hi] = yrange(T, f), x0 = f.x[0], x1 = f.x[f.x.length - 1];
    const F = frame(big, { h: 330, x: [x0 - (x1 - x0) * 0.02, x1 + (x1 - x0) * 0.02], y: [lo, hi], yt: ticks(lo, hi, 5), xt: ticks(x0, x1, 6), xlab: f.name, ylab: T.ylab, zero: true,
      label: `The curve learned for ${f.name}`, xfmt: (v) => minus(+v.toPrecision(4)), yfmt: (v) => minus(+v.toPrecision(3)) });
    const cid = "clip-fm", cp = S("clipPath", { id: cid }, S("defs", {}, F.s));
    S("rect", { x: F.m.l, y: F.m.t, width: F.w - F.m.l - F.m.r, height: F.h - F.m.t - F.m.b }, cp);
    const g = S("g", { "clip-path": `url(#${cid})` }, F.s);
    S("path", { class: "env", d: path(f.hi.map((v, j) => [F.sx(f.x[j]), F.sy(v)]).concat(f.lo.map((v, j) => [F.sx(f.x[j]), F.sy(v)]).reverse())) + "Z" }, g);
    S("path", { class: "ln", d: path(f.y.map((v, j) => [F.sx(f.x[j]), F.sy(v)])) }, g);
    for (const [k, word2] of [["rise", "rises at"], ["fall", "falls at"]]) if (f[k] != null && f[k] > x0 && f[k] < x1 && /Window|Step|Saturating/.test(f.shape) && consensus(f)[1] >= 4) {
      S("line", { class: "bedge", x1: F.sx(f[k]), x2: F.sx(f[k]), y1: F.m.t, y2: F.h - F.m.b }, F.s);
      S("text", { class: "s halo", x: F.sx(f[k]) + (k === "rise" ? -5 : 5), y: F.m.t + 10, "text-anchor": k === "rise" ? "end" : "start" }, F.s).textContent = `${word2} ${+f[k].toPrecision(3)}`;
    }
    if (f.sup) for (const v of f.sup) {
      S("line", { x1: F.sx(v), x2: F.sx(v), y1: F.h - F.m.b, y2: F.h - F.m.b - (f.n <= 40 ? 9 : 5), stroke: "var(--ink)", "stroke-width": f.n <= 40 ? 1.6 : 1, opacity: f.n <= 40 ? 0.9 : 0.45 }, F.s);
      if (f.n <= 40) { const y = interp(f, v); if (y >= lo && y <= hi) S("circle", { class: "d a", cx: F.sx(v), cy: F.sy(y), r: 3.5 }, F.s); }
    }
    const [best] = consensus(f), R = $("#fm-refits"); R.textContent = "";
    R.appendChild(document.createTextNode("five refits call it"));
    for (const sh of f.folds) H("span", "c" + (sh === best ? "" : " x"), nice(sh), R);
    $("#fm-cap").textContent = `${cap(f.comp)} descriptor with ${f.n} distinct values among the ${T.n} ${T.units}. The line is the model's curve, the band the spread of five refits.` +
      (f.sup && f.n <= 40 ? " Each tick and dot is one distinct value: between them nothing holds the curve." : f.sup ? " The ticks are the 90 ligands. The equation of fig. 09, fitted with splines, puts the same window at 25.1 to 31.4 %." : "");
    const fm = $("#fm-formula"); fm.textContent = "";
    H("b", "", "curve for ", fm); H("i", "", f.name.split(" (")[0], fm); fm.appendChild(document.createTextNode(" = the average change in the prediction as it moves"));
    H("small", "", `The other ${T.nfeat - 1} descriptors stay as they are in each reaction. Of the ${T.nfeat} descriptors, the ${T.features.length} with the largest effect are shown. Select one.`, fm);
  }
  function ticks(lo, hi, n) { const span = hi - lo, st = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / st, step = st * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1), out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-12 ? 0 : +v.toPrecision(10)); return out; }
  pills($("#fm-pills"), keys.map((k) => ({ label: `${K[k].label} · ${K[k].n} ${K[k].units}` })), 0, (i) => { t = i; cur = 0; press($("#fm-pills"), i); drawTiles(); drawBig(); });
  ACT.model = (a) => { t = +a; cur = 0; press($("#fm-pills"), t); drawTiles(); drawBig(); reveal("#f-model"); };
  redraws.push(drawBig); drawTiles(); drawBig();
})();

// ================= fig 05: an equation, taken apart
(function () {
  const E = DATA.eq, Sg = (x) => 1 / (1 + Math.exp(-x)), Wf = (x) => Sg((x - E.window[0]) / E.window[2]) - Sg((x - E.window[1]) / E.window[2]);
  const elecf = (V) => E.vee[2] * Math.abs(V - E.vee[0]) / E.vee[1] + E.lin[2] * (V - E.lin[0]) / E.lin[1];
  const vIn = $("#fe-v"), vmIn = $("#fe-vm");
  let rx = 4, rule = false, obs = null;
  function calc() {
    const v = +vIn.value, vm = +vmIn.value, R = E.rx[rx];
    if (rule) return { v, vm, base: E.rule[0], w: E.rule[1], size: E.rule[1] * Wf(v), elec: 0 };
    return { v, vm, base: E.intercept + R.flag, w: E.wWindow + R.prod, size: (E.wWindow + R.prod) * Wf(v), elec: elecf(vm) };
  }
  function line(c) {
    const L = $("#fe-line"); L.textContent = "";
    L.appendChild(document.createTextNode("log-odds(active) = "));
    H("span", "g base", f2(c.base), L).dataset.part = "base";
    L.appendChild(document.createTextNode(" + "));
    H("span", "g size", `${f2(c.w)} × window(buried volume; 25.1, 31.4)`, L).dataset.part = "size";
    L.appendChild(document.createTextNode(" + "));
    H("span", "g elec" + (rule ? " off" : ""), `−2.73 × |V + 0.0586| / 0.0121 − 0.33 × (V + 0.055) / 0.0121`, L).dataset.part = "elec";
  }
  function mini(host, o) {
    const F = frame(host, { h: 128, x: o.x, y: o.y, yt: o.yt, xt: o.xt, ml: 30, mr: 8, mt: 10, mb: 22, zero: true, label: o.label, xfmt: o.xfmt });
    if (o.band) S("rect", { class: "band", x: F.sx(E.window[0]), y: F.m.t, width: F.sx(E.window[1]) - F.sx(E.window[0]), height: F.h - F.m.t - F.m.b }, F.s);
    if (o.rug) for (const q of o.rug) S("line", { x1: F.sx(q), x2: F.sx(q), y1: F.h - F.m.b, y2: F.h - F.m.b - 5, stroke: "var(--ink)", opacity: 0.4 }, F.s);
    const pts = []; for (let i = 0; i <= 90; i++) { const x = o.x[0] + (i / 90) * (o.x[1] - o.x[0]); pts.push([F.sx(x), F.sy(o.f(x))]); }
    S("path", { class: "ln " + o.cls, d: path(pts) }, F.s);
    S("line", { x1: F.sx(o.at), x2: F.sx(o.at), y1: F.sy(o.f(o.at)), y2: F.sy(0), stroke: "var(--ink)", "stroke-width": 1 }, F.s);
    S("circle", { cx: F.sx(o.at), cy: F.sy(o.f(o.at)), r: 5, fill: "var(--ink)", stroke: "var(--panel)", "stroke-width": 2 }, F.s);
    S("text", { class: "s halo", x: clamp(F.sx(o.at), F.m.l + 22, F.w - 26), y: clamp(F.sy(o.f(o.at)) + (o.f(o.at) >= 0 ? -9 : 17), 12, F.h - F.m.b - 4), "text-anchor": "middle" }, F.s).textContent = sg(o.f(o.at));
  }
  function sum(c) {
    const host = $("#fe-sum"), lo = -14, hi = 8, total = c.base + c.size + c.elec, P = Sg(total);
    const F = frame(host, { h: 190, x: [lo, hi], y: [0, 1], xt: [-12, -8, -4, 0, 4, 8], ml: host.clientWidth > 520 ? 104 : 74, mr: 12, mt: 6, mb: 38, xlab: "log-odds: the three parts added up", label: "The three parts added on the log-odds scale and turned into a probability" });
    const X = (v) => F.sx(clamp(v, lo, hi)), rowsY = [18, 38, 58], names = ["base rate", "+ size", "+ electronics"], cls = ["base", "size", "elec"], vals = [c.base, c.size, c.elec];
    S("line", { class: "zero", x1: F.sx(0), x2: F.sx(0), y1: 6, y2: F.h - F.m.b }, F.s);
    let run = 0;
    vals.forEach((v, i) => {
      const a = run, b = run + v; run = b;
      const g = S("g", { opacity: rule && i === 2 ? 0.25 : 1, "data-part": cls[i] }, F.s);
      S("text", { x: F.m.l - 8, y: rowsY[i] + 4, "text-anchor": "end" }, g).textContent = names[i];
      S("rect", { class: "seg " + cls[i], x: Math.min(X(a), X(b)), y: rowsY[i] - 6, width: Math.max(2, Math.abs(X(b) - X(a))), height: 12, rx: 3 }, g);
      S("text", { class: "s halo", x: X(b) + (v >= 0 ? 6 : -6), y: rowsY[i] + 4, "text-anchor": v >= 0 ? "start" : "end" }, g).textContent = sg(v);
      if (i < 2) S("line", { class: "grid", x1: X(b), x2: X(b), y1: rowsY[i] + 6, y2: rowsY[i + 1] - 6 }, F.s);
    });
    const y0 = 86, y1 = F.h - F.m.b - 4, PY = (p) => y1 - p * (y1 - y0), pts = [];
    for (let i = 0; i <= 110; i++) { const x = lo + (i / 110) * (hi - lo); pts.push([F.sx(x), PY(Sg(x))]); }
    S("text", { x: F.m.l - 8, y: y0 + 4, "text-anchor": "end" }, F.s).textContent = "active: 100 %";
    S("text", { x: F.m.l - 8, y: y1 + 3, "text-anchor": "end" }, F.s).textContent = "0 %";
    S("line", { class: "grid", x1: F.m.l, x2: F.w - F.m.r, y1: y0, y2: y0 }, F.s);
    S("path", { class: "ln", d: path(pts) }, F.s);
    S("line", { x1: X(total), x2: X(total), y1: rowsY[2] + 8, y2: PY(P), stroke: "var(--ink)", "stroke-width": 1 }, F.s);
    S("circle", { cx: X(total), cy: PY(P), r: 6, fill: "var(--ink)", stroke: "var(--panel)", "stroke-width": 2 }, F.s);
    if (total < lo) S("text", { class: "s", x: F.m.l + 4, y: rowsY[2] + 22 }, F.s).textContent = `total ${f1(total)}, off the scale`;
    $("#fe-p").textContent = P < 0.005 ? "<1 %" : P > 0.995 ? ">99 %" : pct(P);
  }
  function draw() {
    const c = calc(), R = E.rx[rx];
    line(c);
    [...$("#fe-rx").children].forEach((b, i) => { b.setAttribute("aria-pressed", String(i === rx && !rule)); b.disabled = rule; });
    $(".part.base").classList.toggle("off", false); $(".part.elec").classList.toggle("off", rule);
    $("#fe-vout").textContent = f1(c.v) + " %"; $("#fe-vmout").textContent = f3(c.vm);
    mini($("#fe-csize"), { x: [21, 57.5], y: [0, 12], yt: [0, 6, 12], xt: [25, 30, 35, 40, 50], f: (x) => c.w * Wf(x), at: c.v, cls: "r", band: true, rug: E.vbur, label: "What ligand size adds to the log-odds" });
    mini($("#fe-celec"), { x: E.vminRange, y: [-13, 1], yt: [-12, -6, 0], xt: [-0.08, -0.06, -0.04, -0.02], f: rule ? () => 0 : elecf, at: c.vm, cls: "b", label: "What the electronic term adds to the log-odds", xfmt: (v) => minus(v.toFixed(2)) });
    sum(c);
    const pv = (k) => { const p = E.parts[k]; return `<span class="pillv ${p.verdict === "transfers" ? "yes" : ""}">${p.verdict}</span> ${sci(p.c)}`; };
    $("#fe-vbase").innerHTML = rule ? "one level for every substrate pair" : pv("pair");
    $("#fe-vsize").innerHTML = pv("sterics"); $("#fe-velec").innerHTML = rule ? "not in the rule" : pv("electronics");
    $("#fe-cap").textContent = rule
      ? "The rule keeps the window and one base rate for every substrate pair. Fitted on the 90 ligands and scored on the 23 later ones, it kept a skill of +0.26 where the full equation fell to −0.20."
      : `${cap(R.full)}. Under each part is its verdict with every ligand hidden in turn, and the skill it adds. The bars add the three parts on the log-odds scale, and the curve below turns the total into a probability.` +
        (obs && obs.obs[rx] != null ? ` ${obs.label} was run in this reaction in 2024 and gave a yield of ${obs.obs[rx]} %, ${obs.obs[rx] >= 10 ? "active" : "inactive"}.` : "");
    press2();
  }
  const press2 = () => { $("#fe-full").setAttribute("aria-pressed", String(!rule)); $("#fe-rule").setAttribute("aria-pressed", String(rule)); };
  E.rx.forEach((R, i) => {
    const b = H("button", "", null, $("#fe-rx")); b.type = "button";
    H("span", "", R.chip, b); H("span", "", f2(E.intercept + R.flag), b);
    b.addEventListener("click", () => { rx = i; draw(); });
  });
  const presets = [...E.presets.map((p) => ({ label: p[0], v: p[1], vm: p[2], obs: p[3], tip: `A 2024 ligand: buried volume ${p[1]} %, V_min ${minus(p[2])}` })),
    { label: "a bulky ligand", v: 40, vm: -0.055 }, { label: "a very small one", v: 22, vm: -0.055 }];
  presets.forEach((p) => {
    const b = H("button", "pill sm", p.label, $("#fe-presets")); b.type = "button"; if (p.tip) tipOn(b, p.tip);
    b.addEventListener("click", () => { vIn.value = p.v; vmIn.value = p.vm; obs = p.obs ? p : null; draw(); });
  });
  vIn.addEventListener("input", () => { obs = null; draw(); }); vmIn.addEventListener("input", () => { obs = null; draw(); });
  $("#fe-full").addEventListener("click", () => { rule = false; draw(); }); $("#fe-rule").addEventListener("click", () => { rule = true; draw(); });
  for (const p of $$("#f-eq .part")) {
    p.addEventListener("pointerenter", () => { p.classList.add("on"); const g = $(`#fe-line .g.${p.dataset.part}`); if (g) g.classList.add("on"); });
    p.addEventListener("pointerleave", () => { p.classList.remove("on"); for (const g of $$("#fe-line .g")) g.classList.remove("on"); });
  }
  $("#fe-text").textContent = E.text;
  ACT.eq = (a) => { rule = a === "rule"; if (a === "full") { vIn.value = 28; vmIn.value = -0.055; } draw(); reveal("#f-eq"); };
  redraws.push(draw); draw();
})();

// ================= fig 06: the ledger
(function () {
  const Lg = DATA.ledger, keys = Object.keys(Lg), mx = $("#fl-mx"), det = $("#fl-det");
  const short = { transfers: "transfers", "does not transfer": "does not transfer", undetermined: "undetermined", "not established": "not established", "helps only under the shift": "helps here only" };
  let k = 2, c = 0;
  const X = (v) => 4 + ((clamp(v, -1, 1) + 1) / 2) * 192;
  function draw() {
    const T = Lg[keys[k]], cols = T.shifts;
    mx.textContent = ""; mx.style.gridTemplateColumns = `minmax(96px, 1.25fr) repeat(${cols.length}, minmax(58px, 1fr))`;
    H("span", "hd", "descriptors of ↓ when hidden →", mx);
    cols.forEach((sh, j) => {
      const b = H("button", "col", sh.unit, mx); b.type = "button"; b.setAttribute("aria-pressed", String(j === c));
      H("small", "", `${sh.n} in the table`, b); b.addEventListener("click", () => { c = j; draw(); });
    });
    for (const bk of T.blocks) {
      H("span", "rl", bk, mx);
      cols.forEach((sh, j) => {
        const v = sh.cells[bk], t = clamp(v[0] / 0.5, -1, 1), p = Math.round(Math.abs(t) * 100), own = sh.own.includes(bk);
        const d = H("div", "cell" + (own ? " own" : "") + (p > 58 ? " w" : ""), sg(v[0]), mx);
        d.style.background = `color-mix(in srgb, var(${t < 0 ? "--red" : "--blue"}) ${p}%, var(--tile))`;
        H("small", "", short[v[3]] || v[3], d).style.textAlign = "center";
        tipOn(d, `${cap(bk)} descriptors with the ${sh.unit} hidden add ${sci(v)} of skill: ${v[3]}.${own ? " These are the hidden component's own descriptors." : ""}`);
        d.addEventListener("click", () => { c = j; draw(); });
      });
    }
    const sh = cols[c];
    det.textContent = "";
    H("h4", "", `${cap(sh.unit)} hidden: ${sh.n} ${sh.units} in the table`, det);
    H("div", "ctl", null, det).innerHTML = '<span class="lab">skill of three models, shuffled then hidden</span>';
    for (const m of ["equation", "curves", "gradient boosting"]) {
      const v = sh.models[m], row = H("div", "trk", null, det);
      H("span", "", cap(m), row);
      const s = S("svg", { viewBox: "0 0 200 20", preserveAspectRatio: "none", "aria-hidden": "true" }, H("span", "", null, row));
      S("line", { class: "z", x1: X(0), x2: X(0), y1: 2, y2: 18 }, s);
      S("line", { class: "lk", x1: X(v.ref[0]), x2: X(v.new[0]), y1: 10, y2: 10 }, s);
      S("line", { class: "wh", x1: X(v.new[1]), x2: X(v.new[2]), y1: 10, y2: 10 }, s);
      S("ellipse", { class: "r0", cx: X(v.ref[0]), cy: 10, rx: 3.2, ry: 4.6 }, s);
      if (v.new[0] < -1) S("path", { d: "M0,10 L8,4.5 L8,15.5 z", fill: "var(--red)" }, s);
      else S("ellipse", { class: "r1" + (v.new[0] < 0.05 ? " neg" : ""), cx: X(v.new[0]), cy: 10, rx: 3.2, ry: 4.6 }, s);
      H("span", "num", `${f2(v.ref[0])} → ${f2(v.new[0])}`, row);
    }
    H("div", "legend", null, det).innerHTML = '<span class="key"><i class="sw" style="border-radius:50%"></i>shuffled</span><span class="key"><i class="sw i" style="border-radius:50%"></i>hidden, with its interval</span><span class="key">scale −1 to 1</span>';
    const own = sh.own.map((b) => sh.cells[b]);
    const note = sh.note.replace("{c0}", sci(own[0])).replace("{c1}", own[1] ? sci(own[1]) : "").replace("{chosen}", ci(sh.chosen)).replace("{tuned}", ci(sh.tuned));
    H("p", "", note, det);
    H("p", "", `Share of the shuffled score that came from recognizing ${sh.units}: ${f2(sh.memorized[0])}.`, det);
    const dd = H("details", "", null, det); H("summary", "", `the equation chosen with the ${sh.unit} hidden (skill ${ci(sh.chosen)})`, dd); H("pre", "", sh.equation, dd);
    press($("#fl-pills"), k);
  }
  window.showLedger = (key, shift) => { k = keys.indexOf(key); c = Math.max(0, Lg[key].shifts.findIndex((s) => s.name === shift)); draw(); $("#f-ledger").scrollIntoView({ behavior: "smooth", block: "start" }); };
  pills($("#fl-pills"), keys.map((q) => ({ label: Lg[q].label })), k, (i) => { k = i; c = 0; draw(); });
  ACT.ledger = (a) => { k = keys.indexOf(a); c = 0; draw(); reveal("#f-ledger"); };
  draw();
})();

// ================= fig 07: one rule that held
(function () {
  const P = DATA.phos, W = P.window, host = $("#fw-chart"), steps = $$("#f-window .steps button");
  let step = 1, rx = 0;
  const inside = (v) => v >= W[0] && v <= W[1];
  function tile(l, v, s) { const d = H("div", "", null, $("#fw-stat")); H("div", "l", l, d); H("div", "v", v, d); if (s) H("div", "s", s, d); }
  function draw() {
    const R = P.reactions[rx], line = step === 3 ? 10 : R.band;
    steps.forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.step === step)));
    [...$("#fw-pills").children].forEach((b, j) => { b.setAttribute("aria-pressed", String(j === rx)); b.disabled = step === 3 && !P.reactions[j].new.length; });
    const F = frame(host, { h: 360, x: [20, 58], y: [0, 100], xt: [20, 25, 30, 35, 40, 45, 50, 55], yt: [0, 20, 40, 60, 80, 100], xlab: "minimum buried volume of the ligand (%)", ylab: "yield (%)", label: "Yield against minimum buried volume, " + R.full });
    if (step >= 2) {
      S("rect", { class: "band", x: F.sx(W[0]), y: F.m.t, width: F.sx(W[1]) - F.sx(W[0]), height: F.h - F.m.b - F.m.t }, F.s);
      for (const e of W) S("line", { class: "bedge", x1: F.sx(e), x2: F.sx(e), y1: F.m.t, y2: F.h - F.m.b }, F.s);
      S("text", { class: "s", x: (F.sx(W[0]) + F.sx(W[1])) / 2, y: F.m.t - 7, "text-anchor": "middle" }, F.s).textContent = "25.1 to 31.4 %";
    }
    S("line", { class: "zero", x1: F.m.l, x2: F.w - F.m.r, y1: F.sy(line), y2: F.sy(line) }, F.s);
    S("text", { class: "halo", x: F.w - F.m.r - 4, y: F.sy(line) - 6, "text-anchor": "end" }, F.s).textContent = "active above this line";
    for (const [v, y, a] of R.pts) dot(F, v, y, step === 3 ? "f" : a ? "a" : "i", step === 3 ? null : `Buried volume ${v} %, yield ${y} %`);
    if (step === 3) for (const [v, y, name] of R.new) dot(F, v, Math.min(y, 100), "n", `${name}: buried volume ${v} %, yield ${y} %`);
    const Lg = $("#fw-legend"); Lg.textContent = "";
    const key = (cls, t, round) => { const q = H("span", "key", null, Lg), i = H("i", "sw " + cls, null, q); if (round) i.style.borderRadius = "50%"; q.appendChild(document.createTextNode(t)); };
    if (step < 3) { key("i", "active in the 2021 table", 1); key("", "inactive", 1); } else { key("r", "ligand from the 2024 paper", 1); key("", "the 2021 table, for reference", 1); }
    if (step >= 2) key("band", "the window");
    $("#fw-stat").textContent = "";
    const count = (pts, test, act) => { const p = pts.filter(test); return [p.filter(act).length, p.length]; };
    if (step === 1) { const [a, n] = count(R.pts, () => true, (p) => p[2]); tile("Ligands in this reaction", String(n)); tile("Active", `${a} of ${n}`, pct(a / n)); }
    else {
      const pts = step === 2 ? R.pts : R.new, act = step === 2 ? (p) => p[2] : (p) => p[1] >= 10;
      const [a, n] = count(pts, (p) => inside(p[0]), act), [b, o] = count(pts, (p) => !inside(p[0]), act), who = step === 3 ? "New ligands, " : "";
      tile(who ? who + "inside the window" : "Inside the window", `${a} of ${n} active`, pct(a / n));
      tile(who ? who + "outside it" : "Outside it", `${b} of ${o} active`, pct(b / o));
      if (step === 3) tile("Both reactions together", "74 % against 17 %", "p = 0.005");
    }
    const st = DATA.eq.parts.sterics.c;
    $("#fw-cap").textContent = {
      1: `Each dot is one phosphine in this reaction (${R.full}). Small ligands are on the left, bulky ones on the right. A reaction counts as active above the line, a quarter of the best yield for this substrate pair.`,
      2: `The equation puts the active ligands in the shaded window. The 2021 paper drew one cut near 32 %. The equation also finds a lower edge, below which the smallest ligands fail. With each ligand hidden in turn the size descriptors still add ${sci(st)} of skill: the verdict is transfers.`,
      3: "In 2024 the same laboratories ran 28 more phosphines in two of the five reactions, 23 of them new. The window was fixed before these yields were opened. Active here means a yield of at least 10 %, as the prediction was written." +
        ` Only ${R.new.filter((p) => p[0] < W[0]).length} of the new ligands are smaller than the window and ${R.new.filter((p) => p[0] > W[1]).length} are bulkier, so its lower edge is barely tested.`,
    }[step];
  }
  pills($("#fw-pills"), P.reactions.map((r) => ({ label: r.chip + (r.roman ? " *" : "") })), 0, (i) => { rx = i; draw(); });
  steps.forEach((b) => b.addEventListener("click", () => { step = +b.dataset.step; if (step === 3 && !P.reactions[rx].new.length) rx = 0; draw(); }));
  H("p", "cap", "* The two reactions run again in 2024.", $("#f-window")).style.marginTop = "4px";
  ACT.window = (a) => { step = +a; if (step === 3 && !P.reactions[rx].new.length) rx = 0; draw(); reveal("#f-window"); };
  redraws.push(draw); draw();
})();

// ---- the chemistry behind fig 07, drawn: the reaction, and what buried volume measures
(function () {
  const hex = (s, cx, cy, r) => { const p = []; for (let i = 0; i < 6; i++) p.push([cx + r * Math.cos((i * Math.PI) / 3), cy + r * Math.sin((i * Math.PI) / 3)]); S("path", { class: "bond", d: path(p) + "Z" }, s); S("circle", { class: "bond", cx, cy, r: r * 0.58 }, s); };
  const bond = (s, x1, x2, y) => S("line", { class: "bond", x1, x2, y1: y, y2: y }, s);
  const txt = (s, x, y, t, anchor, cls) => { const e = S("text", { x, y, "text-anchor": anchor || "start", class: cls || "" }, s); e.textContent = t; return e; };
  const a = S("svg", { viewBox: "0 0 410 86", role: "img", "aria-label": "Reaction scheme: an aryl chloride and an aryl boronic acid give a biaryl, with nickel and a phosphine ligand" }, $("#fw-rxn"));
  const y = 40, r = 17;
  hex(a, 56, y, r); bond(a, 39, 31, y); txt(a, 28, y + 4.5, "R¹", "end"); bond(a, 73, 81, y); txt(a, 84, y + 4.5, "Cl");
  txt(a, 112, y + 5, "+", "middle");
  hex(a, 190, y, r); bond(a, 173, 165, y); txt(a, 162, y + 4.5, "(HO)₂B", "end"); bond(a, 207, 215, y); txt(a, 218, y + 4.5, "R²");
  S("path", { class: "bond", d: "M242,40 H274 M268,35.5 L274,40 L268,44.5" }, a); txt(a, 257, 30, "Ni, L", "middle");
  hex(a, 318, y, r); hex(a, 360, y, r); bond(a, 335, 343, y); bond(a, 301, 293, y); txt(a, 290, y + 4.5, "R¹", "end"); bond(a, 377, 385, y); txt(a, 388, y + 4.5, "R²");
  txt(a, 205, 80, "five pairs of R¹ and R² in the table", "middle", "q");
  const b = S("svg", { viewBox: "0 0 410 112", role: "img", "aria-label": "Sketch: the share of a sphere around nickel that one ligand fills, for small, medium and bulky ligands" }, $("#fw-vbur"));
  const sector = (cx, cy, rr, c, frac, op) => { const h = Math.PI * frac, p = (t) => `${(cx + rr * Math.cos(t)).toFixed(1)},${(cy + rr * Math.sin(t)).toFixed(1)}`;
    S("path", { class: "lig", d: `M${cx},${cy} L${p(c - h)} A${rr},${rr} 0 ${frac > 0.5 ? 1 : 0} 1 ${p(c + h)} Z`, opacity: op }, b); };
  [[68, 0.22, 2, 0.28, "below 25 %", "inactive here too"], [205, 0.28, 2, 0.9, "25 to 31 %", "two bind: active"], [342, 0.4, 1, 0.28, "above 31 %", "one binds: inactive"]].forEach(([cx, f, n, op, t1, t2]) => {
    S("circle", { class: "sph", cx, cy: 40, r: 32 }, b);
    sector(cx, 40, 32, Math.PI, f, op); if (n === 2) sector(cx, 40, 32, 0, f, op);
    S("circle", { cx, cy: 40, r: 3.4, fill: "var(--red)", stroke: "var(--panel)", "stroke-width": 1.5 }, b);
    txt(b, cx, 90, t1, "middle").setAttribute("font-weight", 600); txt(b, cx, 106, t2, "middle", "q");
  });
})();
(function () {
  const links = $$(".bar nav a"), secs = links.map((l) => $(l.getAttribute("href"))); let cur = -2;
  function upd() { let k = -1; secs.forEach((s, i) => { if (s.getBoundingClientRect().top < 160) k = i; }); if (k !== cur) { cur = k; links.forEach((l, i) => l.classList.toggle("on", i === k)); } }
  window.addEventListener("scroll", upd, { passive: true }); upd();
})();

// ================= fig 08: was the table big enough?
(function () {
  const T = DATA.floors, host = $("#fz-chart"), slider = $("#fz-n"), out = $("#fz-nout"), SH = [0.2, 0.35, 0.5, 0.7, 0.9];
  let t = 0, sh = 1, shape = "peak", real = false;
  const erf = (x) => { const s = x < 0 ? -1 : 1; x = Math.abs(x); const k = 1 / (1 + 0.3275911 * x); return s * (1 - (((((1.061405429 * k - 1.453152027) * k) + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k * Math.exp(-x * x)); };
  const phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
  const rate = (d, n, q, s) => phi(d.law[s][0] + d.law[s][1] * Math.sqrt(Math.max(n - 2, 1) * q / (1 - q)));
  window.__rate = (ti, n, q, s) => rate(T[ti], n, q, s);
  const needed = (d, q, s, last) => { for (let n = 4; n <= last; n++) if (rate(d, n, q, s) >= d.level) return n; return null; };
  function draw() {
    const d = T[t], last = Math.floor(d.horizon * d.n);
    if (real && !d.real) real = false;
    const q = real ? d.real.share : SH[sh];
    slider.max = last; if (+slider.value > last) slider.value = d.n;
    const n = +slider.value; out.textContent = n;
    $("#fz-nlab").textContent = cap(d.units);
    $("#fz-trend").setAttribute("aria-pressed", String(shape === "trend")); $("#fz-peak").setAttribute("aria-pressed", String(shape === "peak"));
    const facts = $("#fz-facts"); facts.textContent = "";
    const fact = (b, s) => { const x = H("div", "", null, facts); H("b", "", b, x); x.appendChild(document.createTextNode(s)); };
    fact(`${d.n} ${d.units}`, "in the table");
    fact(sci(d.ceiling), `what knowing the ${d.unit} adds on shuffled reactions. Above zero: the ${d.units} differ.`);
    const fl = d.floor[shape];
    fact(fl == null ? "none strong enough" : pct(fl), fl == null ? `No planted ${shape} was found often enough with ${d.n} ${d.units}.` : `the weakest ${shape} these ${d.units} can establish: it must explain this share of their differences.`);
    const st = last <= 60 ? 10 : last <= 120 ? 20 : 50, xt = []; for (let v = st; v <= last; v += st) xt.push(v);
    const F = frame(host, { h: 320, x: [4, last], y: [0, 1], xt, yt: [0, 0.2, 0.4, 0.6, 0.8, 1], yfmt: (v) => Math.round(v * 100), xlab: `number of ${d.units}`, ylab: "found in this share of attempts (%)", label: "Chance that an effect is found, against the number of molecules" });
    S("line", { class: "zero", x1: F.m.l, x2: F.w - F.m.r, y1: F.sy(d.level), y2: F.sy(d.level) }, F.s);
    S("text", { class: "halo", x: F.w - F.m.r - 4, y: F.sy(d.level) - 6, "text-anchor": "end" }, F.s).textContent = "counts as established: 80 %";
    S("line", { class: "grid", x1: F.sx(d.n), x2: F.sx(d.n), y1: F.m.t, y2: F.h - F.m.b }, F.s);
    S("text", { x: F.sx(d.n) + 4, y: F.h - F.m.b - 6 }, F.s).textContent = `in the table: ${d.n}`;
    const pts = []; for (let i = 0; i <= 120; i++) { const v = 4 + (i * (last - 4)) / 120; pts.push([F.sx(v), F.sy(rate(d, v, q, shape))]); }
    S("path", { class: "ln", d: path(pts) }, F.s);
    if (real) for (const [u, r] of d.real.rows) dot(F, u, r, "n", `${u} ligands: the real descriptor was admitted in ${pct(r)} of draws`);
    else for (const [s, u, share, det] of d.power) if (s === shape && share === q) dot(F, u, det, "a", `${u} ${d.units}: found in ${pct(det)} of plantings`);
    const r = rate(d, n, q, shape);
    S("line", { x1: F.sx(n), x2: F.sx(n), y1: F.sy(r), y2: F.h - F.m.b, stroke: "var(--ink)", "stroke-width": 1 }, F.s);
    S("circle", { cx: F.sx(n), cy: F.sy(r), r: 6, fill: "var(--panel)", stroke: "var(--ink)", "stroke-width": 2.5 }, F.s);
    const leftOK = F.sx(n) > F.m.l + 54;
    S("text", { class: "s halo", x: F.sx(n) + (leftOK ? -11 : 11), y: leftOK ? Math.max(F.sy(r) - 9, F.m.t + 6) : F.sy(r) + 18, "text-anchor": leftOK ? "end" : "start" }, F.s).textContent = pct(r);
    const Lg = $("#fz-legend"); Lg.textContent = "";
    const key = (c, s, round) => { const k = H("span", "key", null, Lg), i = H("i", "sw " + c, null, k); if (round) i.style.borderRadius = "50%"; k.appendChild(document.createTextNode(s)); };
    key("ln i", "fitted law"); key(real ? "r" : "i", real ? "the real buried-volume descriptor, in draws of that many ligands" : "measured with planted properties", 1);
    const need = needed(d, q, shape, last), what = real ? "The real window, which explains a third of the differences between ligands" : `A ${shape === "trend" ? "steady trend" : "peak"} that explains ${pct(q)} of the differences between ${d.units}`;
    $("#fz-says").textContent = `${what}: with ${n} ${d.units} the law puts the chance of finding it at ${pct(r)}. ` +
      (need == null ? `Reaching 80 % would take more than ${last} ${d.units}, beyond where the law is trusted.` : `Reaching 80 % takes about ${need} ${d.units}.`) +
      (real ? " The real descriptor was found sooner than the law for a planted peak says." : "");
    press($("#fz-tables"), t);
    [...$("#fz-shares").children].forEach((b, j) => { b.setAttribute("aria-pressed", String(real ? j === SH.length : j === sh)); if (j === SH.length) b.hidden = !d.real; });
  }
  pills($("#fz-tables"), T.map((d) => ({ label: `${d.label} · ${d.n} ${d.units}` })), 0, (i) => { t = i; real = false; slider.value = T[i].n; draw(); });
  pills($("#fz-shares"), SH.map((q) => ({ label: pct(q) })).concat([{ label: "the real window (33 %)" }]), 1, (i) => { if (i === SH.length) { real = true; shape = "peak"; } else { real = false; sh = i; } draw(); });
  $("#fz-trend").addEventListener("click", () => { shape = "trend"; real = false; draw(); });
  $("#fz-peak").addEventListener("click", () => { shape = "peak"; draw(); });
  slider.addEventListener("input", draw);
  ACT.size = (a) => { t = +a; real = false; shape = "trend"; sh = 2; slider.value = T[t].n; draw(); reveal("#fz-facts"); };
  redraws.push(draw); draw();
})();

// ================= fig 09: eleven predictions
(function () {
  const board = $("#fp-board"), card = $("#fp-card"), Hh = DATA.h11, order = Object.keys(Hh), SC = DATA.score;
  let cur = 9, rx = 1;
  function pd(host, capEl) {
    const d = Hh[order[rx]];
    const F = frame(host, { h: 310, x: [20, 60], y: [0, 100], xt: [20, 25, 30, 35, 40, 45, 50, 55, 60], yt: [0, 20, 40, 60, 80, 100], xlab: "minimum buried volume of the ligand (%)", ylab: "yield (%)", label: "Palladium reaction " + order[rx] });
    S("line", { class: "zero", x1: F.m.l, x2: F.w - F.m.r, y1: F.sy(10), y2: F.sy(10) }, F.s);
    if (d.cut != null) { S("line", { class: "bedge", x1: F.sx(d.cut), x2: F.sx(d.cut), y1: F.m.t, y2: F.h - F.m.b }, F.s); S("text", { class: "s halo", x: F.sx(d.cut) + 6, y: F.m.t + 4 }, F.s).textContent = `cut at ${d.cut} %`; }
    for (const [v, y, name] of d.pts) dot(F, Math.min(v, 60), Math.min(y, 100), y >= 10 ? "a" : "i", `${name}: buried volume ${v} %, yield ${y} %`);
    capEl.textContent = d.cut == null ? `Reaction ${order[rx]}, a ${d.kind}: ${d.active} active and ${d.inactive} inactive ligands. Too few on one side to test a cut.`
      : `Reaction ${order[rx]}, a ${d.kind}, ${d.active + d.inactive} ligands. Calling the ligands above ${d.cut} % active has a balanced accuracy of ${d.accuracy.toFixed(2)}. The prediction asked for more than 0.65.`;
  }
  function draw() {
    [...board.children].forEach((b, j) => b.setAttribute("aria-pressed", String(j === cur)));
    const s = SC[cur]; card.textContent = "";
    H("h4", "", `${s.id}: ${s.short}. ${cap(s.verdict)}.`, card);
    const dl = H("dl", "", null, card), add = (k, v) => { if (!v) return; H("dt", "", k, dl); H("dd", "", v.replace("the third step of the phosphine figure above", "the third step of fig. 11"), dl); };
    add("Predicted", s.predicted); add("Found", s.found); add("Afterward", s.after);
    if (s.id === "H11") {
      const c = H("div", "ctl", null, card); H("span", "lab", "palladium reaction", c);
      const g = H("span", "", null, c); g.style.display = "contents";
      pills(g, order.map((k) => ({ label: k + (Hh[k].cut == null ? "" : ": " + Hh[k].accuracy.toFixed(2)) })), rx, (i) => { rx = i; draw(); });
      const L = H("div", "legend", null, card);
      for (const [c2, t2] of [["i", "active (yield of 10 % or more)"], ["", "inactive"]]) { const k = H("span", "key", null, L); H("i", "sw " + c2, null, k).style.borderRadius = "50%"; k.appendChild(document.createTextNode(t2)); }
      pd(H("div", "chart", null, card), H("p", "cap", "", card));
    }
  }
  SC.forEach((s, i) => { const b = H("button", "sq " + s.verdict, null, board); b.type = "button"; H("span", "", s.id, b); H("small", "", s.verdict, b); tipOn(b, s.short); b.addEventListener("click", () => { cur = i; draw(); }); });
  redraws.push(() => { if (SC[cur].id === "H11") draw(); });
  draw();
})();

// ================= fig 10: every table, and what was done with it
(function () {
  const k = "k", x = "x", q = "q";  // holds or recovered, fails, measured only
  const rows = [
    ["Pd C-N coupling", "Ahneman 2018", [[k, "KAN_Chemistry_Yield_Prediction and KAN_Buchwald_DFT_Descriptors: the curves, with 2D and with DFT descriptors"]], [[x, "KAN_Transfer_Ledger: aryl halide and ligand descriptors do not transfer"]], [[q, "KAN_Transfer_Planning: 15 aryl halides could show a trend explaining 59 %; 22 additives, 64 %"]], []],
    ["Thioetherification", "Zwick 2025", [[k, "KAN_vs_MLR_Sigman_Descriptors: two of the paper's three decision rules come back in their own units (39.3 ppm against 38.1; 1.836 Å against 1.83)"]], [], [], []],
    ["Ni Suzuki, phosphines", "Newman-Stonebraker 2021", [[k, "KAN_Ligand_Reactivity_Cliff: the window, in 5 of 5 refits"]], [[k, "KAN_Transfer_Ledger: the size descriptors transfer to a hidden ligand (+0.16)"]], [[q, "KAN_Transfer_Planning: 90 ligands can establish an effect explaining 31 %"]], []],
    ["Pd direct arylation", "Shields 2021", [[k, "KAN_Direct_Arylation_Conditions: temperature follows a rate law; the ligand curves are lookups"]], [[x, "KAN_Transfer_Ledger: ligand descriptors hurt on a hidden ligand (−6.3)"]], [[q, "KAN_Transfer_Planning: 12 ligands could only show an effect explaining 81 %"]], []],
    ["Deoxyfluorination", "Nielsen 2018", [[k, "KAN_Deoxyfluorination: the chemistry sits in structural flags, not in a curve"]], [[x, "KAN_Transfer_Ledger: alcohol descriptors hurt on a hidden alcohol (−0.73)"]], [[q, "KAN_Transfer_Planning: 37 alcohols could show an effect explaining 44 %, and none appeared"]], []],
    ["Synthetic benchmark", "answers planted", [[k, "KAN_Known_Truth_Benchmark: every planted term recovered, the unrelated descriptor left out"]], [[k, "KAN_Transfer_Ledger: nothing to memorize, so every model keeps its skill"]], [], []],
    ["House prices", "control, not chemistry", [], [[k, "KAN_Transfer_Ledger: location transfers to a hidden region"]], [[q, "KAN_Transfer_Planning: skill on a new region is established"]], []],
    ["Ni, Pd, Cu C-N couplings", "Cernak, Open Reaction Database", [], [], [[q, "KAN_Prospective_Followup: knowing the ligand adds +0.001 for Ni (nothing to explain) and +0.07 for Pd"]],
      [[x, "H1 failed"], [x, "H2 failed"], [x, "H3 failed"], [k, "H4 held"], [k, "H5 held"], [k, "H6 held"]], true],
    ["C-H arylation, 24 ligands", "outside table", [], [], [], [[k, "H7 held: 24 ligands are too few for an effect of the window's strength"]]],
    ["Eight more alcohols", "outside table", [], [], [], [[x, "H8 failed, by 0.01 of skill on six alcohols"]]],
    ["Ni borylation", "outside table", [], [], [], [[k, "H9 held, weakly: 0.94 active inside the window against 0.88 outside"]]],
    ["2024 phosphines, Pd reactions", "LeSueur 2024", [], [], [], [[k, "H10 held: 74 % active inside the window against 17 % outside"], [k, "H11 held: for Pd the active ligands are on the bulky side in 4 of 6 reactions"]]],
  ];
  // December 2026: the field's models on five tables, the second ligand table, the predictions registered for a plate
  const TAGS = { "Pd C-N coupling": "Buchwald-Hartwig amination, DFT descriptors", "Ni Suzuki, phosphines": "Phosphine ligation-state cliff", "Pd direct arylation": "Direct arylation with reaction conditions",
    "Deoxyfluorination": "Alcohol deoxyfluorination", "Synthetic benchmark": "Calibration" };
  const FIELD = ["threshold analysis", "linear model", "random forest", "EBM, additive", "EBM, with pairs", "SISSO"];
  const fieldTiles = (per, book) => Object.entries(per || {}).map(([shift, set]) => {
    const eq = set.rows.find((r) => r.verdict === "focal"), best = set.rows.filter((r) => FIELD.includes(r.name)).sort((u, v) => v.skill[0] - u.skill[0])[0];
    if (!eq || !best) return null;
    const says = best.verdict === "worse" ? "better than the equation" : best.verdict === "better" ? "worse than the equation" : "not told apart from the equation";
    return [q, `${book}, ${shift}: the best of the field's models is the ${best.name.replace(", ", " ")} at ${f2(best.skill[0])}, ${says} (${f2(eq.skill[0])})`];
  }).filter(Boolean);
  for (const r of rows) r.splice(4, 0, fieldTiles(NEW.rungs[TAGS[r[0]]], "KAN_Field_Baselines"));
  const phos = rows.find((r) => r[0] === "Ni Suzuki, phosphines");
  phos[6] = ["H16", "H17", "H18"].map((h) => [q, `${h}: registered for a plate of ${NEW.bench.cand.length} small phosphines that has not been run`]);
  if (NEW.second) {
    const Z = NEW.second, i = rows.findIndex((r) => r[0] === "House prices");
    const bv = Z.block_verdicts.ligand["new ligand"], eq = Z.rungs["new ligand"].rows.find((r) => r.verdict === "focal");
    rows.splice(i, 0, ["Rh hydrogenation, " + Z.ligands + " ligands", "Kalikadien 2024", [],
      [[bv === "transfers" ? k : bv === "does not transfer" ? x : q, `KAN_Hydrogenation_Ligands: for a hidden ligand the ligand descriptors are judged "${bv}"; the equation scores ${f2(eq.skill[0])}`]],
      fieldTiles(Z.rungs, "KAN_Hydrogenation_Ligands"),
      [[q, `KAN_Hydrogenation_Ligands: knowing the ligand adds ${sg(Z.ceiling.adds[0])} on ligands already seen (${Z.ceiling.state})`]],
      Z.predictions.map((h) => [h.verdict === "held" ? k : h.verdict === "failed" ? x : q, `${h.id} ${h.verdict}: ${h.short}`])]);
  }
  const body = $("#fmap-body");
  for (const [name, src, a, b, e, c, d, gap] of rows) {
    const tr = H("tr", gap ? "gap" : "", null, body), n = H("td", "n", name, tr); H("small", "", src, n);
    for (const col of [a, b, e, c, d]) { const td = H("td", "", null, tr), w = H("span", "cells", null, td); for (const [cls, text] of col) tipOn(H("i", cls, null, w), text); }
  }
})();
