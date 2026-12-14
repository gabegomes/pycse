// Dump every text the page can show: the static text, then the text of each figure after each control is used.
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const src = process.argv[2], out = process.argv[3];
  const tmp = src.replace('.html', '.test.html');
  const head = '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0;font:14px system-ui}[hidden]{display:none!important}</style></head><body>';
  fs.writeFileSync(tmp, head + fs.readFileSync(src, 'utf8') + '</body></html>');
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 900 } });
  const errs = [];
  p.on('pageerror', (e) => errs.push(String(e).slice(0, 300)));
  await p.goto('file://' + tmp);
  await p.waitForTimeout(2500);
  await p.evaluate(() => document.querySelectorAll('details').forEach((d) => (d.open = true)));
  const base = await p.evaluate(() => document.body.innerText);
  const seen = new Set(base.split('\n').map((s) => s.trim()).filter(Boolean));
  let extra = '';
  const figs = await p.evaluate(() => [...document.querySelectorAll('figure[id], #sum')].map((f) => f.id));
  for (const id of figs) {
    const n = await p.evaluate((id) => document.querySelectorAll('#' + id + ' button, #' + id + ' .pill, #' + id + ' [role=button], #' + id + ' input[type=range], #' + id + ' select').length, id);
    const add = async (label) => {
      const t = await p.evaluate((id) => {
        const f = document.getElementById(id);
        const tips = [...f.querySelectorAll('[title],[aria-label],[data-tip]')].map((e) => e.getAttribute('title') || e.getAttribute('data-tip') || e.getAttribute('aria-label')).filter(Boolean);
        const svgt = [...f.querySelectorAll('svg text, svg title')].map((e) => e.textContent);
        return f.innerText + '\n' + svgt.join('\n') + '\n' + tips.join('\n');
      }, id);
      const fresh = t.split('\n').map((s) => s.trim()).filter((s) => s && !seen.has(s));
      fresh.forEach((s) => seen.add(s));
      if (fresh.length) extra += `\n--- ${id} after ${label}\n` + fresh.join('\n') + '\n';
    };
    await add('load');
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < n; i++) {
      const lab = await p.evaluate(([id, i]) => {
        const e = document.querySelectorAll('#' + id + ' button, #' + id + ' .pill, #' + id + ' [role=button], #' + id + ' input[type=range], #' + id + ' select')[i];
        if (!e || e.offsetParent === null) return null;
        if (e.tagName === 'INPUT') { e.value = e.max; e.dispatchEvent(new Event('input', { bubbles: true })); return 'range max'; }
        if (e.tagName === 'SELECT') return null;
        e.click(); return (e.innerText || e.getAttribute('aria-label') || 'control').slice(0, 40);
      }, [id, i]);
      if (lab) { await p.waitForTimeout(40); await add(lab.replace(/\n/g, ' ')); }
    }
  }
  // inline buttons in the text
  const inl = await p.evaluate(() => document.querySelectorAll('button.inl').length);
  for (let i = 0; i < inl; i++) {
    await p.evaluate((i) => document.querySelectorAll('button.inl')[i].click(), i);
    await p.waitForTimeout(40);
    const t = await p.evaluate(() => [...document.querySelectorAll('figure[id]')].map((f) => f.innerText).join('\n'));
    const fresh = t.split('\n').map((s) => s.trim()).filter((s) => s && !seen.has(s));
    fresh.forEach((s) => seen.add(s));
    if (fresh.length) extra += `\n--- inline button ${i}\n` + fresh.join('\n') + '\n';
  }
  fs.writeFileSync(out, base + '\n\n=========== TEXT SHOWN AFTER USING CONTROLS ===========\n' + extra);
  console.log('static lines', base.split('\n').length, 'extra chars', extra.length, 'errors', errs.length, errs.slice(0, 3));
  await b.close();
})();
