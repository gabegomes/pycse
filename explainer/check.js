// Open the built article, exercise the controls, report console errors and overflow, and screenshot figures.
// usage: node check.js <abs path to built html> [wide,phone,dark,plight | all] [new|full]   ("new": only the figures added in v15; "tf": only those shared with factors.html; "guide": the opening, the score and the terms)
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const src = process.argv[2], only = process.argv[3] || 'wide', mode = process.argv[4] || 'new', tmp = src.replace('.html', '.test.html');
  const out = path.join(path.dirname(src), 'shots');
  const head = '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
    '<style>body{margin:0;font:14px system-ui}[hidden]{display:none!important}img{max-width:100%}</style></head><body>';
  fs.writeFileSync(tmp, head + fs.readFileSync(src, 'utf8') + '</body></html>');
  const b = await chromium.launch({ proxy: { server: process.env.HTTPS_PROXY || process.env.https_proxy } });
  const views = [['wide', 1280, 'light'], ['phone', 390, 'dark'], ['dark', 1280, 'dark'], ['plight', 390, 'light']].filter((v) => only === 'all' || only.split(',').includes(v[0]));
  const NEW = ['sum', 'f-ladder', 'f-field', 'f-edge', 'f-plate', 'f-second', 'f-map'];
  const GUIDE = ['brief', 'f-table', 'sum', 'p1', 's1', 'f-skill', 'f-verdict', 'terms'];  // the opening, the score, the words
  const TF = ['tf-plate', 'tf-scheme', 'tf-hide', 'tf-phos', 'tf-ee', 'tf-fam', 'tf-ladder', 'tf-reveal', 'tf-first', 'tf-bits'];  // the figures shared with factors.html
  const OLD = ['f-table', 'f-slope', 'f-sand', 'f-curve', 'f-shape', 'f-scheme', 'f-model', 'f-eq', 'f-ledger', 'f-window', 'f-size', 'f-score'];
  for (const [name, w, scheme] of views) {
    const p = await b.newPage({ viewport: { width: w, height: 900 }, colorScheme: scheme, deviceScaleFactor: 1 });
    const errs = [];
    p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
    p.on('pageerror', (e) => errs.push(String(e).slice(0, 300)));
    await p.goto('file://' + tmp);
    await p.waitForTimeout(2500);
    await p.addStyleTag({ content: '.bar{position:static!important}' });
    const total = await p.evaluate(() => document.documentElement.scrollHeight);
    const shot = async (file, sel) => {
      const e = await p.$(sel);
      if (!e || !(await e.isVisible())) { console.log('  not shown:', sel); return; }
      await e.screenshot({ path: path.join(out, file) });
    };
    await p.screenshot({ path: path.join(out, name + '_top.png'), clip: { x: 0, y: 0, width: w, height: Math.min(1500, total) }, fullPage: true });
    for (const id of mode === 'full' ? NEW.concat(OLD, TF, GUIDE) : mode === 'tf' ? TF : mode === 'guide' ? GUIDE : NEW) await shot(name + '_' + id + '.png', '#' + id);
    // the new figures, in their other states
    const click = async (sel) => {
      const e = await p.$(sel);
      if (e && await e.isVisible()) { await e.click(); await p.waitForTimeout(60); return true; }
      console.log('  no control:', sel); return false;
    };
    if (await click('#fb-shifts .pill >> nth=1')) await shot(name + '_f-field2.png', '#f-field');
    if (await click('#fb-tables .pill >> nth=1')) await shot(name + '_f-field3.png', '#f-field');
    if (await click('#fg-pills .pill >> nth=1')) await shot(name + '_f-edge2.png', '#f-edge');
    if (await click('#fq-pills .pill >> nth=0')) await shot(name + '_f-plate2.png', '#f-plate');
    if (await click('#fk-shifts .pill >> nth=1')) await shot(name + '_f-second2.png', '#f-second');
    const controls = ['#fb-tables .pill', '#fb-shifts .pill', '#fg-pills .pill', '#fq-pills .pill', '#fk-shifts .pill', '[data-act]',
      '#ft-steps button', '#ft-next', '#sk-kinds .pill', '#sk-next', '#vd-cases .pill', '#fs-pills .pill', '#fx-k .pill', '#fx-draw', '#fx-show', '#fc-k .pill', '#fc-fit', '#fc-flat', '#fh-tiles .tile', '#fm-pills .pill', '#fm-tiles .tile', '#fe-rx button', '#fe-presets .pill',
      '.tf .pill', '#fl-pills .pill', '#fl-mx .col', '#f-window .steps button', '#fw-pills .pill', '#fz-tables .pill', '#fz-shares .pill', '#fz-trend', '#fz-peak', '#fp-board .sq'];
    for (const sel of controls) {
      const n = await p.$$eval(sel, (els) => els.length);
      if (!n) console.log('  no control matches', sel);
      for (let i = 0; i < n; i++) {
        const els = await p.$$(sel);
        if (els[i] && await els[i].isVisible() && await els[i].isEnabled()) { await els[i].click(); await p.waitForTimeout(20); }
      }
    }
    const overflow = await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    const fonts = await p.evaluate(() => [...document.fonts].filter((f) => f.status === 'loaded').length);
    const links = await p.evaluate(() => [...document.querySelectorAll('a[href^="#"]')].filter((a) => !document.querySelector(a.getAttribute('href'))).map((a) => a.getAttribute('href')));
    const empty = await p.evaluate(() => [...document.querySelectorAll('[id]')].filter((e) => /^(s1\d|su-|fb-|fg-|fq-|fk-)/.test(e.id) && !e.hidden && !e.closest('[hidden]') && !e.textContent.trim() && !e.children.length).map((e) => e.id));
    const blank = await p.evaluate(() => [...document.querySelectorAll('[data-n]')].filter((e) => !e.textContent.trim()).length + [...document.querySelectorAll('.tf .chart')].filter((e) => !e.querySelector('svg')).length);
    const terms = await p.evaluate(() => [document.querySelectorAll('.term').length, document.querySelectorAll('#terms-list dt').length, [...document.querySelectorAll('.sec .no')].map((e) => e.textContent).join(' ')]);
    console.log('  terms marked:', terms[0], 'terms listed:', terms[1], 'sections:', terms[2]);
    const sumH = await p.evaluate(() => { const e = document.querySelector('#sum'); return e ? Math.round(e.getBoundingClientRect().height) : 0; });
    console.log(name, 'height', total, 'overflow px:', overflow, 'errors:', errs.length, errs.slice(0, 5), 'fonts:', fonts, 'dead links:', links, 'empty:', empty, 'blank shared numbers or charts:', blank, 'summary height:', sumH);
  }
  await b.close();
})();
