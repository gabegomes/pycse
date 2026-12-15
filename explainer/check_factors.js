// Open the built page "Reaction table factors", use every control, report console errors, overflow and unfilled
// numbers, and write screenshots to built/shots/.
// usage: node check_factors.js <abs path to built/table_factors.html>
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const src = process.argv[2], tmp = src.replace('.html', '.test.html'), out = path.join(path.dirname(src), 'shots');
  const head = '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
    '<style>body{margin:0;font:14px system-ui}[hidden]{display:none!important}img{max-width:100%}</style></head><body>';
  fs.mkdirSync(out, { recursive: true });
  fs.writeFileSync(tmp, head + fs.readFileSync(src, 'utf8') + '</body></html>');
  const b = await chromium.launch({ proxy: { server: process.env.HTTPS_PROXY || process.env.https_proxy } });
  for (const [name, w, scheme] of [['wide', 1280, 'light'], ['phone', 390, 'dark'], ['dark', 1280, 'dark'], ['plight', 390, 'light']]) {
    const p = await b.newPage({ viewport: { width: w, height: 900 }, colorScheme: scheme, deviceScaleFactor: 1 });
    const errs = [];
    p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
    p.on('pageerror', (e) => errs.push(String(e).slice(0, 300)));
    await p.goto('file://' + tmp);
    await p.waitForTimeout(2000);
    await p.screenshot({ path: path.join(out, `factors_${name}.png`), fullPage: true });
    const n = await p.$$eval('.pill', (els) => els.length);
    for (let i = 0; i < n; i++) { const els = await p.$$('.pill'); await els[i].click(); await p.waitForTimeout(30); }
    await p.screenshot({ path: path.join(out, `factors_${name}_last.png`), fullPage: true });
    const overflow = await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    const empty = await p.evaluate(() => [...document.querySelectorAll('[data-n], .chart, figcaption, .cap, #rev-big, #rev-read')].filter((e) => !e.textContent.trim() && !e.children.length).map((e) => e.id || e.dataset.n || e.className));
    const links = await p.evaluate(() => [...document.querySelectorAll('a[href^="#"]')].filter((a) => !document.querySelector(a.getAttribute('href'))).map((a) => a.getAttribute('href')));
    const fonts = await p.evaluate(() => [...document.fonts].filter((f) => f.status === 'loaded').length);
    console.log(name, 'controls:', n, 'overflow px:', overflow, 'errors:', errs.length, errs.slice(0, 5), 'empty:', empty, 'dead links:', links, 'fonts:', fonts);
    await p.close();
  }
  await b.close();
})();
