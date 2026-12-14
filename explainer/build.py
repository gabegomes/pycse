"""Build the explainer page into built/kan_explainer.html.

Sources: article.html (markup, styles, text); article.js, models.js and extra.js (figures);
prose.py (the text of sections 10 to 13, written from the data and checked against it);
data/earlier_notebooks.json, data/field_baselines.json and data/hydrogenation.json (numbers).

usage: python build.py [--trial]

A trial build lists the checks in prose.py that fail and goes on; a normal build stops at the first.
"""

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import prose  # noqa: E402

html = (HERE / "article.html").read_text()
js = "\n".join((HERE / f).read_text() for f in ("article.js", "models.js", "extra.js"))
earlier = (HERE / "data" / "earlier_notebooks.json").read_text()
data = json.loads((HERE / "data" / "field_baselines.json").read_text())
data["second"] = json.loads((HERE / "data" / "hydrogenation.json").read_text())

trial = bool(data.get("fast")) or bool(data["second"].get("fast")) or "--trial" in sys.argv
texts, failed = prose.write(data, strict=not trial)
for key, text in texts.items():
    spot = re.search(rf'id="{key}"[^>]*></', html)
    assert spot and len(re.findall(rf'id="{key}"', html)) == 1, key
    html = html[: spot.end() - 2] + text + html[spot.end() - 2 :]
if failed:
    print("TRIAL BUILD, checks that failed:", failed)

packed = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
for token, value in (("__DATA__", earlier), ("__DATA8__", packed), ("__JS__", js)):
    assert html.count(token) == 1, token
    html = html.replace(token, value)
html = re.sub(r"(\d) %", "\\1\u00a0%", html)  # a number and its percent sign stay on one line
inner = html[html.index("<script>") + 8 : html.rindex("</script>")]
assert "</script>" not in inner

out = HERE / "built" / "kan_explainer.html"
out.parent.mkdir(exist_ok=True)
out.write_text(html)
body = re.sub(r"<script.*?</script>|<style.*?</style>", "", html, flags=re.S)
words = len(re.sub(r"<[^>]+>", " ", body).split())
print(f"wrote {out.relative_to(HERE)}, {len(html) / 1000:.0f} kB, {words} words in the markup")
