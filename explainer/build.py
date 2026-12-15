"""Build the explainer page into built/kan_explainer.html.

Sources: article.html (markup, styles, text); article.js, models.js and extra.js (figures);
prose.py (the text of sections 10 to 13, written from the data and checked against it);
data/earlier_notebooks.json, data/field_baselines.json and data/hydrogenation.json (numbers).
The figures of sections 12 (the plate with dependent outcomes), 14 and 15 come from
factors.html, factors.js and data/table_factors.json, which also build the short page
"Reaction table factors" (build_factors.py); factors_parts.py takes them apart.

usage: python build.py [--trial]

A trial build lists the checks in prose.py that fail and goes on; a normal build stops at the first.
"""

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import factors_parts  # noqa: E402
import prose  # noqa: E402

# the number of each figure of factors.html on this page
TF_NUMBERS = {"plate": "16b", "scheme": "18", "hide": "19", "phos": "20", "ee": "21", "fam": "22",
              "ladder": "23", "reveal": "24", "first": "25", "bits": "26"}  # fmt: skip

html = (HERE / "article.html").read_text()
js = "\n".join((HERE / f).read_text() for f in ("article.js", "models.js", "extra.js"))
earlier = (HERE / "data" / "earlier_notebooks.json").read_text()
data = json.loads((HERE / "data" / "field_baselines.json").read_text())
data["second"] = json.loads((HERE / "data" / "hydrogenation.json").read_text())
data["factors"] = json.loads((HERE / "data" / "table_factors.json").read_text())

trial = bool(data.get("fast")) or bool(data["second"].get("fast")) or "--trial" in sys.argv
texts, failed = prose.write(data, strict=not trial)
for key, text in texts.items():
    spot = re.search(rf'id="{key}"[^>]*></', html)
    assert spot and len(re.findall(rf'id="{key}"', html)) == 1, key
    html = html[: spot.end() - 2] + text + html[spot.end() - 2 :]
if failed:
    print("TRIAL BUILD, checks that failed:", failed)

# the shared figures: markup in place, styles scoped to them, their script in a scope of its own
source = (HERE / "factors.html").read_text()
for name, block in factors_parts.figures(source).items():
    spot = f"<!--tf:{name}-->"
    assert html.count(spot) == 1, spot
    html = html.replace(spot, block.replace("Fig. @", "fig. @"))
assert html.count("/*__TF_CSS__*/") == 1
html = html.replace("/*__TF_CSS__*/", factors_parts.scoped_css(source))
tf_js = "(function () {\nconst D = NEW.factors;\n" + (HERE / "factors.js").read_text() + "\n})();"
html = factors_parts.numbered(html, TF_NUMBERS)
js = factors_parts.numbered(js + "\n" + tf_js, TF_NUMBERS)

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
