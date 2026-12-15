"""Build the explainer page into built/kan_explainer.html.

Sources: article.html (markup, styles, static text); article.js, models.js, extra.js and guide.js
(figures, and in guide.js the words of the page); prose.py (the text of the sections on the
field's models, the lower edge and the second table, written from the data and checked against
it); data/earlier_notebooks.json, data/field_baselines.json and data/hydrogenation.json (numbers).
Ten figures come from factors.html, factors.js and data/table_factors.json, which also build the
short page "Reaction table factors" (build_factors.py); factors_parts.py takes them apart.

Sections and figures are numbered here, in the order of the page (see ``numbering``).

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

# a figure that is the second panel of another one takes that figure's number and a letter
SUB_FIGURES = {"tf-plate": "f-plate"}


def numbering(html):
    """Numbers of sections and figures, from their order in the page.

    The sources never write such a number. They write ``[[sec:ID]]`` and ``[[fig:ID]]`` (in
    markup, in the scripts and in prose.py), so a section or figure can be added or moved
    without a cross-reference going stale.
    """
    secs = re.findall(r'<section class="sec[^"]*" id="([\w-]+)"', html)
    figs = re.findall(r'<figure\b[^>]*\bid="([\w-]+)"', html)
    assert len(set(secs)) == len(secs) and len(set(figs)) == len(figs)
    numbers = {("sec", name): f"{i:02d}" for i, name in enumerate(secs, 1)}
    count = 0
    for name in figs:
        if name not in SUB_FIGURES:
            count += 1
            numbers[("fig", name)] = f"{count:02d}"
    for name, parent in SUB_FIGURES.items():
        numbers[("fig", name)] = numbers[("fig", parent)] + "b"
    return numbers


def colored(html):
    """Section titles take the three title inks in turn, in the order of the page."""
    count = iter(range(10**6))

    def one(m):
        k = next(count) % 3
        return m.group(1) + ("<h2>" if k == 0 else f'<h2 class="c{k + 1}">')

    head = r'(<section class="sec[^"]*" id="[\w-]+"><span class="no">[^<]*</span>)<h2(?: class="c\d")?>'
    return re.sub(head, one, html)


def numbered(text, numbers):
    return re.sub(r"\[\[(sec|fig):([\w-]+)\]\]", lambda m: numbers[m.group(1), m.group(2)], text)


html = (HERE / "article.html").read_text()
js = "\n".join((HERE / f).read_text() for f in ("article.js", "models.js", "extra.js", "guide.js"))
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
tf_tokens = {name: f"[[fig:tf-{name}]]" for name in factors_parts.NAMES}
html = factors_parts.numbered(html, tf_tokens)
js = factors_parts.numbered(js + "\n" + tf_js, tf_tokens)
NUMBERS = numbering(html)
html, js = colored(numbered(html, NUMBERS)), numbered(js, NUMBERS)

# the tally of the opening and of the ledger section: a component's own descriptors, scored with
# that component hidden, in the four chemistry tables
own = [
    shift["cells"][block][3]
    for name, table in json.loads(earlier)["ledger"].items()
    if name != "housing"
    for shift in table["shifts"]
    for block in shift["own"]
]
assert (len(own), own.count("transfers"), own.count("does not transfer")) == (14, 1, 4), own
assert "Once they still helped, four times they did not, and nine times" in html
assert "In one test of fourteen" in html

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
