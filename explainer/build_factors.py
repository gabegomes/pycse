"""Build the page "Reaction table factors" into built/table_factors.html.

Sources: factors.html (markup, styles, text), factors.js (figures) and data/table_factors.json
(numbers, written by export/table_factors.py from KAN_Table_Factors.ipynb). Every number in the
text is filled in from the data by factors.js; a name it cannot find stops the page with an error,
which check_factors.js reports.

usage: python build_factors.py
"""

import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
html = (HERE / "factors.html").read_text()
js = (HERE / "factors.js").read_text()
data = json.loads((HERE / "data" / "table_factors.json").read_text())
packed = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
for token, value in (("__DATA__", packed), ("__JS__", js)):
    assert html.count(token) == 1, token
    html = html.replace(token, value)
html = re.sub(r"(\d) %", "\\1\u00a0%", html)  # a number and its percent sign stay on one line
inner = html[html.index("<script>") + 8 : html.rindex("</script>")]
assert "</script>" not in inner

out = HERE / "built" / "table_factors.html"
out.write_text(html)
body = re.sub(r"<script.*?</script>|<style.*?</style>", "", html, flags=re.S)
words = len(re.sub(r"<[^>]+>", " ", body).split())
print(f"wrote {out.relative_to(HERE)}, {len(html) / 1000:.0f} kB, {words} words in the markup")
