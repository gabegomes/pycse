"""The figures of factors.html as parts that two pages share.

factors.html is the source of the page "Reaction table factors" and of sections 12, 14 and 15 of
the main page. Each figure is a block ``<figure class="fig l-page tf" id="tf-NAME">`` whose number
is written ``@NAME@``; the styles the figures need lie between ``/*tf*/`` and ``/*/tf*/``. A page
gives the figures its own numbers with :func:`numbered`; the main page takes the styles scoped to
the figures with :func:`scoped_css`, so that they do not touch its own.
"""

import re

NAMES = ("scheme", "hide", "phos", "ee", "fam", "ladder", "reveal", "first", "plate", "bits")


def figures(html):
    """name -> the figure's markup."""
    found = dict(re.findall(r'(?s)(<figure class="fig l-page tf" id="tf-(\w+)">.*?</figure>)', html))
    out = {name: block for block, name in found.items()}
    assert tuple(out) == NAMES, tuple(out)
    return out


def numbered(text, numbers):
    """Replace every ``@NAME@`` of a figure by that figure's number on this page."""
    text = re.sub("@(" + "|".join(NAMES) + ")@", lambda m: numbers[m.group(1)], text)
    return text


def _rules(css, prefix):
    out, i = [], 0
    while i < len(css):
        j = css.find("{", i)
        if j < 0:
            out.append(css[i:])
            break
        head, depth, k = css[i:j], 1, j + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(css[k], 0)
            k += 1
        body = css[j + 1 : k - 1]
        lead = head[: len(head) - len(head.lstrip())]
        if head.strip().startswith("@"):
            out.append(f"{head}{{{_rules(body, prefix)}}}")
        else:
            sel = ", ".join(f"{prefix} {s.strip()}" for s in head.split(","))
            out.append(f"{lead}{sel} {{{body}}}")
        i = k
    return "".join(out)


def scoped_css(html, prefix=".tf"):
    """The figure-level rules of factors.html, every selector under ``prefix``."""
    blocks = re.findall(r"(?s)/\*tf\*/(.*?)/\*/tf\*/", html)
    assert len(blocks) == 2, len(blocks)
    css = re.sub(r"(?s)/\*.*?\*/", "", "\n".join(blocks))
    return _rules(css, prefix).strip()
