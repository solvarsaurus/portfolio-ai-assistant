"""Strip a 10-K HTML document to text and split it at its Item headings."""

import re
from dataclasses import dataclass

import lxml.html

ITEM_ORDER = [
    "1", "1A", "1B", "1C", "2", "3", "4", "5", "6", "7", "7A", "8",
    "9", "9A", "9B", "10", "11", "12", "13", "14", "15", "16",
]  # fmt: skip
HEADING = re.compile(
    r"^\s*item\s+(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9|10|11|12|13|14|15|16)[.:\s]",
    re.IGNORECASE | re.MULTILINE,
)
MIN_BODY_HEADINGS = 4

BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "title",
}  # fmt: skip
CELL_TAGS = {"td", "th"}
DROP_TAGS = {"ix:header", "script", "style"}


@dataclass(frozen=True)
class ItemSection:
    item: str
    start: int
    end: int


def _hidden(style: str) -> bool:
    return "display:none" in "".join(style.split()).lower()


def to_text(html: bytes) -> str:
    """Text of the document: no iXBRL header, no hidden nodes, one line per block element."""
    root = lxml.html.fromstring(html)
    drop = [
        el
        for el in root.iter()
        if isinstance(el.tag, str) and (el.tag in DROP_TAGS or _hidden(el.get("style", "")))
    ]
    for el in drop:
        el.drop_tree()
    for el in root.iter():
        if el.tag in BLOCK_TAGS:
            el.tail = "\n" + (el.tail or "")
            el.text = "\n" + (el.text or "")
        elif el.tag in CELL_TAGS:
            el.tail = " " + (el.tail or "")
    lines = (" ".join(line.split()) for line in root.text_content().splitlines())
    return "\n".join(line for line in lines if line)


def split_items(text: str) -> list[ItemSection] | None:
    """Item sections of the body, or None when no body heading run is found.

    A run is a maximal sequence of headings in increasing Item order. The first run is the
    table of contents; the body is the LAST run with at least 4 headings.
    """
    runs: list[list[tuple[str, int]]] = []
    for match in HEADING.finditer(text):
        item = match.group(1).upper()
        start = match.start() + len(match.group(0)) - len(match.group(0).lstrip())
        if runs and ITEM_ORDER.index(item) > ITEM_ORDER.index(runs[-1][-1][0]):
            runs[-1].append((item, start))
        else:
            runs.append([(item, start)])
    body = next((run for run in reversed(runs) if len(run) >= MIN_BODY_HEADINGS), None)
    if body is None:
        return None
    starts = [start for _, start in body] + [len(text)]
    return [ItemSection(item, starts[i], starts[i + 1]) for i, (item, _) in enumerate(body)]
