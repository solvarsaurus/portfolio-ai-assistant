"""Token windows inside one Item, mapped back to character offsets of the document text."""

from dataclasses import dataclass

from filings.tokens import ENC
from ingest.parse import ItemSection


@dataclass(frozen=True)
class Chunk:
    item: str
    char_start: int
    char_end: int
    text: str


def chunk(
    text: str, section: ItemSection | None, size: int = 400, overlap: int = 50
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    if section is None:
        item, start, end = "ALL", 0, len(text)
    else:
        item, start, end = section.item, section.start, section.end
    segment = text[start:end]
    ids = ENC.encode(segment)
    if not ids:
        return []
    _, offsets = ENC.decode_with_offsets(ids)
    out: list[Chunk] = []
    i = 0
    while True:
        j = min(i + size, len(ids))
        a = start + offsets[i]
        b = start + (offsets[j] if j < len(ids) else len(segment))
        out.append(Chunk(item, a, b, text[a:b]))
        if j == len(ids):
            return out
        i = j - overlap
