import pytest
import tiktoken

from ingest.build_index import index_version
from ingest.chunk import chunk
from ingest.parse import ItemSection

ENC = tiktoken.get_encoding("o200k_base")


def long_text(n_sentences: int, tag: str) -> str:
    return " ".join(
        f"The {tag} sentence number {i} talks about revenue." for i in range(n_sentences)
    )


TEXT = "Item 1. " + long_text(200, "first") + "\nItem 1A. " + long_text(150, "second")
SPLIT = TEXT.index("\nItem 1A.") + 1
SECTIONS = [ItemSection("1", 0, SPLIT), ItemSection("1A", SPLIT, len(TEXT))]


def tokens(s: str) -> int:
    return len(ENC.encode(s))


def test_chunks_stay_inside_item() -> None:
    for section in SECTIONS:
        chunks = chunk(TEXT, section)
        assert len(chunks) > 2
        assert chunks[0].char_start == section.start
        assert chunks[-1].char_end == section.end
        for c in chunks:
            assert c.item == section.item
            assert section.start <= c.char_start < c.char_end <= section.end
            assert c.text == TEXT[c.char_start : c.char_end]


def test_chunk_size_and_overlap() -> None:
    chunks = chunk(TEXT, SECTIONS[0], size=400, overlap=50)
    for c in chunks[:-1]:
        assert abs(tokens(c.text) - 400) <= 10
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert right.char_start < left.char_end
        assert abs(tokens(TEXT[right.char_start : left.char_end]) - 50) <= 10


def test_no_section_is_whole_document() -> None:
    chunks = chunk(TEXT, None, size=400, overlap=50)
    assert {c.item for c in chunks} == {"ALL"}
    assert chunks[0].char_start == 0 and chunks[-1].char_end == len(TEXT)


def test_short_section_is_one_chunk() -> None:
    (only,) = chunk("Item 2. Properties. We lease offices.", ItemSection("2", 0, 37))
    assert only.text == "Item 2. Properties. We lease offices."


def test_index_version_changes_with_params() -> None:
    args = {"tickers": ["AAPL", "MSFT"], "years": [2023, 2024], "overlap": 50, "model_sha256": "ab"}
    v400 = index_version(size=400, **args)
    assert v400 == index_version(size=400, **args)
    assert v400 != index_version(size=320, **args)
    assert v400 != index_version(size=400, **{**args, "model_sha256": "cd"})
    assert len(v400) == 12
    int(v400, 16)


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk(TEXT, None, size=50, overlap=50)
