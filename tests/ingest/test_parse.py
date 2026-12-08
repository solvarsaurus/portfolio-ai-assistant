from pathlib import Path

from ingest.parse import split_items, to_text

FIXTURES = Path(__file__).parent.parent / "fixtures"
TOC_HTML = (FIXTURES / "10k_toc_ixbrl.html").read_bytes()
NO_HEADINGS_HTML = (FIXTURES / "10k_no_headings.html").read_bytes()


def test_drops_ixbrl_header() -> None:
    text = to_text(TOC_HTML)
    assert "IXHEADER_ONLY" not in text
    assert "September 28, 2024" in text  # inline ix: facts outside the header stay


def test_drops_display_none() -> None:
    assert "DISPLAY_NONE_ONLY" not in to_text(TOC_HTML)


def test_drops_style_and_script() -> None:
    text = to_text(TOC_HTML)
    assert "STYLE_RULE_ONLY" not in text
    assert "SCRIPT_ONLY" not in text


def test_table_cells_keep_a_space() -> None:
    assert "Item 1A. Risk Factors 5" in to_text(TOC_HTML)


def test_skips_table_of_contents() -> None:
    text = to_text(TOC_HTML)
    sections = split_items(text)
    assert sections is not None
    toc_end = text.index("Management’s Discussion and Analysis 20")
    risk = next(s for s in sections if s.item == "1A")
    assert risk.start > toc_end
    body = text[risk.start : risk.end]
    assert body.startswith("Item 1A. Risk Factors\n")
    assert body.splitlines()[1].startswith("Our business faces many risks")


def test_item_order_and_bounds() -> None:
    text = to_text(TOC_HTML)
    sections = split_items(text)
    assert sections is not None
    assert [s.item for s in sections] == ["1", "1A", "1B", "2", "7", "8"]
    for left, right in zip(sections, sections[1:], strict=False):
        assert left.start < left.end == right.start
    assert sections[-1].end == len(text)


def test_no_headings_returns_none() -> None:
    assert split_items(to_text(NO_HEADINGS_HTML)) is None


def test_toc_only_returns_none() -> None:
    text = "Item 1. Business 1\nItem 1A. Risk Factors 5\nItem 7. MD&A 20\nSome text."
    assert split_items(text) is None
