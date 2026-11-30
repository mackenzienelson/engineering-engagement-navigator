"""Offline tests for the data pipeline: cleaning and chunking."""
import json

import pytest

from navigator import config
from navigator.chunk import prepare
from navigator.clean import clean_page


def page(content, url="https://www.engr.psu.edu/x.aspx", title="T"):
    return {"url": url, "title": title, "content": content}


def test_clean_removes_footer_and_records_audit():
    footer = "Privacy and Legal Statements University Hotlines Email Webmaster"
    out = clean_page(page(f"Useful text here. {footer} more footer"))
    assert out["content"] == "Useful text here."
    assert out["cleaning"]["changes"] == ["Removed repeated footer and site contact block"]
    assert out["cleaning"]["original_words"] > out["cleaning"]["cleaned_words"]


def test_clean_leaves_unrecognized_navigation_alone_and_warns():
    out = clean_page(page("ABET Data Connect body text", url="https://career.engr.psu.edu/a.aspx"))
    assert out["content"] == "ABET Data Connect body text"   # no "Search this site" before the marker
    assert out["cleaning"]["warnings"]


def test_clean_rejects_missing_fields():
    with pytest.raises(ValueError):
        clean_page({"url": "https://x.psu.edu", "title": "", "content": "x"})


def test_chunks_overlap_and_cover_every_word():
    words = [f"w{i}" for i in range(450)]
    chunks, unique = prepare([page(" ".join(words))], size=200, overlap=40)
    assert unique == 1
    assert [(c["word_start"], c["word_end"]) for c in chunks] == [(0, 200), (160, 360), (320, 450)]
    assert chunks[1]["text"].split()[:40] == chunks[0]["text"].split()[-40:]


def test_duplicate_pages_become_one_document_with_both_sources():
    pages = [page("same text", url="https://a.psu.edu/1"), page("same  text", url="https://a.psu.edu/2")]
    chunks, unique = prepare(pages)
    assert unique == 1 and len(chunks) == 1
    assert [s["url"] for s in chunks[0]["sources"]] == ["https://a.psu.edu/1", "https://a.psu.edu/2"]


def test_chunk_ids_are_deterministic():
    pages = [page("one two three four five")]
    assert prepare(pages, size=2, overlap=1) == prepare(pages, size=2, overlap=1)


def test_committed_data_is_reproducible():
    """Re-running clean + chunk on the committed raw scrape reproduces the committed chunks."""
    raw = json.loads(config.RAW_PAGES.read_text(encoding="utf-8"))
    cleaned = [clean_page(p) for p in raw]
    assert cleaned == json.loads(config.CLEAN_PAGES.read_text(encoding="utf-8"))
    chunks, _ = prepare(cleaned)
    assert chunks == json.loads(config.CHUNKS.read_text(encoding="utf-8"))
