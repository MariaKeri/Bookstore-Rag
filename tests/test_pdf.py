import logging

from bookstore_rag.ingest.pdf import extract
from tests.conftest import make_pdf


def test_extract_returns_pages_with_source_and_number(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p, ["Hello", "World"])
    pages = extract(p)
    assert [(x.source, x.page, x.text) for x in pages] == [("a.pdf", 1, "Hello"), ("a.pdf", 2, "World")]


def test_page_without_text_is_skipped_with_warning(tmp_path, caplog):
    p = tmp_path / "a.pdf"
    make_pdf(p, ["Hello", ""])
    with caplog.at_level(logging.WARNING):
        pages = extract(p)
    assert [x.page for x in pages] == [1]
    assert "a.pdf" in caplog.text and "page 2" in caplog.text


def test_scanned_pdf_returns_empty_list(tmp_path, caplog):
    p = tmp_path / "scan.pdf"
    make_pdf(p, ["", ""])
    with caplog.at_level(logging.WARNING):
        assert extract(p) == []
    assert "scan.pdf" in caplog.text


def test_corrupt_pdf_returns_empty_list(tmp_path, caplog):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf at all")
    with caplog.at_level(logging.WARNING):
        assert extract(p) == []
    assert "bad.pdf" in caplog.text
