import logging

import pytest

from bookstore_rag.config import Settings
from bookstore_rag.index import Index
from bookstore_rag.ingest.__main__ import main
from bookstore_rag.ingest.pipeline import build_index
from tests.conftest import SYNONYMS, make_pdf


def settings_for(tmp_path):
    return Settings(index_dir=tmp_path / "idx", synonyms_path=SYNONYMS)


def test_build_index_tags_chunks_skips_scans_and_persists(tmp_path, onto, embedder, caplog):
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    make_pdf(pdfs / "tolkien.pdf", ["J. R. R. Tolkien napisal The Hobbit."])
    make_pdf(pdfs / "scan.pdf", [""])
    s = settings_for(tmp_path)
    with caplog.at_level(logging.WARNING):
        idx = build_index(pdfs, s, onto, embedder)
    assert {c.source for c in idx.chunks} == {"tolkien.pdf"}
    assert "jrr_tolkien" in idx.chunks[0].tags
    assert "scan.pdf" in caplog.text
    assert len(Index.load(s.index_dir, s.embed_model).chunks) == len(idx.chunks)


def test_empty_directory_raises(tmp_path, onto, embedder):
    with pytest.raises(ValueError, match="No PDFs found"):
        build_index(tmp_path, settings_for(tmp_path), onto, embedder)


def test_only_scanned_pdfs_raise(tmp_path, onto, embedder):
    make_pdf(tmp_path / "scan.pdf", [""])
    with pytest.raises(ValueError, match="No extractable text"):
        build_index(tmp_path, settings_for(tmp_path), onto, embedder)


def test_cli_builds_index_and_returns_zero(tmp_path, embedder, capsys):
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    make_pdf(pdfs / "a.pdf", ["Orwell napisal 1984."])
    code = main([str(pdfs), "--index-dir", str(tmp_path / "idx")], embedder=embedder)
    assert code == 0 and (tmp_path / "idx" / "meta.json").exists()
    assert "1 chunks" in capsys.readouterr().out


def test_cli_reports_problem_and_returns_one(tmp_path, embedder, capsys):
    code = main([str(tmp_path), "--index-dir", str(tmp_path / "idx")], embedder=embedder)
    assert code == 1 and "No PDFs found" in capsys.readouterr().err


def test_build_index_reports_skipped_pdfs(tmp_path, onto, embedder):
    make_pdf(tmp_path / "ok.pdf", ["Orwell napisal 1984."])
    make_pdf(tmp_path / "scan.pdf", [""])
    idx = build_index(tmp_path, settings_for(tmp_path), onto, embedder)
    assert idx.skipped == ["scan.pdf"]


def test_build_index_drops_noise_chunks(tmp_path, onto, embedder):
    make_pdf(tmp_path / "a.pdf", ["Orwell napisal 1984 o sledovani.",
                                  "Retrieved 1 May 2020. https://a.b/c Retrieved 2 May 2020. https://d.e/f Archived (https://x.y)"])
    idx = build_index(tmp_path, settings_for(tmp_path), onto, embedder)
    assert [c.page for c in idx.chunks] == [1]
