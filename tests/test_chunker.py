from bookstore_rag.ingest.chunker import chunk
from bookstore_rag.models import Page

SENTS = [f"Sentence number {c}." for c in "ABCDEFGH"]  # 18 chars each


def pages(text, n=1, source="a.pdf"):
    return [Page(source, n, text)]


def test_chunks_never_exceed_size_and_end_on_sentence_boundary():
    chunks = chunk(pages(" ".join(SENTS)), size=60, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 60 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_consecutive_chunks_overlap_by_whole_sentences():
    chunks = chunk(pages(" ".join(SENTS)), size=60, overlap=20)
    assert chunks[0].text == " ".join(SENTS[:3])
    assert chunks[1].text.startswith(SENTS[2])
    shared = SENTS[2]
    assert 0 < len(shared) <= 20


def test_zero_overlap_means_no_repeated_sentences():
    chunks = chunk(pages(" ".join(SENTS)), size=60, overlap=0)
    assert " ".join(c.text for c in chunks) == " ".join(SENTS)


def test_sentence_longer_than_size_is_hard_split():
    chunks = chunk(pages("x" * 200), size=50, overlap=20)
    assert all(len(c.text) <= 50 for c in chunks)
    assert "".join(c.text for c in chunks) == "x" * 200


def test_metadata_and_ids_preserved_and_chunks_do_not_cross_pages():
    chunks = chunk([Page("a.pdf", 3, "One. Two."), Page("b.pdf", 1, "Three.")], size=800, overlap=120)
    assert [(c.id, c.source, c.page) for c in chunks] == [
        ("a.pdf:3:0", "a.pdf", 3),
        ("b.pdf:1:0", "b.pdf", 1),
    ]
    assert chunks[0].text == "One. Two." and chunks[0].tags == []


def test_empty_input_gives_no_chunks():
    assert chunk([], size=800, overlap=120) == []
