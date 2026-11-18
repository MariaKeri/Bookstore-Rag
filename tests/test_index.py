import numpy as np
import pytest

from bookstore_rag.index import Index, IndexStale
from bookstore_rag.models import Chunk


def make_chunks():
    return [
        Chunk("a:1:0", "a.pdf", 1, "Hobbit goes to the mountain", ["Fantasy"]),
        Chunk("a:1:1", "a.pdf", 1, "Orwell wrote about surveillance", []),
        Chunk("b:2:0", "b.pdf", 2, "Slovak fairy tales collected by Dobsinsky", ["Poetry", "Fiction"]),
    ]


def test_round_trip_keeps_chunks_tags_and_vectors(tmp_path, embedder):
    built = Index.build(make_chunks(), embedder, "fake", tmp_path)
    loaded = Index.load(tmp_path, "fake")
    assert [c.text for c in loaded.chunks] == [c.text for c in built.chunks]
    assert loaded.chunks[2].tags == ["Poetry", "Fiction"]
    assert np.allclose(loaded.vectors, built.vectors)


def test_load_with_other_model_raises_stale(tmp_path, embedder):
    Index.build(make_chunks(), embedder, "fake", tmp_path)
    with pytest.raises(IndexStale, match="other-model"):
        Index.load(tmp_path, "other-model")


def test_load_missing_index_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path / "nope", "fake")


def test_search_vec_returns_exact_match_first(tmp_path, embedder):
    idx = Index.build(make_chunks(), embedder, "fake", tmp_path)
    q = embedder.embed([make_chunks()[1].text])[0]
    top = idx.search_vec(q, k=2)
    assert top[0][0] == 1 and top[0][1] == pytest.approx(1.0, abs=1e-5)
    assert len(top) == 2 and top[0][1] >= top[1][1]
