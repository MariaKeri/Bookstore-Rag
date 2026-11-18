import numpy as np

from bookstore_rag.index import Index
from bookstore_rag.models import Chunk, Entity, Filters
from bookstore_rag.retrieval import RetrievalConfig, bm25_rank, retrieve, rrf


class FixedEmbedder:
    """Every query gets the same vector [1, 0], so chunk vectors fully control cosine."""

    def embed(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)


def idx(rows):
    """rows: (text, tags, vector) triples -> Index with ids c0, c1, ..."""
    chunks = [Chunk(f"c{i}", "a.pdf", 1, t, list(tags)) for i, (t, tags, _) in enumerate(rows)]
    vecs = np.array([v for _, _, v in rows], dtype=np.float32)
    return Index(chunks, vecs / np.linalg.norm(vecs, axis=1, keepdims=True))


def ids(hits):
    return [h.chunk.id for h in hits]


def run(index, query="needle", entities=(), filters=Filters(), **cfg):
    return retrieve(query, list(entities), index, FixedEmbedder(), filters, RetrievalConfig(**cfg))


def test_rrf_prefers_items_present_in_both_rankings():
    assert [i for i, _ in rrf([[1, 2, 3], [3, 1]])] == [1, 3, 2]


def test_bm25_ranks_rare_term_first_and_skips_non_matches():
    chunks = [Chunk("x", "a", 1, "the cat sat"), Chunk("y", "a", 1, "the dog barked"),
              Chunk("z", "a", 1, "quokka quokka the")]
    ranked = bm25_rank("quokka", chunks)
    assert [i for i, _ in ranked] == [2]


def test_bm25_ignores_diacritics_and_case():
    chunks = [Chunk("x", "a", 1, "Karel Čapek napísal R.U.R.")]
    assert [i for i, _ in bm25_rank("CAPEK", chunks)] == [0]


def test_bm25_match_lifts_chunk_above_better_vector_match():
    index = idx([("alpha", [], [1, 0]), ("beta", [], [0.9, 0.436]), ("a needle here", [], [0.8, 0.6])])
    assert ids(run(index, k=1)) == ["c2"]


def test_use_bm25_false_ignores_keyword_matches():
    index = idx([("alpha", [], [1, 0]), ("beta", [], [0.9, 0.436]), ("a needle here", [], [0.8, 0.6])])
    assert ids(run(index, k=1, use_bm25=False)) == ["c0"]


def test_threshold_drops_chunks_and_can_return_nothing():
    index = idx([("needle", [], [0, 1]), ("needle too", [], [0.1, 1])])  # cosine ~0 / ~0.1
    assert run(index, threshold=0.3) == []
    assert len(run(index, threshold=0.0)) == 2


def test_ontology_boost_lifts_tagged_chunk_only_when_enabled():
    index = idx([("same text", [], [1, 0]), ("same text", ["book_hobbit"], [1, 0])])
    ent = [Entity("book_hobbit", "individual", "The Hobbit")]
    assert ids(run(index, "x", ent, use_ontology=True))[0] == "c1"
    assert ids(run(index, "x", ent, use_ontology=False))[0] == "c0"


def test_hard_filters_require_tag_on_chunk():
    index = idx([("a", [], [1, 0]), ("b", ["Fantasy"], [0.9, 0.436]), ("c", ["Crime"], [0.8, 0.6])])
    assert ids(run(index, filters=Filters(genre="Fantasy"))) == ["c1"]
    assert run(index, filters=Filters(author="jrr_tolkien")) == []


def test_results_are_limited_to_k_and_scores_are_exposed():
    index = idx([(f"t{i}", [], [1, 0.1 * i]) for i in range(6)])
    hits = run(index, k=3)
    assert len(hits) == 3 and all(0.0 < h.vec_score <= 1.0001 for h in hits)


def test_empty_index_returns_nothing():
    assert retrieve("q", [], Index([], np.zeros((0, 0), dtype=np.float32)),
                    FixedEmbedder(), Filters(), RetrievalConfig()) == []


class WordEmbedder:
    """Cosine = word overlap, so a Slovak query misses an English chunk until translated."""

    def embed(self, texts):
        from tests.conftest import FakeEmbedder
        return FakeEmbedder().embed(texts)


def test_extra_queries_rescue_cross_lingual_match():
    chunks = [Chunk("c0", "a.pdf", 1, "Poirot novels are compared to fairy tales by Propp", []),
              Chunk("c1", "a.pdf", 2, "Stephen King wrote horror novels", [])]
    emb = WordEmbedder()
    index = Index(chunks, emb.embed([c.text for c in chunks]))
    cfg = RetrievalConfig(k=1, threshold=0.5)
    sk = "Prečo sa Poirotove romány porovnávajú s rozprávkami?"
    assert retrieve(sk, [], index, emb, Filters(), cfg) == []
    hits = retrieve(sk, [], index, emb, Filters(), cfg,
                    extra_queries=["Why are Poirot novels compared to fairy tales?"])
    assert ids(hits) == ["c0"]
