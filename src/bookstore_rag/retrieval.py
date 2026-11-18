import math
import re
from dataclasses import dataclass

from .embeddings import Embedder
from .index import Index
from .linker import normalize
from .models import Chunk, Entity, Filters, Hit


@dataclass(frozen=True)
class RetrievalConfig:
    k: int = 5
    use_bm25: bool = True
    use_ontology: bool = True
    boost: float = 0.25
    threshold: float = 0.3


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


def bm25_rank(query: str, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """Okapi BM25 over the given chunks; only chunks with a positive score are returned."""
    docs = [_tokens(c.text) for c in chunks]
    if not docs:
        return []
    avg = sum(len(d) for d in docs) / len(docs) or 1.0
    q_terms = set(_tokens(query))
    df = {t: sum(1 for d in docs if t in d) for t in q_terms}
    scores = []
    for i, d in enumerate(docs):
        s = 0.0
        for t in q_terms:
            tf = d.count(t)
            if not tf:
                continue
            idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
        if s > 0:
            scores.append((i, s))
    return sorted(scores, key=lambda x: (-x[1], x[0]))


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several rankings (lists of ids, best first)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def retrieve(
    query: str,
    entities: list[Entity],
    index: Index,
    embedder: Embedder,
    filters: Filters,
    cfg: RetrievalConfig,
    extra_queries: list[str] | tuple = (),
) -> list[Hit]:
    """Hybrid search; extra_queries (e.g. an English translation) are fused with the main query."""
    if not index.chunks:
        return []
    required = [v for v in (filters.genre, filters.language, filters.author) if v]
    allowed = [i for i, c in enumerate(index.chunks) if all(r in c.tags for r in required)]
    if not allowed:
        return []

    queries = [query, *(q for q in extra_queries if q and q.strip() and q != query)]
    qvecs = embedder.embed(queries)
    vec_scores: dict[int, float] = {}
    rankings = []
    for q, qvec in zip(queries, qvecs):
        scores = dict(index.search_vec(qvec, len(index.chunks)))
        for i, sc in scores.items():
            vec_scores[i] = max(vec_scores.get(i, -1.0), sc)
        rankings.append(sorted(allowed, key=lambda i: (-scores[i], i)))
        if cfg.use_bm25:
            sub = bm25_rank(q, [index.chunks[i] for i in allowed])
            rankings.append([allowed[j] for j, _ in sub])

    entity_names = {e.name for e in entities} if cfg.use_ontology else set()
    hits = []
    for i, score in rrf(rankings):
        if vec_scores[i] < cfg.threshold:
            continue
        if entity_names & set(index.chunks[i].tags):
            score *= 1 + cfg.boost
        hits.append(Hit(index.chunks[i], score, vec_scores[i]))
    hits.sort(key=lambda h: -h.score)  # stable: ties keep fused order
    return hits[: cfg.k]
