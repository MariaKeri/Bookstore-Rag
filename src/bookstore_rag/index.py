import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .embeddings import Embedder
from .models import Chunk


class IndexStale(Exception):
    """The stored index was built with a different embedding model."""


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors
        self.skipped: list[str] = []  # PDFs dropped during the last build (no text layer)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, model_name: str, out_dir: Path) -> "Index":
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vectors = embedder.embed([c.text for c in chunks])
        np.save(out_dir / "vectors.npy", vectors)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        meta = {"embed_model": model_name, "count": len(chunks)}
        (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return cls(chunks, vectors)

    @classmethod
    def load(cls, index_dir: Path, model_name: str) -> "Index":
        index_dir = Path(index_dir)
        meta_path = index_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No index in {index_dir}; run the ingest first")
        stored = json.loads(meta_path.read_text(encoding="utf-8"))["embed_model"]
        if stored != model_name:
            raise IndexStale(
                f"Index bol vytvorený modelom '{stored}', ale používa sa '{model_name}'. "
                "Prebuduj index."
            )
        vectors = np.load(index_dir / "vectors.npy")
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        return cls(chunks, vectors)

    def search_vec(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if len(self.chunks) == 0:
            return []
        scores = self.vectors @ qvec
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]
