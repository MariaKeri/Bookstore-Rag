from typing import Protocol

import numpy as np
import ollama

from .errors import translate


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return float32, L2-normalized vectors of shape (len(texts), d)."""


class OllamaEmbedder:
    def __init__(self, host: str, model: str, batch_size: int = 16):
        self.model = model
        self.batch_size = batch_size
        self._client = ollama.Client(host=host)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs: list = []
        for i in range(0, len(texts), self.batch_size):
            try:
                resp = self._client.embed(model=self.model, input=texts[i : i + self.batch_size])
            except Exception as exc:
                err = translate(exc, self.model)
                if err:
                    raise err from exc
                raise
            vecs.extend(resp["embeddings"])
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
