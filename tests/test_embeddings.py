import numpy as np
import ollama
import pytest

from bookstore_rag.embeddings import OllamaEmbedder
from bookstore_rag.errors import OllamaUnavailable


class FakeClient:
    calls: list = []
    error: Exception | None = None

    def __init__(self, host=None):
        pass

    def embed(self, model, input):
        if FakeClient.error:
            raise FakeClient.error
        FakeClient.calls.append(list(input))
        return {"embeddings": [[float(len(t)), 1.0, 0.0] for t in input]}


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    FakeClient.calls, FakeClient.error = [], None
    monkeypatch.setattr("bookstore_rag.embeddings.ollama.Client", FakeClient)


def test_batches_and_normalizes():
    vecs = OllamaEmbedder("http://x", "bge-m3", batch_size=2).embed(["a", "bb", "ccc"])
    assert FakeClient.calls == [["a", "bb"], ["ccc"]]
    assert vecs.shape == (3, 3) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)


def test_empty_input_gives_empty_array():
    assert OllamaEmbedder("http://x", "bge-m3").embed([]).shape[0] == 0


def test_connection_error_is_translated():
    FakeClient.error = ConnectionError("refused")
    with pytest.raises(OllamaUnavailable, match="ollama serve"):
        OllamaEmbedder("http://x", "bge-m3").embed(["a"])


def test_missing_model_error_mentions_pull_command():
    FakeClient.error = ollama.ResponseError("model not found", 404)
    with pytest.raises(OllamaUnavailable, match="ollama pull bge-m3"):
        OllamaEmbedder("http://x", "bge-m3").embed(["a"])
