import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from bookstore_rag.config import Settings
from bookstore_rag.errors import OllamaUnavailable
from bookstore_rag.index import Index
from bookstore_rag.models import Chunk
from bookstore_rag.rag import Pipeline
from tests.conftest import OWL, ROOT, SYNONYMS, FakeLLM


class BrokenLLM:
    def stream(self, messages):
        raise OllamaUnavailable("Ollama nebeží: spusti `ollama serve`")
        yield  # pragma: no cover


@pytest.fixture(autouse=True)
def clear_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def make_pipeline(onto, embedder, llm):
    chunks = [Chunk("a.pdf:1:0", "a.pdf", 1, "Tolkien napísal The Hobbit.", ["jrr_tolkien"])]
    index = Index(chunks, embedder.embed([c.text for c in chunks]))
    return Pipeline(Settings(ontology_path=OWL, synonyms_path=SYNONYMS), onto, index, embedder, llm)


def run_app(monkeypatch, build):
    monkeypatch.setattr("bookstore_rag.rag.build_pipeline", build)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    return at.run()


def test_app_renders_four_tabs(monkeypatch, onto, embedder, llm):
    at = run_app(monkeypatch, lambda s: make_pipeline(onto, embedder, llm))
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Chat", "Katalóg", "Dokumenty", "Správa"]


def test_question_renders_answer_and_sources_expander(monkeypatch, onto, embedder, llm):
    at = run_app(monkeypatch, lambda s: make_pipeline(onto, embedder, llm))
    at.chat_input[0].set_value("Čo napísal Tolkien?").run()
    assert not at.exception
    text = " ".join(md.value for cm in at.chat_message for md in cm.markdown)
    assert "Fake" in text
    assert any(e.label == "Zdroje" for e in at.expander)
    assert len(llm.calls) == 1


def test_ollama_down_shows_error_not_exception(monkeypatch, onto, embedder):
    at = run_app(monkeypatch, lambda s: make_pipeline(onto, embedder, BrokenLLM()))
    at.chat_input[0].set_value("Čo napísal Tolkien?").run()
    assert not at.exception
    assert any("ollama serve" in e.value for e in at.error)


def test_missing_index_shows_ingest_hint_and_other_tabs_still_work(monkeypatch):
    def boom(settings):
        raise FileNotFoundError("No index")

    at = run_app(monkeypatch, boom)
    assert not at.exception
    assert any("ingest" in e.value for e in at.error)
    assert [t.label for t in at.tabs] == ["Chat", "Katalóg", "Dokumenty", "Správa"]
