import ollama
import pytest

from bookstore_rag import generate
from bookstore_rag.config import Settings
from bookstore_rag.errors import OllamaUnavailable
from bookstore_rag.index import Index
from bookstore_rag.models import Chunk, Filters
from bookstore_rag.prompt import FALLBACK
from bookstore_rag.rag import Pipeline
from tests.conftest import OWL, SYNONYMS


@pytest.fixture
def pipeline(onto, embedder, llm):
    chunks = [
        Chunk("a.pdf:1:0", "a.pdf", 1, "Tolkien napísal The Hobbit.",
              ["jrr_tolkien", "book_hobbit", "Fantasy"]),
        Chunk("a.pdf:2:0", "a.pdf", 2, "Orwell napísal 1984.", ["george_orwell"]),
    ]
    index = Index(chunks, embedder.embed([c.text for c in chunks]))
    settings = Settings(ontology_path=OWL, synonyms_path=SYNONYMS)
    return Pipeline(settings, onto, index, embedder, llm)


def test_answer_uses_facts_and_sources_and_calls_llm_once(pipeline, llm):
    ans = pipeline.ask("Čo napísal Tolkien?", Filters(), [])
    assert ans.facts and ans.facts[0].id == "F1"
    assert "jrr_tolkien" in {e.name for e in ans.entities}
    assert ans.hits and ans.hits[0].chunk.id == "a.pdf:1:0"
    text = "".join(ans.tokens)
    assert text.startswith("**Z katalógu:**")
    assert "The Hobbit" in text and "The Lord of the Rings" in text
    assert text.endswith("Fake answer [F1].".replace(" ", ""))
    assert len(llm.calls) == 1
    user_msg = llm.calls[0][-1]["content"]
    assert "[F1]" in user_msg and "[S1]" in user_msg and "The Hobbit" in user_msg


def test_no_facts_and_no_hits_returns_fallback_without_calling_llm(pipeline, llm):
    ans = pipeline.ask("Ako sa máš?", Filters(), [])
    assert "".join(ans.tokens) == FALLBACK
    assert llm.calls == []


def test_blank_question_raises_value_error(pipeline):
    with pytest.raises(ValueError):
        pipeline.ask("   ", Filters(), [])


def test_history_is_forwarded(pipeline, llm):
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    list(pipeline.ask("Čo napísal Tolkien?", Filters(), hist).tokens)
    assert [m["role"] for m in llm.calls[0]] == ["system", "user", "assistant", "user"]


def test_ontology_off_gives_no_entities_and_no_facts(pipeline):
    from bookstore_rag.retrieval import RetrievalConfig

    ans = pipeline.ask("Čo napísal Tolkien?", Filters(), [], RetrievalConfig(use_ontology=False))
    assert ans.entities == [] and ans.facts == []


class FakeChat:
    error: Exception | None = None
    when = "call"

    def __init__(self, host=None):
        pass

    def chat(self, model, messages, stream):
        if FakeChat.error and FakeChat.when == "call":
            raise FakeChat.error
        return self._gen()

    def _gen(self):
        yield {"message": {"content": "Hi"}}
        if FakeChat.error:
            raise FakeChat.error
        yield {"message": {"content": ""}}
        yield {"message": {"content": "!"}}


@pytest.fixture
def fake_chat(monkeypatch):
    FakeChat.error, FakeChat.when = None, "call"
    monkeypatch.setattr("bookstore_rag.generate.ollama.Client", FakeChat)
    return FakeChat


def test_generate_streams_non_empty_pieces(fake_chat):
    assert list(generate.stream([{"role": "user", "content": "x"}], "http://x", "m")) == ["Hi", "!"]


def test_generate_translates_connection_error(fake_chat):
    fake_chat.error = ConnectionError("refused")
    with pytest.raises(OllamaUnavailable, match="ollama serve"):
        list(generate.stream([], "http://x", "qwen2.5:3b"))


def test_generate_translates_missing_model_even_mid_stream(fake_chat):
    fake_chat.error, fake_chat.when = ollama.ResponseError("nf", 404), "stream"
    with pytest.raises(OllamaUnavailable, match="ollama pull qwen2.5:3b"):
        list(generate.stream([], "http://x", "qwen2.5:3b"))


def test_generate_reexports_the_exception():
    assert generate.OllamaUnavailable is OllamaUnavailable


def test_catalog_only_question_answers_from_facts_without_llm(onto, embedder, llm):
    pipe = Pipeline(Settings(ontology_path=OWL, synonyms_path=SYNONYMS), onto,
                    Index([], embedder.embed([]).reshape(0, 64)), embedder, llm)
    text = "".join(pipe.ask("Aké fantasy knihy máte?", Filters(), []).tokens)
    assert "Harry Potter and the Philosopher's Stone" in text and "The Lord of the Rings" in text
    assert "Knihy v kategórii Fantasy" in text
    assert llm.calls == []


def test_llm_is_told_not_to_repeat_catalog_facts(pipeline, llm):
    list(pipeline.ask("Čo napísal Tolkien?", Filters(), []).tokens)
    assert "nepreopakuj" in llm.calls[0][-1]["content"]


def test_non_english_question_is_translated_for_retrieval(onto, embedder, llm):
    chunks = [Chunk("p.pdf:1:0", "p.pdf", 1, "Poirot novels are compared to fairy tales by Propp", [])]
    index = Index(chunks, embedder.embed([c.text for c in chunks]))
    seen = []

    def translate(q):
        seen.append(q)
        return "Why are Poirot novels compared to fairy tales?"

    s = Settings(ontology_path=OWL, synonyms_path=SYNONYMS, sim_threshold=0.5)
    pipe = Pipeline(s, onto, index, embedder, llm, translator=translate)
    ans = pipe.ask("Prečo sa Poirotove romány porovnávajú s rozprávkami?", Filters(), [])
    assert [h.chunk.id for h in ans.hits] == ["p.pdf:1:0"]
    assert seen == ["Prečo sa Poirotove romány porovnávajú s rozprávkami?"]


def test_english_question_is_not_translated(pipeline):
    calls = []
    pipeline.translator = lambda q: calls.append(q) or q
    pipeline.ask("Which fantasy books do you have?", Filters(), [])
    assert calls == []


def test_translator_failure_falls_back_to_original_question(pipeline):
    def boom(q):
        raise OllamaUnavailable("down")
    pipeline.translator = boom
    assert pipeline.ask("Čo napísal Tolkien?", Filters(), []).hits


def test_ollama_translator_returns_first_line_only(monkeypatch):
    from bookstore_rag.rag import OllamaTranslator
    class L:
        def stream(self, messages):
            yield from ["Why are ", "Poirot novels compared?\nExtra note"]
    assert OllamaTranslator(L())("Prečo?") == "Why are Poirot novels compared?"
