import pytest

from bookstore_rag.config import Settings
from bookstore_rag.index import Index
from bookstore_rag.models import Chunk
from bookstore_rag.rag import Pipeline
from eval.metrics import fact_recall, faithfulness_prompt, parse_judgement, precision_at_k
from eval.run_eval import CONFIGS, evaluate, to_markdown
from tests.conftest import OWL, SYNONYMS, FakeLLM


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert precision_at_k(["a"], {"a"}, 0) == 0.0


def test_fact_recall_counts_expected_strings_found():
    assert fact_recall("Books by Tolkien: The Hobbit.", ["The Hobbit", "It"]) == 0.5
    assert fact_recall("", ["The Hobbit"]) == 0.0


def test_judge_prompt_contains_answer_and_context():
    msgs = faithfulness_prompt("ANSWER-X", "CONTEXT-Y")
    body = " ".join(m["content"] for m in msgs)
    assert "ANSWER-X" in body and "CONTEXT-Y" in body


@pytest.mark.parametrize("text,expected", [("1", 1), ("Score: 0", 0), (" 1.", 1), ("maybe", None)])
def test_parse_judgement(text, expected):
    assert parse_judgement(text) == expected


@pytest.fixture
def pipeline(onto, embedder):
    chunks = [Chunk("a.pdf:1:0", "a.pdf", 1, "Tolkien napísal The Hobbit.", ["jrr_tolkien"])]
    index = Index(chunks, embedder.embed([c.text for c in chunks]))
    return Pipeline(Settings(ontology_path=OWL, synonyms_path=SYNONYMS), onto, index, embedder, FakeLLM())


def test_evaluate_shows_ontology_effect_on_catalog_question(pipeline):
    questions = [{"question": "Čo napísal Tolkien?", "type": "catalog",
                  "expected_facts": ["The Hobbit", "The Lord of the Rings"],
                  "relevant_sources": ["a.pdf:1"]}]
    rows = {r["config"]: r for r in evaluate(pipeline, questions, judge=FakeLLM("1"))}
    assert set(rows) == set(CONFIGS)
    assert rows["hybrid+ontology"]["fact_recall"] == 1.0
    assert rows["vector"]["fact_recall"] == 0.0
    assert rows["hybrid+ontology"]["precision"] == pytest.approx(1 / 5)
    assert rows["hybrid+ontology"]["faithfulness"] == 1.0
    md = to_markdown(list(rows.values()))
    assert "| hybrid+ontology |" in md and "| vector |" in md
