from dataclasses import dataclass
from itertools import chain
from typing import Callable, Iterator

from . import prompt
from .config import Settings
from .embeddings import Embedder, OllamaEmbedder
from .errors import OllamaUnavailable
from .facts import facts as build_facts
from .generate import LLM, OllamaLLM
from .index import Index
from .linker import link
from .models import Entity, Fact, Filters, Hit
from .ontology import Ontology
from .retrieval import RetrievalConfig, retrieve


@dataclass
class Answer:
    tokens: Iterator[str]
    entities: list[Entity]
    facts: list[Fact]
    hits: list[Hit]


def facts_block(facts: list[Fact]) -> str:
    """Ontology facts shown verbatim, so titles and numbers are never mangled by the LLM."""
    return "**Z katalógu:**\n" + "\n".join(f"- {f.text} [{f.id}]" for f in facts)


class OllamaTranslator:
    """Translates a question to English so it also matches English documents."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def __call__(self, question: str) -> str:
        messages = [
            {"role": "system", "content": "Translate the user's question to English. "
             "Keep names and book titles unchanged. Output only the translation."},
            {"role": "user", "content": question},
        ]
        text = "".join(self.llm.stream(messages)).strip()
        return text.splitlines()[0].strip() if text else ""


class Pipeline:
    def __init__(self, settings: Settings, onto: Ontology, index: Index, embedder: Embedder,
                 llm: LLM, translator: Callable[[str], str] | None = None):
        self.settings, self.onto, self.index = settings, onto, index
        self.embedder, self.llm, self.translator = embedder, llm, translator

    def default_config(self) -> RetrievalConfig:
        s = self.settings
        return RetrievalConfig(k=s.top_k, boost=s.boost, threshold=s.sim_threshold)

    def ask(
        self,
        question: str,
        filters: Filters = Filters(),
        history: list[dict] | None = None,
        cfg: RetrievalConfig | None = None,
    ) -> Answer:
        q = question.strip()
        if not q:
            raise ValueError("Question must not be empty")
        cfg = cfg or self.default_config()
        entities, facts = [], []
        if cfg.use_ontology:
            entities = link(q, self.onto, self.settings.synonyms_path)
            facts = build_facts(entities, q, self.onto)
        extra = []
        if self.translator and not prompt.is_english(q):
            try:
                extra = [self.translator(q)]
            except OllamaUnavailable:
                extra = []  # retrieval still works with the original question
        hits = retrieve(q, entities, self.index, self.embedder, filters, cfg, extra_queries=extra)
        if not facts and not hits:
            tokens: Iterator[str] = iter([prompt.FALLBACK])
        elif not hits:  # catalogue answer straight from the ontology, no LLM paraphrase
            tokens = iter([facts_block(facts)])
        else:
            llm_tokens = self.llm.stream(prompt.build(q, facts, hits, history or []))
            tokens = chain([facts_block(facts), "\n\n"], llm_tokens) if facts else llm_tokens
        return Answer(tokens, entities, facts, hits)


def build_pipeline(settings: Settings) -> Pipeline:
    onto = Ontology.load(settings.ontology_path)
    index = Index.load(settings.index_dir, settings.embed_model)
    embedder = OllamaEmbedder(settings.ollama_host, settings.embed_model)
    llm = OllamaLLM(settings.ollama_host, settings.llm_model)
    return Pipeline(settings, onto, index, embedder, llm, translator=OllamaTranslator(llm))
