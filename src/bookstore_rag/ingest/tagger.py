from pathlib import Path

from ..linker import link
from ..models import Chunk
from ..ontology import NS, Ontology, local


def _book_context(onto: Ontology, book: str) -> set[str]:
    """Authors and language classes of a book, so author/language filters match its chunks."""
    out: set[str] = set()
    for a in onto.graph.objects(NS[book], NS.hasAuthor):
        out.add(local(a))
        out |= onto.classes_of(local(a))
    for lang in onto.graph.objects(NS[book], NS.hasLanguage):
        out |= onto.classes_of(local(lang))
    return out


def tag(chunks: list[Chunk], onto: Ontology, synonyms_path: Path) -> list[Chunk]:
    """Set chunk.tags to linked entities plus their classes, ancestors and book context."""
    for ch in chunks:
        tags: set[str] = set()
        for e in link(ch.text, onto, synonyms_path, strict=True):
            tags.add(e.name)
            if e.kind == "individual":
                classes = onto.classes_of(e.name)
                tags |= classes
                if "Book" in classes:
                    tags |= _book_context(onto, e.name)
            else:
                tags |= onto.ancestors(e.name)
        ch.tags = sorted(tags)
    return chunks
