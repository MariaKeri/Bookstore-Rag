import logging
from pathlib import Path

from ..config import Settings
from ..embeddings import Embedder
from ..index import Index
from ..ontology import Ontology
from .chunker import chunk
from .noise import is_noise
from .pdf import extract
from .tagger import tag

log = logging.getLogger(__name__)


def build_index(pdf_dir: Path, settings: Settings, onto: Ontology, embedder: Embedder) -> Index:
    pdfs = sorted(p for p in Path(pdf_dir).iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        raise ValueError(f"No PDFs found in {pdf_dir}")
    pages, skipped = [], []
    for p in pdfs:
        extracted = extract(p)
        if not extracted:
            skipped.append(p.name)
        pages.extend(extracted)
    chunks = chunk(pages, settings.chunk_size, settings.chunk_overlap)
    before = len(chunks)
    chunks = [c for c in chunks if not is_noise(c.text)]
    log.info("Dropped %d noise chunks (reference lists, non-Latin script)", before - len(chunks))
    if not chunks:
        raise ValueError("No extractable text in any PDF")
    tag(chunks, onto, settings.synonyms_path)
    log.info("Indexing %d chunks from %d PDFs", len(chunks), len(pdfs))
    index = Index.build(chunks, embedder, settings.embed_model, settings.index_dir)
    index.skipped = skipped
    return index
